"""Aggregate execution attribution from final V2 books and point-in-time quotes."""

import argparse
import math
import tomllib
from collections import Counter
from pathlib import Path

import pandas as pd

from ashare_flow.backtest import _fee
from ashare_flow.config import Config
from ashare_flow.policies import historical_fees
from ashare_flow.v2_evaluation import reconstruct_ledger
from ashare_flow.v2_replay import SCENARIOS
from ashare_flow.v2_study import BASELINE, digest, panel_for, read_json, save_json

DEFAULT_REPO = Path(__file__).resolve().parents[1]
SCOPES = ("reserve", "continuous")
AUDIT_METHOD = {
    "pnl": (
        "Overnight is pre-fill opening NAV minus previous close. Intraday net is current "
        "closing NAV minus pre-fill opening NAV. Gross intraday adds actual fees and open-to-fill "
        "slippage back once. PnL aggregates are CNY sums, with no additional cost deduction."
    ),
    "retry": (
        "A non-scheduled sell attempt qualifies when a blocked sale started or renewed the "
        "current pending chain and its adjusted target still requires a sale. A simultaneous "
        "risk-cut flag is diagnostic and does not imply mutually exclusive causes. Scheduled "
        "execution supersedes pending instructions. Signal offsets are 1 session, or 2 for delay."
    ),
    "unfilled_buy": (
        "Simulator insufficient_cash includes insufficient fee-inclusive cash, exposure headroom "
        "below one lot, and a request smaller than one lot. Separate and combined causes use "
        "opening cash and risk headroom at the order's actual priority."
    ),
    "scope": "Real, saved orders and daily books only. No retraining or stress replay is performed.",
}


def execution_schedule(daily, score_dates, scenario):
    dates = pd.DatetimeIndex(daily.date)
    indices = dates.get_indexer(pd.DatetimeIndex(score_dates))
    if (indices < 0).any():
        raise ValueError("A score date is absent from matching execution calendar")
    shifted = indices + (2 if scenario == "delay" else 1)
    return set(dates[shifted[shifted < len(dates)]])


def orders_summary(panel, daily, orders, closing, scheduled, cfg, scenario):
    orders_by_day = {
        day: rows.itertuples(index=False) for day, rows in orders.groupby("date", sort=False)
    }
    closing_book = {
        day: dict(zip(rows.symbol, rows.quantity, strict=True))
        for day, rows in closing.groupby("date", sort=False)
    }
    calendar = daily.set_index("date")
    bars_by_date = panel.loc[panel.date.isin(calendar.index)].groupby("date", sort=True)
    after_close, previous_factors, pending = {}, {}, {}
    cash, cap = cfg.initial_cash, 1.0
    counts, cash_causes = Counter(), Counter()
    slippage, fees, traded_open_notional = 0.0, 0.0, 0.0
    for day, rows in bars_by_date:
        bars = rows.set_index("symbol")
        closing_snapshot = calendar.loc[day]
        rates = historical_fees(day, cfg)
        at_open = {}
        for symbol, previous_quantity in after_close.items():
            bar = bars.loc[symbol]
            ratio = bar.adj_factor / previous_factors[symbol]
            adjusted = previous_quantity * ratio
            quantity = math.floor(adjusted)
            cash += (adjusted - quantity) * bar.open
            if quantity:
                at_open[symbol] = quantity
                if symbol in pending and ratio != 1:
                    target, blocked_chain = pending[symbol]
                    pending[symbol] = (math.floor(target * ratio), blocked_chain)
            else:
                pending.pop(symbol, None)
        is_scheduled = day in scheduled
        if is_scheduled:
            pending.clear()
        invested = sum(quantity * bars.at[symbol, "open"] for symbol, quantity in at_open.items())
        nav_open = cash + invested
        remaining = cap * nav_open - invested
        risk_scale = cap * nav_open / invested if not is_scheduled and remaining < -1e-8 else 1.0
        for order in orders_by_day.get(day, ()):
            bar = bars.loc[order.symbol]
            buy = order.side == "buy"
            fills = int(order.quantity)
            request = int(order.requested)
            prefix = order.side + "_"
            old = at_open.get(order.symbol, 0)
            lot = int(bar.lot_size)
            counts[prefix + "attempts"] += 1
            if request <= 0 or fills > request or order.quantity != fills:
                raise ValueError("Invalid recorded order size")
            direction = 1 if buy else -1
            model_price = bar.open * (1 + direction * SCENARIOS[scenario] / 10_000)
            if not math.isclose(order.price, model_price, abs_tol=1e-10, rel_tol=1e-13):
                raise ValueError("Executed quote is inconsistent with the registered slippage")
            if buy and not is_scheduled:
                raise ValueError("A buy attempt is outside the registered execution calendar")
            target, blocked_chain = pending.get(order.symbol, (old, False))
            retry = not buy and not is_scheduled and blocked_chain and target < old
            if retry:
                counts["sell_pending_retry_attempts"] += 1
                if risk_scale < 1 and math.floor(old * risk_scale / lot) * lot < old:
                    counts["sell_pending_retry_with_risk_cut"] += 1
                counts["sell_pending_retry_" + order.status] += 1

            if order.status == "blocked":
                if fills or (bar.can_buy if buy else bar.can_sell):
                    raise ValueError("Block is inconsistent with the recorded tradeability")
                counts[prefix + "blocked"] += 1
                counts[
                    prefix + ("blocked_zero_amount" if bar.amount == 0 else "blocked_live_quote")
                ] += 1
            elif order.status == "insufficient_cash":
                if fills:
                    raise ValueError("Insufficient-cash status with nonzero execution")
                counts[prefix + "reported_insufficient_cash"] += 1
                if buy:
                    lot_cost = lot * order.price + _fee(lot * order.price, "buy", rates)
                    causes = []
                    if cash < lot_cost - 1e-7:
                        causes.append("cash")
                        counts["buy_zero_fill_cash_constraint"] += 1
                    if remaining < lot * bar.open - 1e-7:
                        causes.append("exposure")
                        counts["buy_zero_fill_exposure_constraint"] += 1
                    if request < lot:
                        causes.append("below_lot_request")
                        counts["buy_zero_fill_below_lot_request"] += 1
                    cash_causes["+".join(causes) if causes else "rounding_boundary"] += 1
            elif order.status != "filled" or not fills:
                raise ValueError("Unknown order execution state")

            if fills:
                counts[prefix + "filled_orders"] += 1
                counts[prefix + "executed_shares"] += fills
                if fills < request:
                    counts[prefix + "partial_fills"] += 1
                    counts[prefix + "partial_fill_shares_unfilled"] += request - fills
                if buy:
                    if fills % lot:
                        raise ValueError("Buy fill is smaller than a multiple of its market lot")
                    counts["buy_fills_in_100_share_lots"] += int(fills % 100 == 0 and lot == 100)
                cash -= direction * fills * order.price + order.fee
                remaining -= direction * fills * bar.open
                at_open[order.symbol] = old + direction * fills
                fees += order.fee
                slippage += direction * fills * (order.price - bar.open)
                traded_open_notional += fills * bar.open
            if not buy:
                if fills:
                    pending.pop(order.symbol, None)
                else:
                    pending[order.symbol] = old - request, retry or order.status == "blocked"

        if not math.isclose(cash, closing_snapshot.cash, rel_tol=1e-11, abs_tol=1e-7):
            raise ValueError("Opening-cash attribution does not reconcile to official book cash")
        after_close = closing_book.get(day, {})
        if {key: qty for key, qty in at_open.items() if qty} != after_close:
            raise ValueError("Order-share attribution differs from independent closing holdings")
        previous_factors = {symbol: bars.at[symbol, "adj_factor"] for symbol in after_close}
        cash, cap = closing_snapshot.cash, closing_snapshot.cap

    expected_counts = [
        f"{side}_{field}"
        for side in ("buy", "sell")
        for field in (
            "attempts",
            "blocked",
            "blocked_zero_amount",
            "blocked_live_quote",
            "reported_insufficient_cash",
            "filled_orders",
            "executed_shares",
            "partial_fills",
            "partial_fill_shares_unfilled",
        )
    ]
    expected_counts += [
        "buy_fills_in_100_share_lots",
        "buy_zero_fill_cash_constraint",
        "buy_zero_fill_exposure_constraint",
        "buy_zero_fill_below_lot_request",
        "sell_pending_retry_attempts",
        "sell_pending_retry_blocked",
        "sell_pending_retry_filled",
        "sell_pending_retry_insufficient_cash",
        "sell_pending_retry_with_risk_cut",
    ]
    return {
        "counts": {key: counts[key] for key in expected_counts},
        "unfilled_buy_constraint_combinations": dict(sorted(cash_causes.items())),
        "fees_cny": fees,
        "slippage_cny": slippage,
        "total_cost_cny": fees + slippage,
        "traded_at_open_notional_cny": traded_open_notional,
    }


def audit_scenario(panel, folder, score_dates, scenario, cfg, expected):
    files = [folder / filename for filename in ("daily.csv", "orders.csv")]
    daily, orders = [
        pd.read_csv(path, parse_dates=["date"], float_precision="round_trip") for path in files
    ]
    rebuilt, positions = reconstruct_ledger(panel, daily, orders, cfg.initial_cash)
    scheduled = execution_schedule(daily, score_dates, scenario)
    result = orders_summary(panel, daily, orders, positions, scheduled, cfg, scenario)
    if expected is not None:
        for key in ("fees_cny", "slippage_cny", "cost_cny"):
            observed = result["total_cost_cny" if key == "cost_cny" else key]
            if not math.isclose(observed, expected[key], rel_tol=1e-10, abs_tol=1e-6):
                raise ValueError(f"Aggregate {key} disagrees with the reference run")
    overnight = float(rebuilt.overnight_pnl_cny.sum())
    intraday = float(rebuilt.intraday_net_pnl_cny.sum())
    total = float(rebuilt.equity.iloc[-1] - cfg.initial_cash)
    if not math.isclose(total, overnight + intraday, abs_tol=1e-6, rel_tol=1e-10):
        raise ValueError("Overnight plus intraday net do not reconcile to ending equity")
    return {
        "status": "PASS",
        "slippage_bps": SCENARIOS[scenario],
        "extra_execution_sessions": int(scenario == "delay"),
        "scheduled_execution_sessions": len(scheduled),
        "sessions": len(daily),
        "order_rows": len(orders),
        "inputs_sha256": {path.name: digest(path.read_bytes()) for path in files},
        "reconstructed_overnight_pnl_cny": overnight,
        "reconstructed_intraday_net_pnl_cny": intraday,
        "reconstructed_intraday_gross_pnl_cny": intraday + result["total_cost_cny"],
        "reconstructed_total_net_pnl_cny": total,
        "ending_equity_cny": float(rebuilt.equity.iloc[-1]),
        **result,
    }


def audit_window(repo, run, design, window, development, frozen, selected, result, output):
    node = result["windows"].setdefault(window, {"models": {}})
    if window == "reserve":
        locked_path = run / "locked-test.json"
        if frozen is None or not locked_path.is_file():
            node.update(
                status="NOT_RUN", reason="A frozen, completed reserve evaluation is required"
            )
            return
        locked = read_json(locked_path)
        if locked.get("status") != "PASS" or locked.get("candidate") != frozen["candidate"]:
            node.update(status="NOT_RUN", reason="No matched completed reserve evaluation")
            return
        recorded = locked["models"]
        source = run / "reserve"
        preflight = run / "reserve-preflight.json"
    else:
        saved = development.get("windows", {}).get("continuous", {})
        if saved.get("status") != "PASS":
            node.update(status="NOT_RUN", reason="No completed continuous evaluation")
            return
        recorded = saved["models"]
        source = run / "development" / "continuous"
        preflight = run / "preflight.json"

    if not preflight.is_file():
        node.update(status="NOT_RUN", reason="Missing matched preflight data record")
        return
    cfg = Config(top_k=design["design"]["top_k"], drawdown_limit=design["design"]["drawdown_limit"])
    inputs = read_json(preflight)["inputs"]
    paths = {key: repo / relative for key, relative in design["paths"].items()}
    panel, data_audit = panel_for(window, design["windows"], paths, inputs)
    node["source_sessions"] = data_audit["sessions"]
    node.pop("reason", None)
    node["status"] = "RUNNING"
    candidates = [BASELINE] if selected is None else list(dict.fromkeys((BASELINE, selected)))
    for model in candidates:
        scenarios = node["models"].setdefault(model, {})
        saved_model = recorded.get(model, {})
        scores = source / model / "scores.csv"
        if saved_model.get("status") != "PASS" or not scores.is_file():
            for scenario in SCENARIOS:
                scenarios[scenario] = {"status": "NOT_RUN", "reason": "No matching completed model"}
            continue
        if digest(scores.read_bytes()) != saved_model["scores_sha256"]:
            raise ValueError("Score file does not match the recorded model fingerprint")
        score_dates = pd.read_csv(scores, usecols=["date"], parse_dates=["date"]).date.unique()
        for scenario in SCENARIOS:
            folder = source / model / scenario
            if window == "continuous" and not (folder / "daily.csv").is_file():
                folder = run / "pressure" / window / model / scenario
            if not all((folder / name).is_file() for name in ("daily.csv", "orders.csv")):
                scenarios[scenario] = {"status": "NOT_RUN", "reason": "No saved scenario ledger"}
                continue
            previous = scenarios.get(scenario, {})
            if previous.get("status") == "PASS" and previous["inputs_sha256"] == {
                name: digest((folder / name).read_bytes()) for name in ("daily.csv", "orders.csv")
            }:
                continue
            try:
                scenarios[scenario] = audit_scenario(
                    panel, folder, score_dates, scenario, cfg, saved_model["metrics"].get(scenario)
                )
            except (KeyError, ValueError, TypeError, ArithmeticError) as error:
                scenarios[scenario] = {"status": "FAILED", "reason": str(error)}
            print(window, model, scenario, scenarios[scenario]["status"], flush=True)
            save_json(output, result)
    statuses = [item["status"] for model in node["models"].values() for item in model.values()]
    node["status"] = "PASS" if statuses and set(statuses) == {"PASS"} else "PARTIAL"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO, type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--window", nargs="+", choices=SCOPES, default=SCOPES)
    args = parser.parse_args()
    repo = args.repo.resolve()
    run = args.run.resolve() if args.run else repo / "runs" / "v2-final"
    output = args.out.resolve() if args.out else run / "execution-attribution.json"
    with (repo / "configs" / "v2.toml").open("rb") as stream:
        design = tomllib.load(stream)
    development_path = run / "development.json"
    development = read_json(development_path)
    freeze = run / "freeze.json"
    frozen = read_json(freeze) if freeze.is_file() else None
    selected = None
    if frozen is not None:
        if frozen["development_result_sha256"] != digest(development_path.read_bytes()):
            raise ValueError("Development result differs from the frozen reference")
        selected = frozen["candidate"] or frozen["fallback_check"]
    key = digest(freeze.read_bytes()) if frozen is not None else None
    result = read_json(output) if output.is_file() else {}
    if result.get("freeze_sha256") != key or "windows" not in result:
        result = {
            "freeze_sha256": key,
            "challenger": frozen["candidate"] if frozen is not None else None,
            "evaluated_comparison": selected,
            "comparison_role": ("frozen_challenger" if frozen["candidate"] else "diagnostic")
            if frozen
            else "pending_freeze",
            "method": AUDIT_METHOD,
            "windows": {},
        }
    for window in args.window:
        try:
            audit_window(repo, run, design, window, development, frozen, selected, result, output)
        except (FileNotFoundError, KeyError, ValueError, TypeError, ArithmeticError) as error:
            result["windows"].setdefault(window, {"models": {}}).update(
                status="FAILED", reason=str(error)
            )
        save_json(output, result)


if __name__ == "__main__":
    main()
