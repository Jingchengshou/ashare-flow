"""Audit the frozen H10 book against pre-registered, offline risk counterfactuals."""

from dataclasses import replace
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import _fee, quote_days, risk_cap, simulate
from .buffer_study import execution_stats, verify_book
from .config import Config
from .policies import historical_fees
from .v2_evaluation import reconstruct_ledger
from .v2_replay import nav_metrics, save_csv
from .v2_study import save_json

MODES = {"A": 5, "C": 10, "D": 10}


def extended_risk_cap(drawdown, limit):
    """Continue at 20% in the former halt tier and halt at the full budget."""
    if drawdown + 1e-12 >= limit:
        return 0.0
    return max(0.20, risk_cap(drawdown, limit))


def fixed_fill_book(panel, daily, orders, config, bps=10):
    """Reprice the realized fills, keeping each split, holding and mark unchanged."""
    if daily.empty or not daily.date.is_monotonic_increasing or not daily.date.is_unique:
        raise ValueError("Fixed-fill accounting requires an ordered, complete daily book")
    fills = orders.loc[orders.quantity.gt(0)].copy()
    if not fills.date.isin(daily.date).all() or not fills.side.isin(["buy", "sell"]).all():
        raise ValueError("Unknown session or side in fixed fills")
    fills = fills.merge(
        panel[["date", "symbol", "open"]],
        on=["date", "symbol"],
        validate="many_to_one",
        how="left",
        sort=False,
    )
    if not np.isfinite(fills.open).all() or fills.open.le(0).any():
        raise ValueError("Missing or invalid open in fixed fills")
    direction = fills.side.map({"buy": 1, "sell": -1})
    fills["original_price"] = fills.price
    fills["original_fee"] = fills.fee
    fills["price"] = fills.open * (1 + direction * bps / 10_000)
    rates = {date: historical_fees(date, config) for date in fills.date.unique()}
    fills["fee"] = [
        _fee(row.price * row.quantity, row.side, rates[row.date])
        for row in fills.itertuples(index=False)
    ]
    old_flow = -direction * fills.quantity * fills.original_price - fills.original_fee
    new_flow = -direction * fills.quantity * fills.price - fills.fee
    closes = daily.set_index("date")
    delta = (new_flow - old_flow).groupby(fills.date).sum().reindex(closes.index, fill_value=0)
    cumulative = delta.cumsum()
    opening_cash = (
        closes.cash - old_flow.groupby(fills.date).sum().reindex(closes.index, fill_value=0)
    ) + cumulative.shift(fill_value=0)
    fills["cash_after"] = fills.date.map(opening_cash) + new_flow.groupby(fills.date).cumsum()

    repriced = pd.DataFrame(
        {"equity": closes.equity + cumulative, "cash": closes.cash + cumulative}
    )
    repriced["exposure"] = (closes.equity - closes.cash) / repriced.equity
    repriced["drawdown"] = 1 - repriced.equity / repriced.equity.cummax()

    minimum_cash = pd.concat(
        [
            opening_cash,
            repriced.cash,
            fills.groupby("date").cash_after.min(),
        ],
        axis=1,
    ).min(axis=1)
    shortfalls = minimum_cash.loc[minimum_cash.lt(-1e-8)]
    slippage = float((fills.quantity * (fills.price - fills.open).abs()).sum())
    fees = float(fills.fee.sum())
    checks = {
        "fees_cny": fees,
        "slippage_cny": slippage,
        "cost_cny": fees + slippage,
        "min_cash_during_session_cny": float(minimum_cash.min()),
        "first_cash_shortfall": _first(shortfalls.index),
        "cash_shortfall_sessions": len(shortfalls),
        "negative_closing_cash_sessions": int(repriced.cash.lt(-1e-8).sum()),
        "largest_cash_gap_cny": max(0.0, -float(minimum_cash.min())),
        "filled_orders": len(fills),
        "executable": False,
    }
    repriced["min_cash_during_session_cny"] = minimum_cash
    return repriced.reset_index(), fills, checks


def end_decomposition(paths, initial_cash):
    """Telescoping changes measured at the same close and in the same currency."""
    values = {key: float(book.equity.iloc[-1]) for key, book in paths.items()}
    amounts = {
        "direct_cost_B_minus_A_cny": values["B"] - values["A"],
        "dynamic_path_C_minus_B_cny": values["C"] - values["B"],
        "pause_D_minus_C_cny": values["D"] - values["C"],
        "total_D_minus_A_cny": values["D"] - values["A"],
    }
    summed = sum(amounts[key] for key in tuple(amounts)[:3])
    error = summed - amounts["total_D_minus_A_cny"]
    if not isclose(error, 0.0, abs_tol=0.01):
        raise ValueError("Attribution does not reconcile within CNY 0.01")
    return {
        "closing_equity_cny": values,
        "components": amounts,
        "percentage_point_changes": {
            key.removesuffix("_cny"): amount / initial_cash * 100 for key, amount in amounts.items()
        },
        "reconciliation_error_cny": error,
    }


def _first(dates):
    return None if not len(dates) else pd.Timestamp(dates[0]).date().isoformat()


def _liquidation(daily, orders, positions):
    triggered = daily.loc[daily.halted]
    if triggered.empty:
        return {
            "trigger_date": None,
            "next_execution_session": None,
            "first_sell_attempt": None,
            "first_sell_fill": None,
            "actual_clearance_date": None,
            "subsequent_empty_closes": 0,
            "blocked_exit_symbols": [],
            "still_held_final_symbols": [],
        }
    trigger = triggered.date.iloc[0]
    later = daily.loc[daily.date.gt(trigger)]
    holding_days = set(positions.date)
    flat = later.loc[~later.date.isin(holding_days)]
    clearance = trigger if trigger not in holding_days else None
    if clearance is None and not flat.empty:
        clearance = flat.date.iloc[0]
    attempts = orders.loc[orders.date.gt(trigger) & orders.side.eq("sell")]
    if clearance is not None:
        attempts = attempts.loc[attempts.date.le(clearance)]
    blocked = attempts.loc[attempts.quantity.eq(0)]
    remaining = positions.loc[positions.date.eq(daily.date.iloc[-1]), "symbol"]
    return {
        "trigger_date": _first(triggered.date.to_numpy()),
        "trigger_drawdown": float(triggered.drawdown.iloc[0]),
        "next_execution_session": _first(later.date.to_numpy()),
        "first_sell_attempt": _first(attempts.date.to_numpy()),
        "first_sell_fill": _first(attempts.loc[attempts.quantity.gt(0), "date"].to_numpy()),
        "actual_clearance_date": _first([] if clearance is None else [clearance]),
        "subsequent_empty_closes": len(flat),
        "blocked_exit_symbols": sorted(blocked.symbol.unique().tolist()),
        "blocked_exit_symbols_by_reason": {
            str(reason): sorted(group.symbol.unique().tolist())
            for reason, group in blocked.groupby("status")
        },
        "still_held_final_symbols": sorted(remaining.unique().tolist()),
    }


def _holding_by_day(positions):
    return {
        day: dict(zip(group.symbol, group.quantity, strict=True))
        for day, group in positions.groupby("date")
    }


def _first_divergences(a, d, positions, rosters):
    days = pd.DatetimeIndex(a.date)
    if not days.equals(pd.DatetimeIndex(d.date)):
        raise ValueError("Frozen H10 replays must share one calendar")
    held_a, held_d = (_holding_by_day(positions[key]) for key in ("A", "D"))
    signal_days = pd.DatetimeIndex(sorted(set(rosters["A"]) | set(rosters["D"])))
    return {
        "cash": _first(days[~np.isclose(a.cash, d.cash, rtol=0, atol=1e-8)]),
        "closing_share_counts": _first(
            [day for day in days if held_a.get(day, {}) != held_d.get(day, {})]
        ),
        "target_roster": _first(
            [day for day in signal_days if rosters["A"].get(day) != rosters["D"].get(day)]
        ),
        "exposure_cap": _first(days[a.cap.to_numpy() != d.cap.to_numpy()]),
        "permanent_halt": _first(days[a.halted.to_numpy() != d.halted.to_numpy()]),
    }


def _window_pnl(table, start, end, label):
    first, last = table.loc[start], table.loc[end]
    a = float(last.A_equity - first.A_equity)
    d = float(last.D_equity - first.D_equity)
    return {
        "segment": label,
        "start_close": _first([start]),
        "end_close": _first([end]),
        "A_pnl_cny": a,
        "D_pnl_cny": d,
        "D_minus_A_pnl_cny": d - a,
        "benchmark_total_return": float(last.H00300 / first.H00300 - 1),
    }


def _export_diagnostics(out, paths, orders, positions, rosters, benchmark, trigger):
    days = pd.DatetimeIndex(paths["A"].date)
    table = pd.DataFrame({"H00300": benchmark.reindex(days)}, index=days).rename_axis("date")
    if not np.isfinite(table.H00300).all() or table.H00300.le(0).any():
        raise ValueError("The H00300 benchmark must cover the entire A/B/C/D calendar")
    for key, daily in paths.items():
        book = daily.set_index("date")
        table = table.join(book.add_prefix(key + "_"), validate="one_to_one")
        table[key + "_positions"] = positions["A" if key == "B" else key].groupby("date").size()
        table[key + "_positions"] = table[key + "_positions"].fillna(0).astype(int)
        fills = orders[key].loc[orders[key].quantity.gt(0)]
        table[key + "_fills"] = fills.groupby("date").size().reindex(days, fill_value=0)
        if key in rosters:
            table[key + "_target_count"] = pd.Series(
                {date: len(roster) for date, roster in rosters[key].items()}, dtype="int64"
            )
            sells = orders[key].loc[orders[key].side.eq("sell") & orders[key].quantity.eq(0)]
            table[key + "_unfilled_sell_attempts"] = (
                sells.groupby("date").size().reindex(days, fill_value=0)
            )
    save_csv(table, out / "trajectory.csv", index=True)
    if trigger is None:
        return []
    loc = days.get_loc(pd.Timestamp(trigger))
    near = table.iloc[max(0, loc - 20) : loc + 21]
    save_csv(near, out / "warning-window.csv", index=True)
    return [
        _window_pnl(table, days[0], days[loc], "first signal through halt close"),
        _window_pnl(table, days[loc], days[-1], "halt close through end"),
        _window_pnl(table, near.index[0], days[loc], "20 sessions before halt"),
        _window_pnl(table, days[loc], near.index[-1], "20 sessions after halt"),
    ]


def run_risk_attribution(panel, scores, benchmark, out, *, archived=None, config=None):
    """Verify A/D against saved H10, run the one frozen risk counterfactual, audit costs."""
    out = Path(out)
    archived = Path(archived) if archived is not None else None
    config = Config() if config is None else config
    if "trained_through" in scores and (
        scores.trained_through.isna().any() or scores.trained_through.gt(scores.date).any()
    ):
        raise ValueError("Archived H10 scores contain immature training labels")
    panel = panel.loc[panel.date.ge(scores.date.min())]
    prepared = tuple(quote_days(panel))
    paths, orders, positions, rosters, metrics, liquidation = {}, {}, {}, {}, {}, {}
    verified_books = []
    for key, bps in MODES.items():
        recorded = {}

        def observe_allocation(date, selection, _quotes, cap, settings, recorded=recorded):
            recorded[date] = selection
            return dict.fromkeys(selection, min(settings.max_weight, cap / settings.top_k))

        spec = replace(config, slippage_bps=bps)
        daily, fills = simulate(
            panel,
            scores,
            spec,
            hold_rank=60,
            fee_schedule=historical_fees,
            prepared_days=prepared,
            allocation=observe_allocation,
            risk_policy=extended_risk_cap if key == "C" else None,
        )
        if key != "C" and archived is not None:
            old = archived / str(bps)
            if all((old / filename).is_file() for filename in ("daily.csv", "orders.csv")):
                verify_book(old, daily, fills)
                verified_books.append(key)
        rebuilt, holdings = reconstruct_ledger(panel, daily, fills, spec.initial_cash)
        rosters[key] = recorded
        positions[key] = holdings
        paths[key], orders[key] = daily, fills
        liquidation[key] = _liquidation(daily, fills, holdings)
        metrics[key] = {
            **nav_metrics(daily.set_index("date").equity),
            **execution_stats(daily, fills, panel),
            "overnight_pnl_cny": float(rebuilt.overnight_pnl_cny.sum()),
            "intraday_net_pnl_cny": float(rebuilt.intraday_net_pnl_cny.sum()),
            "order_status_counts": {
                side: {status: int(count) for status, count in part.status.value_counts().items()}
                for side, part in fills.groupby("side")
            },
        }
        save_csv(rebuilt, out / key / "reconstructed.csv")
        save_csv(holdings, out / key / "holdings.csv")
        nominations = pd.DataFrame(
            [
                (day, symbol, rank)
                for day, group in recorded.items()
                for rank, symbol in enumerate(group, start=1)
            ],
            columns=["date", "symbol", "target_rank"],
        )
        save_csv(nominations, out / key / "target-roster.csv")
    paths["B"], orders["B"], fixed = fixed_fill_book(panel, paths["A"], orders["A"], config)
    metrics["B"] = {**nav_metrics(paths["B"].set_index("date").equity), **fixed}
    expected_cost_only = metrics["A"]["cost_cny"] - metrics["B"]["cost_cny"]
    amounts = end_decomposition(paths, config.initial_cash)
    if not isclose(
        expected_cost_only, amounts["components"]["direct_cost_B_minus_A_cny"], abs_tol=0.01
    ):
        raise ValueError("Path B is not a pure cost change on fixed fills")
    trigger = liquidation["D"]["trigger_date"]
    segments = _export_diagnostics(out, paths, orders, positions, rosters, benchmark, trigger)
    for key in ("A", "B", "C", "D"):
        save_csv(paths[key], out / key / "daily.csv")
        save_csv(orders[key], out / key / "orders.csv")
    result = {
        "status": "PASS",
        "first_date": _first(paths["A"].date.to_numpy()),
        "last_date": _first(paths["A"].date.tail(1).to_numpy()),
        "sessions": len(paths["A"]),
        "original_books_verified": verified_books,
        "paths": metrics,
        "decomposition": amounts,
        "first_divergences": _first_divergences(paths["A"], paths["D"], positions, rosters),
        "permanent_halt": liquidation,
        "segments": segments,
        "interpretation": (
            "The decomposition is conditional on the fixed-fill accounting book and specified "
            "offline alternative risk rule. Components interact. Path B can require borrowing."
        ),
    }
    save_json(out / "attribution.json", result)
    return result
