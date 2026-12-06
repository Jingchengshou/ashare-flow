"""Daily long-only research simulator with close signals and next-open fills."""

from math import floor

import numpy as np
import pandas as pd


def risk_cap(drawdown: float, limit: float) -> float:
    """Scale the warning levels proportionally to the drawdown budget."""
    for threshold, cap in [(25, 0.0), (20, 0.2), (16, 0.45), (12, 0.65), (8, 0.85)]:
        if drawdown + 1e-12 >= limit * threshold / 30:
            return cap
    return 1.0


def _fee(notional, side, config):
    rate = config.transfer_fee + (config.stamp_tax if side == "sell" else 0)
    return max(config.min_commission, notional * config.commission) + notional * rate


def select_targets(ranked, positions, top_k, hold_rank=None):
    """Retain real positions inside the exit rank, fill vacancies from top K.

    Keep score order for execution, even when some names were retained.
    A rejected buy is not a position. With no buffer, use the original top K.
    """
    if hold_rank is None:
        return ranked[:top_k]
    if type(hold_rank) is not int or hold_rank < top_k:
        raise ValueError("hold_rank must be an integer >= top_k")
    leaders = ranked[:hold_rank]
    keep = [s for s in leaders if positions.get(s, 0) > 0][:top_k]
    selected = set(keep)
    for s in ranked[:top_k]:
        if len(selected) == top_k:
            break
        selected.add(s)
    return [s for s in leaders if s in selected]


def quote_days(panel):
    """Precompute quotes once for multiple independent replays of the same sample."""
    for date, frame in panel.groupby("date", sort=True):
        yield date, {r.symbol: r for r in frame.itertuples(index=False)}


def simulate(
    panel,
    scores,
    config,
    *,
    check_eligibility=True,
    hold_rank=None,
    policy=None,
    prepared_days=None,
    fee_schedule=None,
    market_caps: pd.Series | None = None,
    restore_on: pd.Series | None = None,
    allocation=None,
    observe_close=None,
    execution_delay_sessions: int = 0,
    risk_policy=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate on a validated dense panel. All amounts are CNY.

    hold_rank only changes membership. Kept names still rebalance to the
    same risk-scaled target weights and can be reduced by the risk overlay.
    Signals expire after one open. Blocked sales retry until the next signal
    supersedes them. Risk reductions also run between scheduled rebalances.
    Optional market_caps are as-of-close limits, effective at the next open.
    Only portfolio drawdown can latch a permanent halt. When restore_on is
    true at a close with a rising effective cap, allow one next-open top-up
    of eligible holdings from the latest scheduled list. Otherwise buys
    require a scheduled rebalance.
    Optional allocation maps each scheduled selection to target NAV weights at
    the signal close. observe_close receives marked weights before new signals.
    One extra execution session keeps the original close's buffered selection.
    A tighter risk cap can reduce those weights without reselecting the roster.
    Optional risk_policy(drawdown, limit) supplies a close-based cap for offline
    counterfactual replays. A zero cap latches the same permanent halt.
    Factor changes approximate reinvestment at the open, including cash in lieu
    of fractional shares. Exact dividends, taxes and settlement dates require a
    separate corporate-action ledger.
    """
    if allocation is not None and restore_on is not None:
        raise ValueError("Scheduled allocation does not support unscheduled top-ups")
    if policy is not None and hold_rank is not None:
        raise ValueError("Choose either a dynamic policy or a fixed hold_rank")
    if type(execution_delay_sessions) is not int or execution_delay_sessions not in (0, 1):
        raise ValueError("Execution supports zero or one extra session")
    cap_for_drawdown = risk_cap if risk_policy is None else risk_policy
    if scores.empty or scores.duplicated(["date", "symbol"]).any():
        raise ValueError("Expected nonempty, unique daily scores")
    if not np.isfinite(scores.score).all():
        raise ValueError("Non-finite score")
    if not scores.date.isin(panel.date).all() or not scores.symbol.isin(panel.symbol).all():
        raise ValueError("Score date or symbol missing from panel")

    ranked = scores.sort_values(["date", "score", "symbol"], ascending=[True, False, True])
    signals = ranked.groupby("date").symbol.agg(list).to_dict()
    bars = panel.loc[panel.date >= min(signals)]
    if market_caps is not None:
        if not isinstance(market_caps, pd.Series) or not market_caps.index.is_unique:
            raise ValueError("Expected one market cap per trading session")
        market_caps = market_caps.reindex(bars.date.unique())
        if not pd.api.types.is_numeric_dtype(market_caps) or (
            market_caps.isna().any() or not market_caps.between(0, 1).all()
        ):
            raise ValueError("Missing market cap or value outside [0, 1]")
    if restore_on is not None:
        if (
            not isinstance(restore_on, pd.Series)
            or not restore_on.index.is_unique
            or not pd.api.types.is_bool_dtype(restore_on)
        ):
            raise ValueError("Expected a unique boolean restore flag per session")
        restore_on = restore_on.reindex(bars.date.unique())
        if restore_on.isna().any():
            raise ValueError("Missing restore flag")
    cash = peak = float(config.initial_cash)
    cap, halted = 1.0, False
    positions, pending = {}, {}
    daily, orders = [], []
    previous = {}
    weights = None
    selection = None
    deferred = None
    roster, additions = [], []
    start = min(signals)
    for date, quotes in quote_days(bars) if prepared_days is None else prepared_days:
        if date < start:
            continue
        rates = config if fee_schedule is None else fee_schedule(date, config)
        for symbol in list(positions):
            ratio = quotes[symbol].adj_factor / previous[symbol].adj_factor
            if ratio == 1:
                continue
            if symbol in pending:
                pending[symbol] = floor(pending[symbol] * ratio)
            adjusted = positions[symbol] * ratio
            positions[symbol] = floor(adjusted)
            cash += (adjusted - positions[symbol]) * quotes[symbol].open
            if not positions[symbol]:
                del positions[symbol]
                pending.pop(symbol, None)

        invested = sum(q * quotes[s].open for s, q in positions.items())
        nav_open = cash + invested
        if selection is not None:
            pending.clear()
            targets = {s: 0 for s in positions}
            for s in selection:
                budget = nav_open * weights[s]
                lot = quotes[s].lot_size
                targets[s] = floor(budget / (quotes[s].open * lot)) * lot
        else:
            targets = positions.copy()
            for s, target in pending.items():
                targets[s] = min(target, positions.get(s, 0))

        # Risk cuts and pending sells have priority over optional top-ups.
        if selection is None and invested > cap * nav_open + 1e-8:
            scale = cap * nav_open / invested
            for s, qty in positions.items():
                lot = quotes[s].lot_size
                targets[s] = min(targets[s], floor(qty * scale / lot) * lot)

        elif selection is None and additions:
            budget = nav_open * min(config.max_weight, cap / config.top_k)
            for s in additions:
                if s in positions and s not in pending:
                    lot = quotes[s].lot_size
                    target = floor(budget / (quotes[s].open * lot)) * lot
                    targets[s] = max(positions[s], target)

        remaining = cap * nav_open - invested
        buys = selection if selection is not None else [s for s in additions if s in targets]
        for side, symbols in (("sell", sorted(positions)), ("buy", buys)):
            for s in symbols:
                bar = quotes[s]
                old = positions.get(s, 0)
                direction = 1 if side == "buy" else -1
                requested = (targets[s] - old) * direction
                if requested <= 0:
                    continue
                lot = bar.lot_size
                price = bar.open * (1 + direction * config.slippage_bps / 10_000)
                qty = requested
                status = "filled"
                if not (bar.can_buy if side == "buy" else bar.can_sell):
                    qty, status = 0, "blocked"
                elif side == "buy":
                    max_qty = floor(max(0, min(cash / price, remaining / bar.open)))
                    qty = min(qty, max_qty) // lot * lot
                    while qty and qty * price + _fee(qty * price, side, rates) > cash:
                        qty -= lot
                    if not qty:
                        status = "insufficient_cash"
                elif qty * price + cash < _fee(qty * price, side, rates):
                    qty, status = 0, "insufficient_cash"

                fee = _fee(qty * price, side, rates) if qty else 0.0
                if qty:
                    cash -= direction * qty * price + fee
                    remaining -= direction * qty * bar.open
                    positions[s] = old + direction * qty
                    if positions[s] == 0:
                        del positions[s]
                if side == "sell":
                    if qty == 0:
                        pending[s] = targets[s]
                    else:
                        pending.pop(s, None)
                orders.append((date, s, side, qty, price, fee, status, requested))

        invested = sum(q * quotes[s].close for s, q in positions.items())
        equity = cash + invested
        peak = max(peak, equity)
        drawdown = 1 - equity / peak
        previous_cap = cap
        cap = 0.0 if halted else cap_for_drawdown(drawdown, config.drawdown_limit)
        halted = cap == 0
        if market_caps is not None:
            cap = min(cap, float(market_caps.at[date]))
        daily.append(
            (date, equity, cash, invested / equity if equity else 0, drawdown, cap, halted)
        )
        if observe_close is not None:
            observe_close(
                date, {s: q * quotes[s].close / equity for s, q in positions.items()}, quotes
            )
        selection = None
        additions = []
        if date in signals:
            eligible = [s for s in signals[date] if not check_eligibility or quotes[s].eligible]
            if policy is None:
                selection = select_targets(eligible, positions, config.top_k, hold_rank)
            else:
                selection = policy(date, eligible, positions, equity, cap, rates)
            if allocation is None:
                weights = dict.fromkeys(selection, min(config.max_weight, cap / config.top_k))
            else:
                weights = dict(allocation(date, tuple(selection), quotes, cap, config))
                if (
                    set(weights) != set(selection)
                    or any(not 0 <= w <= config.max_weight + 1e-12 for w in weights.values())
                    or sum(weights.values()) > cap + 1e-12
                ):
                    raise ValueError("Invalid scheduled target weights")
            roster = selection
        elif restore_on is not None and restore_on.at[date] and cap > previous_cap:
            additions = [
                s for s in roster if s in positions and s not in pending and quotes[s].eligible
            ]
        if execution_delay_sessions:
            next_order = (selection, weights) if selection is not None else None
            selection, weights = deferred if deferred is not None else (None, None)
            deferred = next_order
            if weights is not None:
                gross = sum(weights.values())
                if gross > cap:
                    weights = {symbol: weight * cap / gross for symbol, weight in weights.items()}
        previous = quotes

    return (
        pd.DataFrame(
            daily, columns=["date", "equity", "cash", "exposure", "drawdown", "cap", "halted"]
        ),
        pd.DataFrame(
            orders,
            columns=["date", "symbol", "side", "quantity", "price", "fee", "status", "requested"],
        ),
    )
