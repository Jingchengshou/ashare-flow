"""Point-in-time evaluation and risk gates for the registered V2 research."""

import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .diagnostics import block_interval
from .ranking_metrics import weekly_ranking

HORIZONS = (5, 10, 20)
MARKET_FEATURES = ["momentum", "volatility", "advancing_fraction"]
FORECAST_METRICS = ("rank_ic", "top_excess", "top_hit", "top_decile_hit", "bottom_decile_hit")
KEYS = ["date", "symbol"]


def _check_dates(index):
    if (
        not isinstance(index, pd.DatetimeIndex)
        or not len(index)
        or index.hasnans
        or not index.is_unique
        or not index.is_monotonic_increasing
        or not index.equals(index.normalize())
    ):
        raise ValueError("Expected chronological, unique exchange dates")


def _finite_mean(values):
    valid = values.dropna()
    return float(valid.mean()) if len(valid) else None


def _intervals(gap, blocks, *, seed, family_size, scale=1):
    values = gap.to_numpy(dtype=float)
    observed = np.isfinite(values)
    if type(family_size) is not int or family_size < 1:
        raise ValueError("Expected a positive registered family size")
    # A missing internal week cannot be squeezed out of a contiguous block.
    return {
        "mean": float(values[observed].mean() * scale) if observed.any() else None,
        "observations": int(observed.sum()),
        "scheduled_observations": len(values),
        "blocks": {
            str(block): {
                "repeats": 3000,
                "ci_95": block_interval(values, seed, block=block, scale=scale).tolist(),
                "ci_bonferroni": block_interval(
                    values, seed, block=block, scale=scale, alpha=0.05 / family_size
                ).tolist() if family_size > 1 else None,
            }
            if observed.all() and len(values) >= 2 * block else None
            for block in blocks
        },
        "family_size": family_size,
    }


def paired_return_report(reference, candidate, *, seed=42, family_size=1):
    """Annualized mean daily net return difference, keeping each close paired."""
    _check_dates(reference.index)
    if not candidate.index.equals(reference.index):
        raise ValueError("Strategy and baseline equity must use the same trading sessions")
    equity = pd.concat([reference, candidate], axis=1)
    if not np.isfinite(equity).all().all() or (equity <= 0).any().any():
        raise ValueError("Expected positive, finite strategy and baseline equity")
    returns = equity.pct_change(fill_method=None).iloc[1:]
    return _intervals(
        returns.iloc[:, 1] - returns.iloc[:, 0], (20, 40), seed=seed,
        family_size=family_size, scale=252,
    )


def _bottom_hits(scores, frame, k):
    sample = scores.merge(frame[KEYS + ["target"]], on=KEYS, validate="1:1")
    actual = sample.sort_values(["date", "target", "symbol"], ascending=[True, False, True])
    groups = actual.groupby("date", sort=False)
    n = groups.target.transform("size")
    ranks = groups.cumcount()
    actual = actual.assign(bottom=ranks.ge(n - (n + 9) // 10))
    top = actual.sort_values(["date", "score", "symbol"], ascending=[True, False, True])
    return top.groupby("date").head(k).groupby("date").bottom.mean()


def prediction_report(
    scores_by_name, labels, *, k=30, seed=42, as_of=None, states=None, reference="H5",
    family_sizes=None, references=None,
):
    """Evaluate all arms on the same stocks and dates with all three outcomes matured."""
    target_columns = [f"target_h{h}" for h in HORIZONS]
    end_columns = [f"label_end_h{h}" for h in HORIZONS]
    if not scores_by_name or labels.empty or labels.duplicated(KEYS).any():
        raise ValueError("Expected nonempty forecasts and unique label keys")
    as_of = pd.Timestamp(as_of) if as_of is not None else labels.date.max()
    arm_tables = {}
    common = None
    for name, scores in scores_by_name.items():
        if (
            scores.empty
            or scores[KEYS].isna().any().any()
            or scores.duplicated(KEYS).any()
            or not np.isfinite(scores.score).all()
            or scores.date.max() > as_of
        ):
            raise ValueError(f"Invalid forecast rows for {name}")
        table = scores[[*KEYS, "score"]].set_index(KEYS).sort_index()
        if common is None:
            common = table.index
        if not table.index.equals(common):
            raise ValueError("Forecast arms must have identical eligible date/symbol keys")
        arm_tables[name] = table.reset_index()

    realized = labels[[*KEYS, *target_columns, *end_columns]].set_index(KEYS).reindex(common)
    maturity = realized[end_columns].le(as_of).all(axis=1)
    observed = np.isfinite(realized[target_columns]).all(axis=1)
    complete = (maturity & observed).groupby(level="date").all()
    mature_day = maturity.groupby(level="date").all()
    dates = complete.index[complete]
    evaluation_labels = realized.loc[realized.index.get_level_values("date").isin(dates)].reset_index()
    frames = {
        h: evaluation_labels[[*KEYS, f"target_h{h}", f"label_end_h{h}"]].rename(
            columns={f"target_h{h}": "target", f"label_end_h{h}": "label_end"}
        )
        for h in HORIZONS
    }
    if states is not None:
        _check_dates(states.index)
    metrics = {"groups": {}, "paired": {}, "paired_control": {}}
    metrics.update(
        signal_weeks=len(complete), complete_weeks=len(dates),
        incomplete_weeks=int((~complete).sum()),
        missing_mature_weeks=int((mature_day & ~complete).sum()),
        unmatured_or_unknown_weeks=int((~mature_day).sum()),
    )

    records = []
    tables = {}
    for name, scores in arm_tables.items():
        evaluated = scores.loc[scores.date.isin(dates)]
        metrics["groups"][name] = group = {}
        if evaluated.empty:
            continue
        for h in HORIZONS:
            horizon = f"H{h}"
            frame = frames[h]
            weekly = weekly_ranking(evaluated, frame, k, as_of=as_of).rename(
                columns={"precision_at_k": "top_decile_hit"}
            )
            weekly["bottom_decile_hit"] = _bottom_hits(evaluated, frame, k)
            weekly = weekly.loc[:, list(FORECAST_METRICS)]
            tables[name, h] = weekly
            if states is not None:
                weekly["state"] = states.reindex(weekly.index)
            group[horizon] = _forecast_means(weekly)
            if states is not None:
                group[horizon]["states"] = {
                    state: _forecast_means(weekly.loc[weekly.state.eq(state)])
                    for state in ("strong", "weak")
                }
                group[horizon]["unclassified_weeks"] = int(weekly.state.isna().sum())
            records.append(weekly.assign(model=name, horizon=h).reset_index())

    if len(dates):
        paired_dates = complete.loc[dates[0]:dates[-1]].index
        for name in arm_tables:
            control = (references or {}).get(name, reference)
            if name == control or control not in arm_tables:
                continue
            family = (family_sizes or {}).get(name, 1)
            metrics["paired_control"][name] = control
            metrics["paired"][name] = {
                f"H{h}": {
                    metric: _intervals(
                        (tables[name, h][metric] - tables[control, h][metric]).reindex(
                            paired_dates
                        ),
                        (4, 8), seed=seed, family_size=family,
                    )
                    for metric in FORECAST_METRICS
                }
                for h in HORIZONS
            }
    if records:
        return pd.concat(records, ignore_index=True), metrics
    return pd.DataFrame(columns=["date", *FORECAST_METRICS, "model", "horizon"]), metrics


def _forecast_means(weekly):
    return {"weeks": len(weekly), **{key: _finite_mean(weekly[key]) for key in FORECAST_METRICS}}


def market_regime(close, panel, *, ma_days=120, momentum_days=20, volatility_days=20):
    """Use H00300 closes and eligible adjusted-close moves known by each close."""
    _check_dates(close.index)
    if not np.isfinite(close).all() or (close <= 0).any():
        raise ValueError("Expected complete, positive total-return index closes")
    bars = panel.sort_values(KEYS)
    dates = pd.DatetimeIndex(bars.date.unique())
    if bars.empty or bars.duplicated(KEYS).any() or not dates.isin(close.index).all():
        raise ValueError("Expected one bar per symbol/session and matching benchmark coverage")
    index_slice = close.loc[dates[0]:dates[-1]].index
    # The original adapter starts each listing cohort at its first observed bar.
    # Subsequent missing quotes are represented using explicit carried valuations.
    suffix = bars.groupby("symbol").date.agg(["min", "size"])
    expected = len(index_slice) - index_slice.get_indexer(suffix["min"])
    if not dates.equals(index_slice) or not suffix["size"].eq(expected).all():
        raise ValueError("Benchmark and listing cohorts must share all sessions after listing")
    adjusted = bars.close * bars.adj_factor
    valid = np.isfinite(adjusted) & adjusted.gt(0)
    equity_returns = adjusted.where(valid).groupby(bars.symbol).pct_change(fill_method=None)
    observable = equity_returns.loc[bars.eligible & np.isfinite(equity_returns)]
    rising = observable.gt(0).groupby(bars.date).mean()
    index_return = close.pct_change(fill_method=None)
    prior_mean = close.shift().rolling(ma_days).mean()
    future_close = close.shift(-10)
    label_end = close.index.to_series().shift(-10)
    return pd.DataFrame(
        {
            "state": pd.Series(np.where(close > prior_mean, "strong", "weak"), index=close.index)
            .where(prior_mean.notna()),
            "momentum": close.pct_change(momentum_days, fill_method=None),
            "volatility": index_return.rolling(volatility_days).std(),
            "advancing_fraction": rising.reindex(close.index),
            "label": future_close.gt(close).astype(float).where(future_close.notna()),
            "label_end": label_end,
        }
    )


def rolling_market_probabilities(regime, *, train_days=252, min_train_days=120, seed=42):
    """Refit a date-level logistic model at each close using only matured examples."""
    _check_dates(regime.index)
    if not 2 <= min_train_days <= train_days:
        raise ValueError("Invalid classifier training window")
    usable = np.isfinite(regime[MARKET_FEATURES]).all(axis=1)
    observed = regime.loc[usable & regime.label.isin([0, 1]) & regime.label_end.notna()]
    if (observed.label_end <= observed.index).any():
        raise ValueError("Market label must mature after its signal date")
    rows = []
    for date, row in regime.loc[usable].iterrows():
        train = observed.loc[observed.label_end.le(date)].tail(train_days)
        if len(train) < min_train_days:
            continue
        prior = float(train.label.mean())
        probability = prior
        fallback = train.label.nunique() < 2
        if not fallback:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=1, random_state=seed))
            model.fit(train[MARKET_FEATURES], train.label)
            probability = float(model.predict_proba(regime.loc[[date], MARKET_FEATURES])[0, 1])
        rows.append(
            (date, probability, prior, row.label, row.label_end, fallback, len(train),
             train.index[0], train.index[-1], train.label_end.max())
        )
    return pd.DataFrame(
        rows, columns=[
            "date", "probability", "historical_prior", "label", "label_end", "fallback",
            "train_days", "train_start", "train_last_signal", "train_label_end",
        ]
    ).set_index("date")


def probability_report(probabilities, start, end):
    """Score both forecasts on the same mature labels available by this window's end."""
    result = {}
    rows = probabilities.loc[pd.Timestamp(start):pd.Timestamp(end)] if len(probabilities) else probabilities
    complete = rows.loc[rows.label_end.le(pd.Timestamp(end)) & rows.label.isin([0, 1])]
    for name in ("probability", "historical_prior"):
        bins = []
        probability = complete[name]
        buckets = np.minimum((5 * probability).astype(int), 4)
        for bucket in range(5):
            here = complete.loc[buckets.eq(bucket)]
            bins.append({
                "low": bucket / 5, "high": (bucket + 1) / 5, "n": len(here),
                "mean_probability": _finite_mean(here[name]),
                "positive_fraction": _finite_mean(here.label),
            })
        result[name] = {
            "auc": float(roc_auc_score(complete.label, probability))
            if complete.label.nunique() == 2 else None,
            "brier": _finite_mean((probability - complete.label) ** 2),
            "calibration": bins,
        }
    result["predictions"] = len(rows)
    result["observations"] = len(complete)
    result["fallbacks"] = int(complete.fallback.sum())
    result["brier_improved"] = bool(len(complete)) and (
        result["probability"]["brier"] < result["historical_prior"]["brier"]
    )
    return result


def _scenario(window, bps):
    return window.get(bps, window.get(str(bps), {}))


def _screen_metrics(windows, name, required_windows):
    cells = {}
    for window in (*required_windows, "continuous"):
        for bps in ((5,) if window == "continuous" else (5, 10)):
            row = _scenario(windows.get(window, {}), bps)
            fields = (
                ("annualized_return", "max_drawdown", "turnover") if window == "continuous"
                else ("net_return", "max_drawdown")
            )
            if not all(isinstance(row.get(key), (int, float)) and math.isfinite(row[key])
                       for key in fields):
                return None, f"Missing complete comparison for {name}, {window}, {bps} basis points"
            cells[window, bps] = row
    return cells, None


def screen_candidates(results, *, windows, weak_window, reference="H5", allow_selection):
    """Apply all preregistered deployment gates, then rank a maximum of one challenger."""
    if len(windows) != 3 or len(set(windows)) != 3 or weak_window not in windows:
        raise ValueError("Expected three different registered development windows")
    baseline, baseline_error = _screen_metrics(results.get(reference, {}), reference, windows)
    checks, qualified = {}, []
    for name, rows in results.items():
        if name == reference:
            continue
        arm, error = _screen_metrics(rows, name, windows)
        if error or baseline_error:
            checks[name] = {"status": "BLOCKED", "reason": error or baseline_error}
            continue
        by_slippage = {}
        for bps in (5, 10):
            candidate = [arm[w, bps] for w in windows]
            prior = [baseline[w, bps]["net_return"] for w in windows]
            returns = [row["net_return"] for row in candidate]
            gains = [gain - base for gain, base in zip(returns, prior, strict=True)]
            by_slippage[str(bps)] = {
                "all_drawdowns_below_30pct": all(row["max_drawdown"] < 0.30 for row in candidate),
                "at_least_two_windows_improve": sum(gain > 0 for gain in gains) >= 2,
                "worst_window_not_worse": min(returns) >= min(prior),
                "returns_increment_by_window": dict(zip(windows, gains, strict=True)),
            }
        weak_gain = by_slippage["5"]["returns_increment_by_window"][weak_window]
        continuous = arm["continuous", 5]
        continuous_gain = continuous["annualized_return"] - baseline["continuous", 5]["annualized_return"]
        gate = weak_gain > 0 and continuous_gain > 0 and all(
            value for conditions in by_slippage.values() for value in conditions.values()
            if isinstance(value, bool)
        )
        priority = (
            -min(by_slippage["10"]["returns_increment_by_window"].values()),
            continuous["max_drawdown"], continuous["turnover"], name,
        )
        checks[name] = {
            "status": "PASS" if gate and allow_selection else "FAIL" if not gate else "BLOCKED",
            "numerical_gate_passed": gate,
            "valid_baseline_and_data": bool(allow_selection),
            "weak_window_5bps_increment": weak_gain,
            "continuous_annualized_increment": continuous_gain,
            "by_slippage": by_slippage,
        }
        if gate and allow_selection:
            qualified.append(priority)
    return {"selected": min(qualified)[-1] if qualified else None, "checks": checks}


def pressure_report(daily, threshold=0.30, *, holdings=None):
    """Locate the first close crossing the pressure ceiling in the actual ledger."""
    _check_dates(pd.DatetimeIndex(daily.date))
    hits = daily.loc[daily.drawdown.ge(threshold)]
    hit = hits.iloc[0] if len(hits) else None
    result = {
        "threshold": threshold,
        "touched": hit is not None,
        "first_date": hit.date.date().isoformat() if hit is not None else None,
        "exposure_at_first_touch": float(hit.exposure) if hit is not None else None,
        "equity_at_first_touch": float(hit.equity) if hit is not None else None,
        "max_drawdown": float(daily.drawdown.max()),
    }
    if holdings is not None:
        at_hit = holdings.loc[holdings.date.eq(hit.date)] if hit is not None else holdings.iloc[:0]
        result["holdings_at_first_touch"] = [
            {
                "symbol": row.symbol,
                "portfolio_fraction": float(row.marked_cny / hit.equity),
                "blocked_sale": bool(row.blocked_sale),
                "suspended": bool(row.suspended),
            }
            for row in at_hit.sort_values(["marked_cny", "symbol"], ascending=[False, True])
            .itertuples(index=False)
        ]
    return result


def reserve_gate(reference, candidate, *, pressures, candidate_selected=True):
    """Compare frozen reserve scenarios and combine the documented pressure gates."""
    comparisons = {}
    complete = True
    for bps in (5, 10):
        ref = _scenario(reference, bps)
        arm = _scenario(candidate, bps)
        values = (ref.get("net_return"), arm.get("net_return"), arm.get("max_drawdown"))
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in values):
            comparisons[str(bps)] = None
            complete = False
            continue
        comparisons[str(bps)] = {
            "net_return_at_least_baseline": arm["net_return"] >= ref["net_return"],
            "drawdown_below_30pct": arm["max_drawdown"] < 0.30,
        }
    stress = pressures.get("20bps", pressures.get("20"))
    delay = pressures.get("delay")
    pressure_complete = stress is not None and delay is not None and all(
        isinstance(row, dict) and isinstance(row.get("touched"), bool)
        for row in pressures.values()
    )
    numerical_pass = complete and pressure_complete and all(
        all(row.values()) for row in comparisons.values()
    ) and not any(row["touched"] for row in pressures.values())
    return {
        "scenarios": comparisons,
        "pressures": pressures,
        "audit_complete": complete and pressure_complete,
        "diagnostic_only": not candidate_selected,
        "numerical_gate_passed": numerical_pass,
        "eligible_for_observation": numerical_pass and candidate_selected,
    }


def terminal_stress(daily, blocked_positions, *, suspended_positions=None):
    """Revalue unsold positions at the last close under 0%, 30%, and 100% haircuts.

    Positions are marked CNY by symbol. If only one map is provided, all blocked
    positions are treated as awaiting resumption.
    """
    nav = daily.set_index("date").equity.astype(float)
    _check_dates(nav.index)
    suspended_positions = blocked_positions if suspended_positions is None else suspended_positions
    amounts = [*blocked_positions.values(), *suspended_positions.values()]
    if not np.isfinite(nav).all() or (nav <= 0).any() or any(
        not math.isfinite(value) or value < 0 for value in amounts
    ) or any(v != blocked_positions.get(s) for s, v in suspended_positions.items()):
        raise ValueError("Expected positive ledger equity and valid blocked marks")
    last = nav.iloc[-1]
    total = sum(blocked_positions.values())
    awaiting = sum(suspended_positions.values())
    if total > last + 1e-8:
        raise ValueError("Blocked valuation exceeds the terminal equity")
    stresses = {}
    for pct in (0, 30, 100):
        ending = max(float(last - awaiting * pct / 100), 0.0)
        drawdown = max(float(daily.drawdown.max()), 1 - ending / float(nav.max()))
        stresses[str(pct)] = {
            "impairment_cny": float(awaiting * pct / 100),
            "final_equity_cny": ending,
            "final_net_return": ending / float(nav.iloc[0]) - 1,
            "max_drawdown": drawdown,
        }
    return {
        "blocked_marks_cny": {s: float(v) for s, v in sorted(blocked_positions.items())},
        "blocked_value_cny": float(total),
        "blocked_fraction": float(total / last),
        "suspended_symbols": sorted(suspended_positions),
        "suspended_value_cny": float(awaiting),
        "stresses": stresses,
    }


def trade_regime_report(daily, orders, states):
    """Group returns and trading by the state known at the preceding close."""
    _check_dates(states.index)
    book = daily.set_index("date")
    _check_dates(book.index)
    day = book.iloc[1:].copy()
    day["daily_return"] = book.equity.pct_change(fill_method=None).iloc[1:]
    previous = states.shift().reindex(day.index).fillna("unclassified")
    stale = orders.date.map(previous).fillna("unclassified")
    result = {}
    for state in ("strong", "weak", "unclassified"):
        marked = day.loc[previous.eq(state)]
        selected = orders.loc[stale.eq(state)]
        executed = selected.quantity.gt(0)
        result[state] = {
            "days": len(marked),
            "conditional_compounded_return": float((1 + marked.daily_return).prod() - 1)
            if len(marked) else None,
            "mean_daily_return": _finite_mean(marked.daily_return),
            "mean_exposure": _finite_mean(marked.exposure),
            "orders": len(selected),
            "filled_orders": int(executed.sum()),
            "blocked_buy_orders": int((selected.side.eq("buy") & selected.status.eq("blocked")).sum()),
            "blocked_sell_orders": int((selected.side.eq("sell") & selected.status.eq("blocked")).sum()),
            "fees_cny": float(selected.fee.sum()),
            "turnover": float((selected.quantity * selected.price).sum() / (2 * marked.equity.mean()))
            if len(marked) else None,
            "halted_days": int(marked.halted.sum()),
        }
    return result


def reconstruct_ledger(panel, daily, orders, initial_cash):
    """Rebuild each cash and position close from fills without the simulator's state."""
    dates = pd.DatetimeIndex(daily.date)
    _check_dates(dates)
    if not orders.date.isin(dates).all() or (orders.quantity < 0).any():
        raise ValueError("Order outside the book or negative fill quantity")
    if not orders.side.isin(["buy", "sell"]).all():
        raise ValueError("Unexpected order side")
    if orders.loc[orders.quantity.eq(0), "fee"].ne(0).any():
        raise ValueError("Unfilled order has a charged fee")
    if not math.isfinite(initial_cash) or initial_cash <= 0:
        raise ValueError("Expected positive starting cash")
    effective = orders.loc[orders.quantity.gt(0)].copy()
    executions = {
        date: list(frame.itertuples(index=False)) for date, frame in effective.groupby("date")
    }
    panels = panel.loc[panel.date.isin(dates)]
    if panels.duplicated(KEYS).any():
        raise ValueError("Duplicate market bar in the ledger")
    holdings = {}
    last_factors = {}
    cash, last_equity = float(initial_cash), float(initial_cash)
    marks, realized = [], []
    for date, frame in panels.groupby("date", sort=True):
        bars = frame.set_index("symbol")
        for symbol, quantity in list(holdings.items()):
            row = bars.loc[symbol]
            converted = quantity * (row.adj_factor / last_factors[symbol])
            integer = math.floor(converted)
            cash += (converted - integer) * row.open
            if integer:
                holdings[symbol] = integer
            else:
                del holdings[symbol]
        before_fills = cash + sum(quantity * bars.at[s, "open"] for s, quantity in holdings.items())
        for fill in executions.get(date, ()):
            if fill.symbol not in bars.index or int(fill.quantity) != fill.quantity:
                raise ValueError("Missing market quote or fractional execution")
            delta = int(fill.quantity) * (1 if fill.side == "buy" else -1)
            shares = holdings.get(fill.symbol, 0) + delta
            cash -= delta * fill.price + fill.fee
            if shares < 0 or cash < -1e-7:
                raise ValueError("Committed fill would result in an uncovered position or cash debit")
            if shares:
                holdings[fill.symbol] = shares
            else:
                del holdings[fill.symbol]
        invested = 0.0
        for symbol, quantity in holdings.items():
            bar = bars.loc[symbol]
            last_factors[symbol] = bar.adj_factor
            mark = quantity * bar.close
            invested += mark
            marks.append((date, symbol, quantity, mark, not bool(bar.can_sell), bar.amount == 0))
        equity = cash + invested
        realized.append((date, equity, cash, invested / equity, before_fills - last_equity,
                         equity - before_fills))
        last_equity = equity
    rebuilt = pd.DataFrame(realized, columns=[
        "date", "equity", "cash", "exposure", "overnight_pnl_cny", "intraday_net_pnl_cny",
    ])
    compared = ["date", "equity", "cash", "exposure"]
    try:
        pd.testing.assert_frame_equal(
            rebuilt[compared], daily[compared].reset_index(drop=True), rtol=1e-12, atol=1e-8,
        )
    except AssertionError as exc:
        raise ValueError("Independent cash, holding, and NAV audit differs from the ledger") from exc
    positions = pd.DataFrame(marks, columns=[
        "date", "symbol", "quantity", "marked_cny", "blocked_sale", "suspended",
    ])
    return rebuilt, positions
