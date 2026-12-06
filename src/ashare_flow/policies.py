"""Pre-specified volatility and expected-cost replacement rules."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .backtest import _fee, select_targets

FIXED = {"B0": 30, "B1": 45, "B2": 60, "B3": 90}
POLICIES = [*FIXED, "B4", "B5"]
MARGIN_BPS = 10


def historical_fees(date, config):
    """Rates used for the 2021–22 test. The existing 2023–26 books are unchanged."""
    if date >= pd.Timestamp("2023-08-28"):
        return config
    rate = 0.00002 if date < pd.Timestamp("2022-04-29") else 0.00001
    return replace(config, stamp_tax=0.001, transfer_fee=rate)


def volatility_ranks(index):
    """At each close compare current 20-day volatility to 126 prior estimates."""
    if not index.index.is_unique or not index.index.is_monotonic_increasing:
        raise ValueError("Expect sorted unique benchmark sessions")
    if not np.isfinite(index).all() or (index <= 0).any():
        raise ValueError("Missing or invalid benchmark prices")
    vol = index.pct_change(fill_method=None).rolling(20).std()
    past = vol.shift(1).rolling(126)
    low, high = past.quantile(1 / 3), past.quantile(2 / 3)
    rank = pd.Series(45, index=index.index)
    rank.loc[vol > low] = 60
    rank.loc[vol > high] = 90
    return rank


def switch_threshold(budget, cfg, margin_bps=MARGIN_BPS):
    """Approximate equal-notional replacement cost per yuan at the signal close."""
    if budget <= 0:
        return np.inf
    fees = _fee(budget, "buy", cfg) + _fee(budget, "sell", cfg)
    return fees / budget + (2 * cfg.slippage_bps + margin_bps) / 10_000


def cost_targets(ranked, positions, scores, k, threshold):
    """Pair the strongest remaining entrant with the weakest admissible incumbent."""
    held = [s for s in ranked if positions.get(s, 0) > 0][:k]
    chosen = set(held)
    leaders = ranked[:k]
    outsiders = [s for s in leaders if s not in chosen]
    vacancies = k - len(held)
    chosen.update(outsiders[:vacancies])
    protected = set(leaders)
    replaceable = [s for s in reversed(held) if s not in protected]
    attempts = swaps = 0
    for new, old in zip(outsiders[vacancies:], replaceable, strict=False):
        attempts += 1
        if scores[new] - scores[old] <= threshold:
            # Later pairs can only have smaller predicted improvements.
            break
        chosen.remove(old)
        chosen.add(new)
        swaps += 1
    return [s for s in ranked if s in chosen], attempts, swaps


class Replacement:
    """One diagnostic log per model, policy and scenario. Only observes close data."""

    def __init__(self, name, ranks, scores):
        if name not in ("B4", "B5"):
            raise ValueError("Unknown dynamic policy")
        self.name = name
        self.ranks = ranks
        self.scores = scores
        self.events = []

    def __call__(self, date, ranked, positions, equity, cap, rates):
        k = rates.top_k
        if self.name == "B4":
            rank = int(self.ranks.at[date])
            self.events.append({"date": date, "hold_rank": rank})
            return select_targets(ranked, positions, k, rank)
        threshold = switch_threshold(equity * min(rates.max_weight, cap / k), rates)
        selected, attempts, swaps = cost_targets(ranked, positions, self.scores[date], k, threshold)
        self.events.append(
            {
                "date": date,
                "threshold_bps": threshold * 10000 if cap else None,
                "evaluated": attempts,
                "approved": swaps,
            }
        )
        return selected
