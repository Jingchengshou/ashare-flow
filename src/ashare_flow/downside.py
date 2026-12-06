"""Point-in-time entry filters for the downside study."""

import pandas as pd

from .backtest import select_targets
from .model import walk_forward

PENALTY = 0.02
RULES = ("D0", "D1", "D2", "D3", "D4")


def add_risk(frozen, frame, cfg, with_flow):
    forecast = walk_forward(frame, cfg, with_flow, objective="downside")
    forecast = forecast.loc[forecast.date >= frozen.date.min()].reset_index(drop=True)
    keys = ["date", "symbol", "trained_through"]
    if not frozen[keys].equals(forecast[keys]) or (forecast.trained_through > forecast.date).any():
        raise ValueError("Downside and return forecasts must share candidates and cutoffs")
    if not forecast.score.between(0, 1).all():
        raise ValueError("Expected downside probabilities in [0, 1]")
    return frozen.assign(risk=forecast.score)


def high_risk(scores):
    ranked = scores.sort_values(["date", "risk", "symbol"], ascending=[True, False, True])
    return {day: set(g.symbol.iloc[: (len(g) + 4) // 5]) for day, g in ranked.groupby("date")}


class EntryPolicy:
    """Use the current close only. No substitution or redistribution after a veto."""

    def __init__(self, rule, hold_rank, high, quotas=None):
        if rule not in RULES or (rule == "D4") != (quotas is not None):
            raise ValueError("Expected a known rule and quotas only for D4")
        self.rule, self.hold_rank = rule, hold_rank
        self.high, self.quotas = high, quotas
        self.entries = {}
        self.matched = {}
        self.proposed = {}

    def __call__(self, date, eligible, positions, equity, cap, cfg):
        chosen = select_targets(eligible, positions, cfg.top_k, self.hold_rank)
        fresh = [s for s in chosen if not positions.get(s, 0)]
        self.proposed[date] = fresh
        if self.rule in ("D1", "D3"):
            accepted = [s for s in fresh if s not in self.high[date]]
        elif self.rule == "D4":
            accepted = fresh[: self.quotas[date]]
        else:
            accepted = fresh
        self.entries[date] = accepted
        self.matched[date] = fresh[: len(accepted)]
        return [s for s in chosen if positions.get(s, 0) or s in accepted]

    def log(self):
        return pd.DataFrame(
            [
                (day, symbol, symbol in self.entries[day], symbol in self.matched[day])
                for day, names in self.proposed.items()
                for symbol in names
            ],
            columns=["date", "symbol", "accepted", "matched"],
        )
