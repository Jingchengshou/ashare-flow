"""Signal-close industry limits and monitoring of actual closing exposures."""

from collections import Counter, defaultdict
from math import fsum

import pandas as pd

LIMITS = {"C30": 0.30, "C20": 0.20, "C15": 0.15, "R20": 0.20}


def industry(bar):
    return "unknown" if bar.industry.startswith("unclassified") else bar.industry


def distribute(ceilings, budget):
    """Equal weights with individual upper bounds, leaving infeasible amounts in cash."""
    remaining = budget
    ordered = sorted(ceilings.items(), key=lambda item: item[1])
    result = {}
    for i, (name, limit) in enumerate(ordered):
        share = remaining / (len(ordered) - i)
        if limit >= share:
            result.update(dict.fromkeys((s for s, _ in ordered[i:]), share))
            break
        result[name] = limit
        remaining = max(0.0, remaining - limit)
    return result


class Allocation:
    """Each instance belongs to one simulation and observes no future prices."""

    def __init__(self, name, *, benchmark=None, matched=None):
        if name not in (*LIMITS, "C0", "CR", "Q20", "W1", "W2", "free"):
            raise ValueError("Unknown allocation rule")
        if name == "CR" and benchmark is None or name == "Q20" and matched is None:
            raise ValueError("Missing reference weights")
        self.name = name
        self.benchmark = benchmark
        self.matched = matched
        self.gross = {}
        self.plans = []
        self.closes = []
        self.active = None

    def limit(self, sector):
        if self.name == "CR":
            return min(1.0, self.benchmark[self.active].get(sector, 0.0) + 0.10)
        return LIMITS.get(self.name, 1.0)

    def __call__(self, date, selected, quotes, cap, cfg):
        self.active = date
        same = {s: industry(quotes[s]) for s in selected}
        counts = Counter(same.values())
        usual = min(cap / cfg.top_k, cfg.max_weight)
        ceilings = {s: min(cfg.max_weight, self.limit(g) / counts[g]) for s, g in same.items()}
        if self.name == "R20":
            weights = distribute(ceilings, cap)
        else:
            ceiling = min(usual, self.matched[date] / cfg.top_k) if self.name == "Q20" else usual
            weights = {s: min(ceiling, limit) for s, limit in ceilings.items()}
        planned = defaultdict(float)
        for s, w in weights.items():
            planned[same[s]] += w
        if any(w > self.limit(g) + 1e-12 for g, w in planned.items()):
            raise ValueError("Industry target exceeded")
        self.gross[date] = fsum(weights.values())
        self.plans.append(
            (
                date,
                cap,
                self.gross[date],
                max(planned.values(), default=0.0),
                max(0.0, usual * len(selected) - self.gross[date]),
            )
        )
        return weights

    def observe(self, date, weights, quotes):
        # The applicable CR bounds change only at the next scheduled execution.
        actual = defaultdict(float)
        for s, w in weights.items():
            actual[industry(quotes[s])] += w
        overshoot = max([0.0, *(w - self.limit(g) for g, w in actual.items())])
        self.closes.append((date, max(actual.values(), default=0.0), overshoot))

    def report(self, path):
        plan = pd.DataFrame(self.plans, columns=["date", "cap", "gross", "largest", "unused"])
        daily = pd.DataFrame(self.closes, columns=["date", "largest", "overshoot"])
        plan.to_csv(path / "targets.csv", index=False)
        daily.to_csv(path / "concentration.csv", index=False)
        return {
            "signals": len(plan),
            "mean_target": float(plan.gross.mean()),
            "mean_unused": float(plan.unused.mean()),
            "max_target_sector": float(plan.largest.max()),
            "mean_close_sector": float(daily.largest.mean()),
            "max_close_sector": float(daily.largest.max()),
            "overshoot_days": int((daily.overshoot > 1e-10).sum())
            if self.name in (*LIMITS, "CR")
            else None,
            "max_overshoot": float(daily.overshoot.max()) if self.name in (*LIMITS, "CR") else None,
        }
