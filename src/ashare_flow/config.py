"""Shared configuration for training and both simulation arms."""

import tomllib
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path


@dataclass(frozen=True)
class Config:
    initial_cash: float = 1_000_000
    top_k: int = 30
    max_weight: float = 0.05
    drawdown_limit: float = 0.30
    commission: float = 0.00025
    min_commission: float = 5.0
    transfer_fee: float = 0.00001
    stamp_tax: float = 0.0005
    slippage_bps: float = 5.0
    train_days: int = 126
    refit_weeks: int = 4
    horizon: int = 5
    seed: int = 42

    def __post_init__(self):
        for name, value in asdict(self).items():
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid numeric setting: {name}")
        for name in ("top_k", "train_days", "refit_weeks", "horizon", "seed"):
            if type(getattr(self, name)) is not int or (name != "seed" and getattr(self, name) < 1):
                raise ValueError(f"Invalid integer setting: {name}")
        if not (self.initial_cash > 0 and 0 < self.max_weight <= 1 and 0 < self.drawdown_limit < 1):
            raise ValueError("Check initial_cash, max_weight and drawdown_limit")
        if max(self.commission, self.transfer_fee, self.stamp_tax, self.slippage_bps / 1e4) >= 1:
            raise ValueError("Use fractional fee rates and slippage in basis points")

    @classmethod
    def load(cls, path: Path | None):
        if path is None:
            return cls()
        with path.open("rb") as fp:
            return cls(**tomllib.load(fp))
