"""The crossover model and a running measure of its precision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Trial:
    """A crossover or repeated-measures trial.

    units receive one of `treatments` in each of `periods`. order: how many periods a
    treatment keeps acting after it was replaced (1 or 2). dropout: chance that a unit
    leaves for good after each period. rho: AR(1) correlation of the errors of one unit.
    drift: SD of the slope of a unit's own linear change over time (0 = none).
    weight_carry: importance of the first carry-over effects next to the direct effects.
    prior_sd: SD of the treatment effects in units of the error SD.
    """

    treatments: int = 4
    units: int = 12
    periods: int = 4
    order: int = 1
    dropout: float = 0.1
    rho: float = 0.0
    drift: float = 0.0
    weight_carry: float = 0.0
    prior_sd: float = 3.0

    def __post_init__(self):
        if self.order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        if self.treatments < 2 or self.units < 2 or self.periods < 2:
            raise ValueError("need at least two treatments, units and periods")
        if not 0 <= self.dropout < 1 or not -1 < self.rho < 1:
            raise ValueError("dropout must be in [0, 1) and rho in (-1, 1)")


class Precision:
    """Posterior covariance of all effects, updated one observation at a time.

    Effects: direct, carry-over of each order, periods, units and, if the trial has
    drift, one slope per unit. Periods and units have a very wide prior, so they act like
    fixed effects. Correlated errors are removed by the usual AR(1) differencing.
    """

    def __init__(self, t: Trial):
        self.t = t
        v = t.treatments
        slopes = t.units if t.drift > 0 else 0
        self.size = v * (1 + t.order) + t.periods + t.units + slopes
        prior = np.full(self.size, 1e3)
        prior[: v * (1 + t.order)] = t.prior_sd**2
        if slopes:
            prior[-slopes:] = t.drift**2
        self.S = np.diag(prior)
        centre = 2 / (v - 1) * (np.eye(v) - 1 / v)
        self.K = np.zeros((self.size, self.size))
        self.K[:v, :v] = centre
        self.K[v : 2 * v, v : 2 * v] = t.weight_carry * centre
        self.criterion = float(np.sum(self.K * self.S))

    def row(self, unit: int, period: int, a, history) -> np.ndarray:
        """Coefficients of one observation; `a` may be an array of treatments."""
        t, v = self.t, self.t.treatments
        a = np.atleast_1d(a)
        z = np.zeros((len(a), self.size))
        z[np.arange(len(a)), a] = 1
        for k in range(1, t.order + 1):
            if period >= k:
                z[:, k * v + history[period - k]] = 1
        base = v * (1 + t.order)
        z[:, base + period] = 1
        z[:, base + t.periods + unit] = 1
        if t.drift > 0:
            z[:, base + t.periods + t.units + unit] = period - (t.periods - 1) / 2
        return z

    def white_row(self, unit: int, period: int, a, history) -> np.ndarray:
        """Row after differencing, scaled to error variance 1."""
        z = self.row(unit, period, a, history)
        r = self.t.rho
        if r == 0 or period == 0:
            return z
        before = self.row(unit, period - 1, history[period - 1], history)
        return (z - r * before) / np.sqrt(1 - r * r)

    def gains(self, unit: int, period: int, history) -> np.ndarray:
        """Decrease of the criterion for each possible treatment (rank-one formula)."""
        z = self.white_row(unit, period, np.arange(self.t.treatments), history)
        Sz = z @ self.S
        return np.einsum("ij,ij->i", Sz @ self.K, Sz) / (1 + np.einsum("ij,ij->i", Sz, z))

    def observe(self, unit: int, period: int, a: int, history) -> float:
        z = self.white_row(unit, period, a, history)[0]
        Sz = self.S @ z
        q = 1 + z @ Sz
        gain = float(Sz @ self.K @ Sz / q)
        self.S -= np.outer(Sz, Sz) / q
        self.criterion -= gain
        return gain

    def copy(self) -> Precision:
        c = object.__new__(Precision)
        c.t, c.size, c.K = self.t, self.size, self.K
        c.S, c.criterion = self.S.copy(), self.criterion
        return c
