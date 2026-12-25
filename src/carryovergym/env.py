"""Gymnasium environment: allocate treatments while the trial runs."""

from __future__ import annotations

from dataclasses import asdict

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .model import Precision, Trial


class CrossoverEnv(gym.Env):
    """One step gives one unit its treatment for the current period.

    Action: the treatment (0, ..., v - 1).
    Reward: decrease of the logarithm of the average variance of a treatment comparison.
    The sum over an episode is the total improvement over the prior, whatever the path.
    Between periods, units drop out at random. The trial ends after the last period or
    when nobody is left.

    The yields never enter: in a linear model precision does not depend on them. What
    makes the problem sequential is that dropout is not known in advance.
    """

    metadata = {"render_modes": ["ansi"], "render_fps": 1}

    def __init__(self, trial: Trial | None = None, render_mode: str | None = None, **kw):
        self.trial = Trial(**kw) if trial is None else trial
        self.render_mode = render_mode
        t, v = self.trial, self.trial.treatments
        self.action_space = spaces.Discrete(v)
        # see `observation` for the layout
        self.size = 3 + (t.order + 1) * v + v + v + v * v
        self.observation_space = spaces.Box(-1.0, np.inf, (self.size,), np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        t = self.trial
        self.plan = np.full((t.units, t.periods), -1)
        self.active = np.ones(t.units, bool)
        self.precision = Precision(t)
        self.period = 0
        self.queue = list(self.np_random.permutation(t.units))
        self.pairs = np.zeros((t.treatments, t.treatments))
        return self.observation(), self.info()

    @property
    def unit(self) -> int:
        return int(self.queue[0])

    @property
    def done(self) -> bool:
        return not self.queue

    def step(self, action):
        if self.done:
            raise RuntimeError("the trial is over; call reset()")
        a, u, p = int(action), self.unit, self.period
        if not 0 <= a < self.trial.treatments:
            raise ValueError("unknown treatment")
        before = self.precision.criterion
        self.precision.observe(u, p, a, self.plan[u])
        self.plan[u, p] = a
        if p > 0:
            self.pairs[self.plan[u, p - 1], a] += 1
        self.queue.pop(0)
        if not self.queue and p + 1 < self.trial.periods:
            stays = self.np_random.random(self.trial.units) >= self.trial.dropout
            self.active &= stays
            self.period += 1
            self.queue = list(self.np_random.permutation(np.flatnonzero(self.active)))
        reward = float(np.log(before / self.precision.criterion))
        return self.observation(), reward, self.done, False, self.info()

    def observation(self) -> np.ndarray:
        """[period, share of active units, share of this period done | treatments given to
        this unit 1, 2, ... periods ago (one-hot) | how often this unit had each
        treatment | copies in this period | table previous x current treatment]."""
        t, v = self.trial, self.trial.treatments
        head = [self.period / t.periods, self.active.mean(), 0.0]
        lags = np.zeros((t.order + 1, v))
        own = np.zeros(v)
        if not self.done:
            n = max(1, self.active.sum())
            head[2] = 1 - len(self.queue) / n
            h = self.plan[self.unit]
            for k in range(1, t.order + 2):
                if self.period >= k:
                    lags[k - 1, h[self.period - k]] = 1
            own = np.bincount(h[h >= 0], minlength=v) / t.periods
        now = self.plan[:, self.period]
        here = np.bincount(now[now >= 0], minlength=v) * v / t.units
        table = self.pairs * v * v / (t.units * t.periods)
        return np.concatenate([head, lags.ravel(), own, here, table.ravel()]).astype(np.float32)

    def info(self) -> dict:
        return {"pair_variance": self.precision.criterion, "active": int(self.active.sum())}

    def render(self) -> str:
        """The plan so far: one line for each unit, one letter for each period."""
        return "\n".join(
            "".join("." if k < 0 else chr(65 + k) for k in row) + ("" if a else "  left")
            for row, a in zip(self.plan, self.active)
        )

    def __repr__(self) -> str:
        return f"CrossoverEnv({asdict(self.trial)})"
