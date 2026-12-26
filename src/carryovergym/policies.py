"""Reference policies, from fixed plans to a small learned rule."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .env import CrossoverEnv
from .model import Trial

Policy = Callable[[CrossoverEnv, np.random.Generator], int]


def williams(v: int) -> np.ndarray:
    """Williams design: every treatment follows every other equally often.

    v sequences for even v, 2 v for odd v; one line is one sequence of v periods.
    """
    first = [0]
    for k in range(1, v):
        first.append((k + 1) // 2 if k % 2 else v - k // 2)
    square = (np.array(first)[None] + np.arange(v)[:, None]) % v
    return square if v % 2 == 0 else np.vstack([square, square[:, ::-1]])


def random_policy(env: CrossoverEnv, rng) -> int:
    return int(rng.integers(env.trial.treatments))


class FixedPlan:
    """Follow a plan that was made before the trial, whatever happens."""

    def __init__(self, sequences: np.ndarray):
        self.sequences = np.asarray(sequences)
        self.plan = None

    def __call__(self, env: CrossoverEnv, rng) -> int:
        t = env.trial
        if env.period == 0 and np.all(env.plan < 0):
            s = self.sequences
            if s.shape[1] < t.periods:  # more periods than the square has: start again
                s = np.hstack([s] * (t.periods // s.shape[1] + 1))
            rows = np.concatenate([rng.permutation(len(s)) for _ in range(t.units // len(s) + 1)])
            self.plan = rng.permutation(t.treatments)[s[rows[: t.units], : t.periods]]
        return int(self.plan[env.unit, env.period])


def greedy(env: CrossoverEnv, rng) -> int:
    """The treatment that helps most right now; ties are broken at random."""
    g = env.precision.gains(env.unit, env.period, env.plan[env.unit])
    return int(rng.choice(np.flatnonzero(g >= g.max() - 1e-9)))


def features(env: CrossoverEnv) -> np.ndarray:
    """One row for each treatment. Renaming treatments permutes the rows."""
    t, v, u, p = env.trial, env.trial.treatments, env.unit, env.period
    h = env.plan[u]
    now = env.plan[:, p]
    here = np.bincount(now[now >= 0], minlength=v)
    total = np.bincount(env.plan[env.plan >= 0], minlength=v)
    own = np.bincount(h[h >= 0], minlength=v)
    follow = env.pairs[h[p - 1]] if p > 0 else np.zeros(v)
    same = (np.arange(v) == h[p - 1]).astype(float) if p > 0 else np.zeros(v)
    g = env.precision.gains(u, p, h)
    centre = [x - x.mean() for x in (here * v / t.units, total / t.periods, own, follow, same)]
    return np.stack([*centre, (g - g.mean()) / (g.std() + 1e-12)], 1)


FEATURES = ("copies in this period", "copies in total", "copies in this unit",
            "times it followed the last one", "same as the last one", "gain right now")  # fmt: skip


class LinearPolicy:
    """Choose the treatment with the largest weighted sum of the features."""

    def __init__(self, weights):
        self.w = np.asarray(weights, float)

    def __call__(self, env: CrossoverEnv, rng) -> int:
        s = features(env) @ self.w
        return int(rng.choice(np.flatnonzero(s >= s.max() - 1e-9)))


class Rollout:
    """Look ahead: try each treatment, finish the trial with a base policy, repeat."""

    def __init__(self, base: Policy = greedy, futures: int = 4):
        self.base, self.futures = base, futures

    def __call__(self, env: CrossoverEnv, rng) -> int:
        v = env.trial.treatments
        seeds = rng.integers(2**32, size=self.futures)
        value = np.zeros(v)
        for a in range(v):
            for s in seeds:  # the same futures for every treatment
                e = clone(env)
                e.np_random = np.random.default_rng(s)
                r = np.random.default_rng(s)
                over = e.step(a)[2]
                while not over:
                    over = e.step(self.base(e, r))[2]
                value[a] += np.log(e.precision.criterion)
        return int(rng.choice(np.flatnonzero(value <= value.min() + 1e-9)))


def clone(env: CrossoverEnv) -> CrossoverEnv:
    e = CrossoverEnv(env.trial)
    e.plan, e.active, e.pairs = env.plan.copy(), env.active.copy(), env.pairs.copy()
    e.period, e.queue = env.period, list(env.queue)
    e.precision = env.precision.copy()
    return e


def resume(trial: Trial, plan, active=None, rng=None) -> CrossoverEnv:
    """The environment in the state of a real trial that is under way.

    plan: one line per unit, one column per period, with the treatments given so far and -1
    where nothing was given (yet). active: False for units that have left. By default these are
    the units without a treatment in the last period that has begun, which is right between two
    periods. In the middle of a period, say who is still there.
    """
    plan = np.array(plan, int)
    if plan.shape != (trial.units, trial.periods):
        raise ValueError(f"the plan needs {trial.units} units x {trial.periods} periods")
    if plan.min() < -1 or plan.max() >= trial.treatments:
        raise ValueError(f"treatments are 0 to {trial.treatments - 1}, or -1")
    given = plan >= 0
    if np.any(given[:, 1:] & ~given[:, :-1]):
        raise ValueError("a unit cannot return after it missed a period")
    started = np.flatnonzero(given.any(0))
    last = int(started[-1]) if len(started) else 0
    if active is None:
        active = given[:, last] if len(started) else np.ones(trial.units, bool)
    active = np.array(active, bool)
    env = CrossoverEnv(trial)
    env.reset(seed=None if rng is None else int(rng.integers(2**32)))
    for p in range(last + 1):
        for u in np.flatnonzero(given[:, p]):
            env.precision.observe(int(u), p, int(plan[u, p]), plan[u])
            if p > 0:
                env.pairs[plan[u, p - 1], plan[u, p]] += 1
    waiting = np.flatnonzero(active & ~given[:, last])
    if len(waiting) == 0 and last + 1 < trial.periods:
        last += 1
        waiting = np.flatnonzero(active)
    env.plan, env.active, env.period = plan, active, last
    env.queue = [int(u) for u in waiting]
    return env


def suggest(trial: Trial, plan, active=None, policy: Policy = greedy, rng=None) -> dict[int, int]:
    """Treatments for the units that wait for one in the current period: {unit: treatment}."""
    rng = np.random.default_rng(0) if rng is None else rng
    env, out = resume(trial, plan, active, rng), {}
    period = env.period
    while not env.done and env.period == period:
        u = env.unit
        out[u] = policy(env, rng)
        env.step(out[u])
    return out


def run(trial: Trial, policy: Policy, seed: int) -> float:
    """Average variance of a treatment comparison at the end of one trial."""
    env = CrossoverEnv(trial)
    env.reset(seed=seed)
    rng = np.random.default_rng([seed, 1])
    while not env.done:
        env.step(policy(env, rng))
    return env.precision.criterion


def evaluate(trial: Trial, policy: Policy, episodes: int = 200, seed: int = 0) -> np.ndarray:
    """Final variances of many trials. The same seeds give the same dropouts."""
    return np.array([run(trial, policy, seed + k) for k in range(episodes)])


def cross_entropy(
    trials: list[Trial], generations: int = 15, population: int = 40, elite: int = 8,
    episodes: int = 6, seed: int = 0,
) -> tuple[np.ndarray, list[float]]:  # fmt: skip
    """Learn the weights of `LinearPolicy` with the cross-entropy method.

    Every generation draws weights from a normal distribution, plays the same trials with
    all of them and refits the distribution to the best ones.
    """
    rng = np.random.default_rng(seed)
    mean, sd = np.zeros(len(FEATURES)), np.ones(len(FEATURES))
    mean[-1] = 1.0
    history = []
    for g in range(generations):
        W = mean + sd * rng.normal(size=(population, len(mean)))
        W[0] = mean
        cost = np.array([
            np.mean([np.log(run(t, LinearPolicy(w), 10_000 * g + e)) for t in trials for e in range(episodes)])
            for w in W])  # fmt: skip
        best = W[np.argsort(cost)[:elite]]
        mean, sd = best.mean(0), best.std(0) + 0.05 * 0.8**g
        history.append(float(cost.min()))
    return mean, history
