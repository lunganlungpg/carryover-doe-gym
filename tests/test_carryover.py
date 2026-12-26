import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import carryovergym as G


@pytest.fixture
def rng():
    return np.random.default_rng(1)


@pytest.mark.parametrize("v", [2, 4, 5, 6, 7])
def test_williams_balance(v):
    s = G.williams(v)
    pairs = np.zeros((v, v))
    np.add.at(pairs, (s[:, :-1].ravel(), s[:, 1:].ravel()), 1)
    times = len(s) // v
    assert np.array_equal(pairs, times * (1 - np.eye(v)))
    assert all(np.array_equal(np.bincount(c), [times] * v) for c in s.T)


def test_gymnasium_api():
    env = gym.make("carryovergym/Crossover-v0", treatments=3, units=6, periods=3)
    check_env(env.unwrapped, skip_render_check=True)
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs) and info["active"] == 6
    text = gym.make("carryovergym/Crossover-v0", render_mode="ansi")
    text.reset(seed=1)
    text.step(2)
    assert "C" in text.render()


def play(env, policy, rng, seed=0):
    env.reset(seed=seed)
    total = 0.0
    while not env.done:
        total += env.step(policy(env, rng))[1]
    return total


def test_rewards_add_up(rng):
    env = G.CrossoverEnv(dropout=0.2, order=2, periods=5)
    env.reset(seed=3)
    start = env.precision.criterion
    total = play(env, G.random_policy, rng, 3)
    assert total == pytest.approx(np.log(start / env.precision.criterion))


@pytest.mark.parametrize(
    "kw", [{}, dict(order=2), dict(rho=0.5), dict(drift=0.3, weight_carry=0.5)]
)
def test_running_precision_matches_batch_formula(kw, rng):
    """The updates agree with inverting the full precision matrix at the end."""
    t = G.Trial(treatments=3, units=6, periods=4, dropout=0.2, **kw)
    env = G.CrossoverEnv(t)
    play(env, G.random_policy, rng, 5)
    p = G.Precision(t)
    Z, unit, period = [], [], []
    for u in range(6):
        for k in range(4):
            if env.plan[u, k] >= 0:
                Z.append(p.row(u, k, env.plan[u, k], env.plan[u])[0])
                unit.append(u)
                period.append(k)
    Z, unit, period = np.array(Z), np.array(unit), np.array(period)
    V = np.where(unit[:, None] == unit[None], t.rho ** np.abs(period[:, None] - period[None]), 0.0)
    S = np.linalg.inv(np.linalg.inv(p.S) + Z.T @ np.linalg.solve(V, Z))
    assert np.sum(p.K * S) == pytest.approx(env.precision.criterion, rel=1e-6)


def test_gains_predict_the_update(rng):
    env = G.CrossoverEnv(rho=0.4)
    env.reset(seed=0)
    for _ in range(30):
        g = env.precision.gains(env.unit, env.period, env.plan[env.unit])
        a, before = int(rng.integers(4)), env.precision.criterion
        env.step(a)
        assert before - env.precision.criterion == pytest.approx(g[a])


def test_williams_reaches_the_known_variance():
    """Fixed effects, no dropout: C_direct of a Williams design has a closed form."""
    v, r = 4, 3
    t = G.Trial(units=v * r, dropout=0, prior_sd=100)
    n = v * r
    # information about direct effects, adjusted for units, periods and carry-over
    s = G.williams(v)
    s = np.vstack([s] * r)
    X = np.eye(v)[s.ravel()]
    F = np.vstack(
        [
            np.eye(v)[a] if k else np.zeros(v)
            for a, k in zip(np.roll(s, 1, 1).ravel(), np.tile(np.arange(v), n))
        ]
    )
    H = np.hstack([F, np.eye(n)[np.repeat(np.arange(n), v)], np.eye(v)[np.tile(np.arange(v), n)]])
    C = X.T @ (np.eye(n * v) - H @ np.linalg.pinv(H)) @ X
    exact = 2 * np.trace(np.linalg.pinv(C)) / (v - 1)
    assert G.run(t, G.FixedPlan(G.williams(v)), 0) == pytest.approx(exact, rel=0.01)


def test_nobody_returns_after_dropout(rng):
    env = G.CrossoverEnv(dropout=0.4, periods=6)
    play(env, G.random_policy, rng, 2)
    given = env.plan >= 0
    assert np.all(given[:, 1:] <= given[:, :-1])
    assert given[:, 0].all()


def test_policies_rank_as_expected():
    t = G.Trial(dropout=0.2)
    cost = {n: np.log(G.evaluate(t, p, 40)).mean() for n, p in (
        ("random", G.random_policy), ("williams", G.FixedPlan(G.williams(4))), ("greedy", G.greedy))}  # fmt: skip
    assert cost["greedy"] < cost["williams"] < cost["random"]
    clean = G.Trial(dropout=0)
    assert (
        G.evaluate(clean, G.FixedPlan(G.williams(4)), 5).mean()
        < G.evaluate(clean, G.greedy, 5).mean()
    )


def test_rollout_is_no_worse_than_its_base():
    t = G.Trial(treatments=3, units=6, periods=3, dropout=0.2)
    a, b = G.evaluate(t, G.Rollout(futures=3), 15), G.evaluate(t, G.greedy, 15)
    assert np.log(a).mean() < np.log(b).mean() + 0.02


def test_features_follow_treatment_names(rng):
    env = G.CrossoverEnv()
    env.reset(seed=1)
    for _ in range(20):
        env.step(int(rng.integers(4)))
    f = G.features(env)
    s = np.array([2, 0, 3, 1])  # new name of each treatment
    other = G.CrossoverEnv()
    other.reset(seed=1)
    for u, p in [(u, p) for p in range(4) for u in range(12) if env.plan[u, p] >= 0]:
        other.precision.observe(u, p, s[env.plan[u, p]], other.plan[u])
        other.plan[u, p] = s[env.plan[u, p]]
        if p:
            other.pairs[other.plan[u, p - 1], other.plan[u, p]] += 1
    other.period, other.queue = env.period, env.queue
    assert np.allclose(G.features(other)[s], f)


def test_learning_runs():
    w, h = G.cross_entropy([G.Trial(treatments=3, units=6, periods=3)], 2, 6, 3, 2)
    assert w.shape == (len(G.FEATURES),) and len(h) == 2


def test_bad_settings():
    for kw in (dict(order=3), dict(units=1), dict(dropout=1.0), dict(rho=1.0)):
        with pytest.raises(ValueError):
            G.Trial(**kw)
    env = G.CrossoverEnv()
    env.reset()
    with pytest.raises(ValueError):
        env.step(9)


def test_a_real_trial_can_be_continued():
    """The state built from the record is the state that the environment was in."""
    trial = G.Trial(treatments=3, units=9, periods=5, dropout=0.2, rho=0.3, order=2)
    env = G.CrossoverEnv(trial)
    env.reset(seed=3)
    rng = np.random.default_rng(3)
    while not env.done:
        e = G.resume(trial, env.plan, env.active)
        assert e.period == env.period and set(e.queue) == set(env.queue)
        assert np.allclose(e.precision.S, env.precision.S, atol=1e-8)
        assert np.allclose(e.pairs, env.pairs)
        env.step(G.greedy(env, rng))


def test_suggestions_for_the_next_period():
    trial = G.Trial(treatments=3, units=6, periods=4)
    record = np.full((6, 4), -1)
    record[:, :2] = [[0, 1], [1, 2], [2, 0], [0, -1], [1, 0], [2, 1]]
    s = G.suggest(trial, record)
    assert set(s) == {0, 1, 2, 4, 5}  # unit 3 has left
    assert set(s.values()) <= {0, 1, 2}
    record[0, 2] = 2  # one unit has its third treatment already
    there = [True, True, True, False, True, True]
    assert set(G.suggest(trial, record, there)) == {1, 2, 4, 5}
    assert set(G.suggest(trial, np.full((6, 4), -1))) == set(range(6))


@pytest.mark.parametrize("row", [[0, -1, 1, -1], [3, -1, -1, -1], [0, 1]])
def test_impossible_records(row):
    trial = G.Trial(treatments=3, units=2, periods=4)
    with pytest.raises(ValueError):
        G.suggest(trial, [row, row])
