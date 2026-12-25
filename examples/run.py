"""Worked examples. `python examples/run.py` rewrites results/ and assets/.

--quick runs small versions and does not touch the stored files.
"""

import sys

import figstyle as fs
import numpy as np

import carryovergym as G

QUICK = "--quick" in sys.argv
if QUICK:
    fs.save = lambda fig, name: fs.plt.close(fig)
    fs.table = lambda name, rows, digits=5: print(name, rows[0])
N = 6 if QUICK else 500

TRIALS = {
    "no dropout": G.Trial(dropout=0),
    "5 % leave after each period": G.Trial(dropout=0.05),
    "15 % leave": G.Trial(dropout=0.15),
    "25 % leave": G.Trial(dropout=0.25),
    "15 %, six periods": G.Trial(dropout=0.15, periods=6),
    "15 %, correlated errors (0.6)": G.Trial(dropout=0.15, rho=0.6),
    "15 %, units drift apart": G.Trial(dropout=0.15, drift=0.5),
    "15 %, carry-over lasts two periods": G.Trial(dropout=0.15, order=2, periods=5),
}


def geo(x):
    return float(np.exp(np.log(x).mean()))


def main():
    train = [G.Trial(dropout=0.0), G.Trial(dropout=0.15), G.Trial(dropout=0.25, periods=5)]
    if QUICK:
        w, history = G.cross_entropy(train[:1], 1, 4, 2, 1)
    else:
        w, history = G.cross_entropy(
            train, generations=15, population=40, elite=8, episodes=8, seed=1
        )
    fs.table(
        "learned_weights", [dict(feature=f, weight=float(x)) for f, x in zip(G.FEATURES, w)], 3
    )

    rows, keep = [], {}
    for name, t in TRIALS.items():
        res = {
            "random": G.evaluate(t, G.random_policy, N, 50_000),
            "williams": G.evaluate(t, G.FixedPlan(G.williams(t.treatments)), N, 50_000),
            "greedy": G.evaluate(t, G.greedy, N, 50_000),
            "learned": G.evaluate(t, G.LinearPolicy(w), N, 50_000),
        }
        m = 2 if QUICK else 25
        look = G.evaluate(t, G.Rollout(futures=1 if QUICK else 2), m, 50_000)
        rows.append(
            dict(trial=name, **{k: geo(x) for k, x in res.items()},
                 lookahead=geo(look) * geo(res["greedy"]) / geo(res["greedy"][:m]),
                 worst_tenth_williams=float(np.quantile(res["williams"], 0.9)),
                 worst_tenth_greedy=float(np.quantile(res["greedy"], 0.9)))
        )  # fmt: skip
        keep[name] = res
    fs.table("policies", rows, 3)

    fig, ax = fs.plt.subplots(1, 2, figsize=(10.5, 3.7), width_ratios=[1, 1.1])
    leave = [0, 5, 15, 25]
    first = rows[:4]
    for k, c, label in (("williams", fs.GREY, "Williams plan, fixed"), ("greedy", fs.ORANGE, "greedy, adapts"),
                        ("learned", fs.BLUE, "learned rule, adapts")):  # fmt: skip
        ax[0].plot(leave, [r[k] for r in first], "o-", color=c, ms=5, label=label)
    ax[0].set(
        xlabel="units that leave after each period (%)",
        ylabel="variance of a comparison",
        ylim=(0, None),
    )
    ax[0].legend()
    x = keep["15 % leave"]
    bins = np.geomspace(0.15, 1.6, 34)
    for k, c, label in (
        ("williams", fs.GREY, "Williams plan"),
        ("learned", fs.BLUE, "learned rule"),
    ):
        ax[1].hist(
            np.clip(x[k], None, 1.55), bins, histtype="stepfilled", alpha=0.35, color=c, label=label
        )
        ax[1].hist(np.clip(x[k], None, 1.55), bins, histtype="step", color=c, lw=1.5)
    ax[1].set(
        xscale="log",
        xticks=[0.2, 0.3, 0.5, 1, 1.5],
        xlabel="variance of a comparison (15 % leave)",
        ylabel=f"trials out of {N}",
    )
    ax[1].set_xticklabels(["0.2", "0.3", "0.5", "1", "1.5+"])
    ax[1].minorticks_off()
    ax[1].legend()
    fs.save(fig, "policies")


if __name__ == "__main__":
    main()
