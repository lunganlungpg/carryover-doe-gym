![carryover-doe-gym](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/carryover-doe-gym/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/carryover-doe-gym/actions/workflows/tests.yml)

In a crossover trial every unit (cow, patient, plot) gets several treatments in turn. The previous treatment carries over, units drop out, and the plan has to be saved on the way. This package turns the problem into a [Gymnasium](https://gymnasium.farama.org/) environment, so that people who build learning algorithms and people who design trials can work on the same task. Reference policies are included.

**[Play one trial in the browser](https://lunganlungpg.github.io/carryover-doe-gym/)** · [Maths](docs/methods.md)

![Fixed plan and adaptive rules](assets/policies.svg)

## What came out

Four treatments, twelve units, four periods. Typical variance of a treatment comparison (geometric mean of 500 trials, lower is better):

| Trial | Random | Williams plan | Greedy | Learned rule | Look-ahead |
| --- | ---: | ---: | ---: | ---: | ---: |
| nobody leaves | 0.315 | **0.181** | 0.202 | 0.189 | 0.200 |
| 5 % leave after each period | 0.363 | **0.210** | 0.230 | 0.214 | 0.228 |
| 15 % leave | 0.523 | 0.316 | 0.308 | **0.287** | 0.302 |
| 25 % leave | 0.798 | 0.581 | 0.435 | **0.418** | 0.438 |
| 15 % leave, six periods | 0.328 | 0.261 | 0.207 | **0.199** | 0.215 |
| 15 % leave, correlated errors | 0.277 | 0.180 | 0.165 | **0.155** | 0.165 |
| 15 % leave, units drift apart | 0.685 | 0.450 | 0.402 | **0.389** | 0.396 |
| 15 % leave, carry-over for two periods | 0.495 | 0.484 | 0.298 | **0.274** | 0.294 |

- **With little dropout, use the textbook plan.** A Williams design is the best of these policies up to about 5 % dropout.
- **With more dropout, adapting pays**, above all against bad luck. At 25 % the worst tenth of the trials has a variance above 2.45 with the fixed plan and above 0.65 with the greedy rule.
- **A rule with six weights is enough.** It was learned by the cross-entropy method on one CPU core and beats greedy choice in every setting. In words: balance the period, do not repeat a treatment within a unit, avoid pairs that were already used, and then take the largest gain.
- Looking ahead costs a hundred times more computing and brings almost nothing over greedy.

## Quick start

```bash
git clone https://github.com/lunganlungpg/carryover-doe-gym
cd carryover-doe-gym
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/ (several minutes)
```

```python
import gymnasium as gym
import carryovergym as G

env = gym.make("carryovergym/Crossover-v0", treatments=4, units=12, periods=4, dropout=0.15)
obs, info = env.reset(seed=1)
over = False
while not over:
    obs, reward, over, _, info = env.step(env.action_space.sample())  # your agent here
print(info["pair_variance"])

trial = G.Trial(dropout=0.15)  # reference policies
print(G.evaluate(trial, G.greedy, episodes=100).mean())

# a real trial after two periods: unit 3 has left, what do the others get next?
trial = G.Trial(treatments=3, units=6, periods=4)
record = [[0, 1, -1, -1], [1, 2, -1, -1], [2, 0, -1, -1], [0, -1, -1, -1], [1, 0, -1, -1], [2, 1, -1, -1]]
print(G.suggest(trial, record))  # {unit: treatment}
```

| Part | Content |
| --- | --- |
| Action | treatment for the next unit |
| Reward | decrease of the log variance of a treatment comparison; the sum depends only on the final plan |
| Observation | period, share of active units, last treatments of the unit, counts, table of which treatment followed which |
| Options | `order` (carry-over for one or two periods), `dropout`, `rho` (correlated errors), `drift` (units change over time), `weight_carry` (also measure carry-over) |

```mermaid
flowchart LR
  S[State: plan so far, who is left] --> P[Policy]
  P -->|treatment| E[Environment]
  E -->|update precision| S
  E -->|between periods| D[Dropout]
  D --> S
```

## Why is this a sequential problem?

In a linear model the precision depends on the layout and not on the yields. Without dropout there is nothing to learn during the trial, and the best plan can be written down in advance. Dropout changes this: only during the trial is it known which pairs of treatments are still missing. An agent that does not beat the Williams plan without dropout is therefore no failure. It should win where units leave.

## Limits

- Dropout is random and does not depend on the treatment or the response. If units leave *because of* a treatment, the estimates are biased and no allocation rule repairs that.
- Units are treated one after another within a period, with no time pressure.
- The learned rule was trained on three settings with four treatments. For very different trials, train again with `cross_entropy`.
- Adaptive allocation needs a documented randomisation in real trials. Ties in the greedy rule are broken at random, but this is not a full randomisation.

## References

- Jones, B. and Kenward, M. G. (2014). *Design and Analysis of Cross-Over Trials*, 3rd ed. Chapman and Hall/CRC.
- Low, J. L., Lewis, S. M. and Prescott, P. (1999). Assessing robustness of crossover designs to subjects dropping out. *Statistics and Computing* 9, 219–227. [doi:10.1023/A:1008974031782](https://doi.org/10.1023/A:1008974031782)
- Majumdar, D., Dean, A. M. and Lewis, S. M. (2008). Uniformly balanced repeated measurements designs in the presence of subject dropout. *Statistica Sinica* 18, 235–253. [arXiv:0710.0685](https://arxiv.org/abs/0710.0685)
- Rubinstein, R. Y. and Kroese, D. P. (2004). *The Cross-Entropy Method*. Springer.
- Williams, E. J. (1949). Experimental designs balanced for the estimation of residual effects of treatments. *Australian Journal of Scientific Research A* 2, 149–168.
- Zheng, W. (2013). Universally optimal crossover designs under subject dropout. *Annals of Statistics* 41, 63–90. [doi:10.1214/12-AOS1074](https://doi.org/10.1214/12-AOS1074)

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
