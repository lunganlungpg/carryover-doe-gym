# Methods

## Model

Unit $u$ receives treatment $d(u,p)$ in period $p$:

$$y_{up} = \alpha_u + \pi_p + \tau_{d(u,p)} + \sum_{k=1}^{K}\delta^{(k)}_{d(u,p-k)} + \beta_u\thinspace (p - \bar p) + e_{up}, \qquad K \in \lbrace 1, 2\rbrace .$$

| Term | Meaning | Prior |
| --- | --- | --- |
| $\tau$ | direct effects | $N(0, s^2)$, $s = 3$ by default |
| $\delta^{(k)}$ | carry-over after $k$ periods | $N(0, s^2)$ |
| $\alpha_u, \pi_p$ | units and periods | variance 1000, in effect fixed |
| $\beta_u$ | drift of a unit, only if `drift` > 0 | $N(0, \text{drift}^2)$ |
| $e$ | errors with variance 1, AR(1) with $\rho$ within a unit | |

The wide priors keep every quantity finite before enough data are there. With $s = 3$ error standard deviations their influence at the end of a trial is small.

**Dropout.** After each period every unit that is still in the trial leaves with probability $q$ and does not return. Its earlier observations are kept.

## Precision, one observation at a time

Let $\Sigma$ be the posterior covariance of all effects. For correlated errors the row of an observation is differenced, $\tilde z_{up} = (z_{up} - \rho z_{u,p-1})/\sqrt{1-\rho^2}$, which makes the errors independent. An observation with row $z$ changes

$$\Sigma' = \Sigma - \frac{\Sigma z z^\top \Sigma}{1 + z^\top\Sigma z} .$$

The criterion is the average variance of a pairwise difference,

$$f = \operatorname{tr}(K\Sigma), \qquad K = \frac{2}{v-1}\left(I - \tfrac1v \mathbf 1\mathbf 1^\top\right) \text{ on the direct effects},$$

with an optional weight for the carry-over effects. The gain of giving treatment $a$ next is known before it is given:

$$f - f' = \frac{z_a^\top \Sigma K \Sigma z_a}{1 + z_a^\top\Sigma z_a} .$$

## Environment

The reward is $\log f - \log f'$. The rewards of an episode add up to $\log f_{\text{start}} - \log f_{\text{end}}$, so maximising the return means minimising the final variance on the log scale. Because the reward is a difference of a potential, it gives early feedback without changing which policies are optimal.

The yields are not part of the state. For a linear model with known error structure, $\Sigma$ does not depend on them.

## Policies

- **Random:** any treatment with equal probability.
- **Williams plan:** a Williams square for even $v$, a pair of squares for odd $v$, with treatments and sequences assigned at random. Each treatment follows each other one equally often. Dropped units leave holes.
- **Greedy:** the treatment with the largest gain, ties at random.
- **Look-ahead (rollout):** try each treatment, finish the trial greedily in 2 random futures, choose the best average. The futures are the same for all treatments. Because this is slow, 25 trials were played, and the entry in the table is the greedy value times the ratio of look-ahead to greedy in these 25 trials.
- **Learned rule:** the treatment with the largest $\sum_j w_j x_{aj}$ for the six features below.

| Feature of treatment $a$ (centred over the treatments) | Learned weight |
| --- | ---: |
| copies in this period, relative to equal shares | −1.19 |
| copies in the whole trial, per period | 0.01 |
| copies in this unit | −2.15 |
| how often it already followed the unit's last treatment | −0.67 |
| it is the unit's last treatment | 0.24 |
| gain right now, standardised | 0.55 |

The features do not mention the name of a treatment, so renaming the treatments renames the plan.

**Training.** Cross-entropy method: 15 generations of 40 weight vectors. Each vector plays the same 24 trials (no dropout; 15 %; 25 % with five periods). The normal distribution of the weights is refitted to the best 8. Evaluation uses other seeds.

## Comparison

All policies see the same random numbers for dropout and order of units. Table entries are geometric means of 500 trials, because single trials can be nearly singular and an arithmetic mean would be ruled by them.

## Checks

- The running covariance agrees with inverting the full precision matrix at the end, also with second-order carry-over, correlated errors and drift.
- The Williams plan without dropout has the variance that follows from its fixed-effects information matrix.
- Rewards add up to the total improvement.
- The environment passes Gymnasium's `check_env`.
