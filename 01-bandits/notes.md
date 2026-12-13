# Notes

## Equation

Pseudo-regret of the arms actually pulled. The agent never sees this. It only sees a Bernoulli reward.

\[
R_T = \sum_{t=1}^{T} \big(p^\* - p_{a_t}\big), \qquad p^\* = \max_a p_a
\]

UCB1 picks the arm with the highest upper confidence bound. Unpulled arms are tried first, because the bonus is undefined at zero counts.

\[
Q_t(a) + \sqrt{\frac{2 \ln t}{N_t(a)}}
\]

Thompson sampling draws one sample from each arm's posterior and pulls the largest. The prior is Beta(1, 1), so after \(s\) successes and \(f\) failures the posterior is Beta(1+s, 1+f).

ε-greedy pulls a uniform arm with probability ε and otherwise pulls the empirical best.

## Runs

200 runs. 10 arms. Each run draws the true means from Uniform(0, 1). 8,000 pulls. Seed 0. The band in the plot is ±1 standard error. Slope is the increase in cumulative regret over the last 1,000 pulls.

| Policy | Regret at 2,000 | Regret at 8,000 | Slope, last 1,000 |
| --- | ---: | ---: | ---: |
| random | 828.3 | 3315.4 ± 49.7 | 0.414 |
| ε-greedy, ε = 0.1 | 115.2 | 373.0 ± 5.9 | 0.042 |
| ε-greedy, ε = 0 | 518.6 | 2073.6 ± 133.9 | 0.259 |
| UCB | 183.6 | 321.4 ± 3.8 | 0.014 |
| Thompson sampling | 33.1 | 44.9 ± 2.2 | 0.0015 |

Figure: `plots/regret.png`.

## Failure I caused

ε = 0. The first arm that pays out becomes the empirical best, ties break at random only while the values are equal, and after that the policy never looks again. Regret stays linear, slope about 0.26, and the standard error at 8,000 pulls is ±134 because some seeds luck into a good arm and some do not.

The other miss was treating a 2,000-pull plot as the result. At that horizon textbook UCB is still behind ε = 0.1 (183 versus 115). The bonus \(\sqrt{2 \ln t / N}\) keeps spending pulls on close arms. That is the constant from the proof, and it is loose for these gaps. The slope then falls. Between 6,000 and 7,000 pulls UCB crosses below ε = 0.1 and stays there.

## Result

A constant ε never stops exploring. Once the best arm is obvious, one pull in ten is still uniform, so regret keeps growing by about 0.042 per pull no matter how long you run. UCB's bonus shrinks as an arm is observed, so its per-step regret goes to zero. Thompson sampling does the same comparison with a posterior instead of a fixed bonus. On these Bernoulli arms that posterior is the right shape, and it finishes at 45 regret against UCB's 321.
