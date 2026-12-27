# Two ways to check an agent

These independent, offline examples illustrate two different questions. The first asks if a candidate improved on matched cases. The second asks how much an opponent could gain by adapting to a policy. Both run locally with Python 3.9+ and the standard library. PyTorch is optional.

## 1 · Paired agent evaluation

Run these commands from the repository root.

```sh
cd examples
python3 report.py synthetic.csv --margin 0.05
python3 report.py synthetic.csv --margin 0.05 --html > report.html
```

Open `report.html` locally. The [synthetic fixture](synthetic.csv) has 30 wins, 5 losses and 65 ties for the candidate. On these 100 cases, the change is **+25 percentage points**. The 95% paired bootstrap interval is **+15 to +35 points** with seed 0. Its lower end clears the prespecified 5-point margin.

- [report.py](report.py) handles CSV, JSON and HTML. Supply one row per independent case with a unique `case_id`, a `baseline` score and a `candidate` score. Scores lie in [0, 1] and higher is better. The reader rejects duplicate IDs before building mappings.
- [paired.py](paired.py) matches keys, subtracts scores within each pair and resamples the differences with replacement 5,000 times. The interval uses inclusive 2.5th and 97.5th percentiles. The same draw always includes both outcomes, preserving the effect of shared case difficulty.
- An interval wholly above the positive margin gives `improved`. An interval wholly below the negative margin gives `regressed`. All other cases are `inconclusive`, including equality at either boundary.

Aggregate repeated trials of the same case before running this analysis. Small samples and constant differences can give misleadingly narrow intervals. The synthetic example illustrates the mechanics. A release decision also needs checks on absolute quality, critical failures, cost and latency.

## 2 · Can a policy be exploited?

From `examples/`, run `python3 kuhn.py`. [kuhn.py](kuhn.py) implements full-tree counterfactual regret minimization (CFR) in three-card Kuhn poker. Both players ante one chip. Each sees their own card and the public action history. A bet costs one chip. There is at most one bet per deal.

![Exact best-response gap by training round, falling from 0.9167 to 0.00464 chips](gap.svg)

All six deals use the same frozen strategy in each round. Regrets use the opponent's reach probability. Strategy averaging uses the acting player's own reach probability.

After 10,000 rounds the average profile returns **−0.05554640 chips** for the first player, near the game value of −1/18. A matching mean can hide two weak policies. To check each one, enumerate the 64 pure responses available to the other seat across its six information sets.

| CFR rounds | Lower bound | Upper bound | Gap |
| ---: | ---: | ---: | ---: |
| 1 | −0.416667 | 0.500000 | 0.916667 |
| 100 | −0.079970 | −0.028620 | 0.051349 |
| 1,000 | −0.062219 | −0.047681 | 0.014538 |
| 10,000 | −0.058981 | −0.054345 | 0.004636 |

The lower bound holds seat zero fixed against a best response. The upper bound holds seat one fixed. The gap is their full difference, computed before rounding. These are game-theoretic bounds in chips. No statistical sampling is involved.

### Optional batched evaluation

[batch.py](batch.py) evaluates a batch of profiles with an independent closed-form payoff calculation. PyTorch broadcasts across profiles, pure responses and deals. Training stays on CPU. With PyTorch installed, run `python3 batch.py --device cpu`. Choose `cuda` or `mps` on a compatible machine. The table above was checked on CPU. No GPU speedup is assumed for this small game.

## Verification

From `examples/`, run `python3 -m unittest -v test_lab`. [Tests](test_lab.py) cover the matched inputs, bootstrap reproducibility, decision boundaries, all 30 terminal outcomes, a known equilibrium and the trained average policy. With PyTorch installed they also compare the batched results against recursive enumeration on CPU and any available CUDA or MPS device.

The examples contain only synthetic scores and a three-card teaching game. They do not reproduce the [private Hold'em experiments](../README.md#selected-results).
