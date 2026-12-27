# UniversalNet research notes

I want to know how far one network can generalize across poker games. Two tables can have identical cards and very different decisions because the number of players, stack sizes or payout rules changed. The experiment is to give one model that context and measure each slice separately.

## What “one network” means here

```mermaid
flowchart LR
  A[Visible cards and public history] --> C[Shared network]
  B[Table context and objective] --> C
  C --> D[Legal action distribution]
  D --> E[Offline simulator]
  E --> A
  E --> F[Training signal]
  F --> C
  C --> G[Frozen checkpoint]
  G --> H[Matched opponent panel]
  G --> I[Best response probes]
```

This diagram shows the research design. The published Gymnasium example fixes two players and 200 BB. Our research covers tables with two to six seats. A single heads-up network has been evaluated across five stack sizes. Extending that result to different seat counts and tournament payouts is ongoing. Chip returns and prize equity require separate evaluation.

We have tested two training approaches. One uses self-play and compares successive policies. Another trains against estimates of what a best response could earn. On small games we can enumerate responses and measure the error of an approximation. On full Hold’em the critic and the opponent can both miss weaknesses. We keep the match score and the response probe separate.

## Where the average misled us

![Change against four opponents at two training intervals, split by stack size](universal.svg)

These are two paired checkpoint comparisons from one heads-up training run. Each column has its own reference checkpoint. We froze the networks, disabled search and measured changes in big blinds per 100 hands against four internal opponents using AIVAT variance reduction. Whiskers show one standard error from evaluation deals. They do not include training-seed variability.

| Stack | 60k minus 42.5k | 80k minus 60k |
| --- | ---: | ---: |
| 10 BB | +10.50 ± 0.14 | −1.50 ± 0.11 |
| 30 BB | −0.63 ± 0.52 | +3.64 ± 0.46 |
| 100 BB | +2.06 ± 0.59 | −0.27 ± 0.60 |
| 200 BB | +2.15 ± 0.93 | +1.16 ± 0.88 |
| 300 BB | −0.16 ± 1.05 | +0.42 ± 1.12 |
| Mean | +2.78 ± 0.32 | +0.69 ± 0.32 |

For the second comparison the planned interval for the mean was [−0.35, +1.73] using a critical value of 3.20. We kept the 60k checkpoint for this comparison. A later study used a different training start. This result alone cannot separate interference between stacks from drift in one run.

## Two more checks

**Three players.** At 40k iterations, one network trained from scratch scored −6.23 ± 0.94 bb/100 against one reference and +14.65 ± 0.93 against another. Each reference had 132,000 evaluation deals. We stopped extending this run. The comparison made the choice of opponent an explicit part of the result.

**Regularization.** In a separate heads-up ablation at 40k iterations a change to entropy regularization improved mean panel return by +2.28 ± 0.31 bb/100. The same comparison lost 5.1 and 5.8 bb/100 at 10 and 30 BB. The local best response also earned less against the candidate. That probe gives a lower bound on what an optimal adversary can earn. One training start and two related probes leave uncertainty about generalization.

## How I decide what to run

I introduced cheap checks before committing to a long match. For example, if the policy folds the unique best hand on the river facing an ordinary bet in a heads-up chip game, I inspect the mask, feature encoding and action mapping. A suspicious preflop fold with pocket aces is another diagnostic. These are checks of policy behavior. The rules engine must still allow a legal fold.

I also pushed for testing the full intended bet menu from the start. Adding actions later changes the learning problem. To isolate the effect, I would compare both curricula under the same compute budget, across independent starts and a frozen evaluation panel.

For small apparent gains, I first estimate whether a match can distinguish an improvement that matters within the budget. When validation would cost more than training, a fast regression panel can rule out broken candidates before the full match.

All numbers here summarize offline research. Private checkpoints and match logs stay outside this repository. For a fully reproducible training example see [Kuhn poker](../examples/learning.py).

[Back to the lab](../README.md)
