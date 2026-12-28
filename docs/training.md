# Training UniversalNet

## From one hand to a tree

A simulator episode follows one path through a hand. A **training iteration** can examine several tables, alternative actions and many private hands before one optimizer step. A count of training steps cannot be converted directly into hands played.

![Terminal branches use game payoffs. Continuing branches use critics. The backward pass updates policy and critic parameters.](training.svg)

### What changes the policy?

In self-play the same policy can occupy every seat. To find weaknesses, the trainer lets one seat at a time consider alternative play while the others follow the current policy. A **best response** is the most profitable strategy available to that seat against the others.

For example, consider a river decision with a 100 BB pot. A player with no showdown value can check for zero or bluff 50 BB. If the defender folds 60% of the time, the bluff earns 0.6 × 100 − 0.4 × 50 = **40 BB** on average. Here the payoffs are available directly from the game rules.

Earlier decisions can change which hands reach that river. Expanding every possible continuation is expensive. At street boundaries the trainer uses the [V and D critics](architecture.md#why-two-critics) to estimate the consequences of continuing. It uses a smoothed response when computing the policy update. The aim is to reduce the estimated gains available to a player who changes strategy unilaterally.

### How the critics learn

The next street provides separate targets for the two regressors. V learns the responder’s estimated payoff by hand. D learns contributions to other seats’ response values. We detach these targets, scale the errors by pot size and fit them with weighted squared loss. A moving average of the networks provides more stable continuation estimates. We clip accumulated gradients before stepping the optimizers.

An approximate response can miss a weakness. Even a steady reduction in prediction error cannot establish convergence to a Nash equilibrium.

## Measured critic error

![V error fell across three checkpoints. Before the flop it went from 8.53 to 7.25 percent of the pot.](critic-error.svg)

We evaluated three checkpoints from one research run on the same 249 starting states drawn using the final policy. The target averages next-street training estimates. Each entry gives root mean squared prediction error as a percentage of the pot, with one standard error from a jackknife over tables.

| Before dealing | States / tables | Step 780 | Step 1,560 | Step 2,340 |
| --- | ---: | ---: | ---: | ---: |
| Flop | 84 / 16 | 8.53 ± 0.39 | 7.53 ± 0.30 | 7.25 ± 0.28 |
| Turn | 82 / 14 | 3.58 ± 0.19 | 2.49 ± 0.15 | 2.31 ± 0.16 |
| River | 83 / 13 | 4.93 ± 0.39 | 3.28 ± 0.26 | 2.95 ± 0.20 |

V tracked the targets more closely at the last checkpoint on all three streets. This preliminary measurement uses a single training seed and a panel selected from the final policy. It says little about performance against new opponents. The [paired match results](universal.md) come from a separate study. The Hold’em checkpoints and raw logs remain private.

## A reproducible learning curve

```sh
python examples/learning.py > learning.svg
```

[This small training experiment](../examples/learning.py) uses three-card Kuhn poker. Seat zero learns with REINFORCE against a fixed uniform opponent. Every checkpoint is evaluated on all six deals against both the training opponent and an exact best response. The latter enumerates 64 pure responses for seat one.

![Training return rises against the uniform opponent while the worst-case return plateaus](learning.svg)

Between 1,000 and 16,000 episodes the mean return against the training opponent rose from +0.415 to +0.496 chips per hand. Against the exact best response it slipped from −0.320 to −0.339. Shading spans five training seeds. CI retrains the policy and compares the chart byte for byte.

This public experiment isolates the difference between beating a familiar opponent and resisting a best response. It uses a separate training algorithm and game.

[Back to Poker AI Lab](../README.md)
