# Evaluation protocol

## 1. Separate the information sets

The heads-up and multi-seat environments have different action spaces. They test different properties. A Gymnasium action ID is never interpreted as a multi-seat raise size.

| Heads-up action | Meaning |
| ---: | --- |
| 0 | Fold when facing a bet |
| 1 | Check or call |
| 2, 3, 4 | Raise by half, one or two pots after calling |
| 5 | All-in |

A size that reaches the remaining stack is masked out in favor of the all-in action. A Gymnasium step advances through any intervening decisions by seat one. The default sampler is a reproducibility fixture. An optional opponent callback takes `features, mask, rng` and returns a legal integer action ID.

The [scalar simulator](../pokerlab/heads_up.py) and [tensor simulator](../pokerlab/batch.py) use the same layout. Feature slices are half-open.

| Slice | Meaning |
| --- | --- |
| 0–52 | Acting seat's hole cards, one bit per card |
| 52–104 | Revealed community cards |
| 104–108 | Current street |
| 108–684 | 4 streets × 16 slots × 9 values. Each slot contains relative actor, six action flags and chips committed relative to the pot before acting. |
| 684–690 | Seat index, pot relative to starting stack, call relative to pot, both remaining stack fractions and actions this street |

The [multi-seat engine](../pokerlab/multiway.py) works in integer chips. Each seat sees its own cards and the public history. In `TableEnv`, the mask order is fold, check, call, raise. An enabled raise takes a total commitment for the current street in the inclusive range `min_raise_to..max_raise_to`. Terminal turns have no acting seat and expose final net payouts. A hand can terminate during reset if forced bets put all players all-in.

```python
from random import Random
from pokerlab.env import TableEnv, sample_action

env = TableEnv(stacks=(1200, 1800, 2000), button=1, bb=20, ante=2)
turn = env.reset(seed=8)
rng = Random(91)
while not turn.terminated:
    assert not any(turn.rewards)
    turn = env.step(*sample_action(turn, rng))
assert sum(turn.rewards) == 0
```

A simulation process holds hidden cards so it can settle the hand. Treat callbacks as trusted code. Observation isolation is tested at the API boundary and does not sandbox arbitrary Python.

## 2. Freeze the comparison

[The benchmark](../pokerlab/benchmark.py) uses 100 BB stacks, a 20-chip big blind, no ante and no rake. For each base deal the button is fixed and the focal participant rotates across all seats. Both arms see the same deck and initial conditions. Opponent random streams are keyed by experiment seed, deal ID, rotation and seat. They can consume different numbers of draws when decisions diverge.

```python
from pokerlab.benchmark import Protocol, collect, summarize
from pokerlab.env import sample_action

spec = Protocol(deals=32, seats=6, seed=17, same_stream=True)
rows = collect(spec, a=sample_action, b=sample_action)
delta = summarize(spec, rows)["paired"]["b_minus_a"]
assert delta["mean"] == delta["se"] == 0
```

For a local comparison, declare versioned IDs such as `Protocol(deals=32, seats=6, policy_a="left-v1", policy_b="right-v1")` and pass your own two stateless callbacks to `collect`. Each receives the current turn and a local random generator and returns `(move, raise_to)`. Use zero for the second argument unless raising. Keep weights and training artifacts outside this repository. The exact-zero check above is a wiring test. Independent action streams are the CLI default.

## 3. Score at the deal level

For deal *d*, take the mean focal-seat payout in big blinds across all rotations for each arm. Subtract A from B on that same deal. Report 100 times the mean of those differences and 100 times their sample standard deviation divided by the square root of the number of independent deals. Positive values favor B. The displayed interval is a normal approximation. With small samples or rare large pots its coverage may be poor.

- The [scorecard](../pokerlab/score.py) also accepts raw and raked payouts from an external evaluation. They coincide in this demo. Local decision rollouts use a separate, caller-supplied contrast clustered by source hand.
- Trigger subsampling assumes the replay IDs were uniformly sampled from a prespecified trigger set and the delta outside that set is zero. `fixed_tape_se_bb100` measures uncertainty from subsampling this fixed panel. It reaches zero at full replay. Uncertainty over fresh deals remains a separate question.
- A chance correction uses the mean of all supplied equally likely outcomes minus the realized outcome. Its validity depends on how the values were constructed. This is a chance-only component, with no full AIVAT claim.
- [Cross-fitting](../pokerlab/variance.py) requires controls with known zero mean. Fit the coefficient on even deal IDs and apply it to odd deals, then reverse the split. IDs must be assigned independently of outcomes. Neither this step nor the chance correction runs implicitly in the raw CLI comparison.
- The MDE calculation uses a two-sided normal approximation, 5% significance and 80% power by default. Specify the comparison family before inspecting outcomes. Reserve fresh deals for confirmation after model selection.

## 4. Audit a bundle

Regenerate older bundles for receipt schema 2. Each row binds the arm to its declared policy ID. Replay checks the field sampler and legal actions but cannot authenticate the implementation of a custom policy. Store a model or code digest with the run when that provenance matters.

The [CLI](../pokerlab/report.py) saves a compact summary and a full bundle. Every episode contains a deal/seat/arm key, a digest of the initial conditions, an action log and the payout vector. Verification checks the manifest, exact roster, acting seat, legality, termination, conservation of chips and score. It regenerates the actions for the included sampler. Custom callbacks can use `validate` to replay recorded actions without rerunning inference.

Checksums catch accidental edits. A replay through the same engine cannot prove the game rules correct. Independent checks compare the integer evaluator against exhaustive five-card subsets and the NumPy evaluator against an external reference over 18,000 synthetic hands.

[Back to the lab](../README.md)
