# Poker AI Lab · RL environments and agent evaluation

[![Validate and replay](https://github.com/Xaik89/poker-ai-showcase/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/poker-ai-showcase/actions/workflows/validate.yml)

I used to play poker professionally. Today I lead a research project on **UniversalNet**, a single network we’re testing across different poker tables. We’re writing a paper about this work. Our long-term goal is to cover heads-up, six-max cash games and tournaments with one policy.

I extracted the game engines and evaluation tools here from my research code. The public lab runs offline on synthetic deals. It includes a Gymnasium environment, a batched PyTorch simulator and a multi-seat chip engine. The trained Hold’em policies, search system and datasets stay private.

[Step through a hand](#inside-the-rl-environment) · [Train a policy](#a-reproducible-learning-curve) · [Compare agents](#compare-agents) · [CPU and GPU measurements](docs/performance.md)

## UniversalNet in one experiment

We trained one heads-up network across five stack depths. After another 20,000 steps the average change was **+0.69 bb/100**, with an interval that included zero. The 30 BB game improved while the 10 BB game got worse. We kept the earlier checkpoint in that experiment.

![UniversalNet checkpoint comparisons at five stack depths](docs/universal.svg)

[Research notes](docs/universal.md) cover the shared network, self-play, best-response probes, the three-player experiment and the checks I introduced before running expensive matches. These results come from private experiments. The examples below run locally.

## Inside the RL environment

[Download the interactive replay](https://github.com/Xaik89/poker-ai-showcase/raw/refs/heads/main/docs/episode.html) and open it locally. Use the arrow keys to follow a single episode. The viewer shows the acting player's observations and reveals the opponent’s cards at showdown. [CI checks the replay against Gymnasium](tests/test_episode.py).

```mermaid
flowchart LR
  R["reset(seed)"] --> O["Observation + legal action mask"]
  O --> P["Policy"]
  P --> A["Action ID"]
  A --> S["step(action) · advance opponent"]
  S --> D{"Hand over?"}
  D -- No --> O
  D -- Yes --> T["Terminal reward · reset"]
```

Each row is one decision for seat zero. The mask is ordered by action ID. A zero disables that action. The first step includes an opponent call and a check on the next street.

| Decision | Pot before | Mask | Recorded action | Reward returned |
| --- | ---: | --- | --- | ---: |
| Preflop | 1.5 BB | `111111` | Raise half pot | 0 |
| Flop | 4 BB | `011111` | Check | 0 |
| Turn | 6 BB | `111111` | Raise pot | 0 |
| River | 24 BB | `011111` | Check | +12 BB |

Each player put in 12 BB. Seat zero won the 24 BB pot, so its net reward was +12 BB. A natural end returns `terminated=True` and `truncated=False`. A broken opponent invalidates the episode and requires a reset.

## A reproducible learning curve

```sh
python examples/learning.py > learning.svg
```

[This small training experiment](examples/learning.py) uses three-card Kuhn poker. Seat zero learns with REINFORCE against a fixed uniform opponent. Every checkpoint is evaluated on all six deals against both the training opponent and an exact best response. The latter enumerates 64 pure responses for seat one.

![Training return rises against the uniform opponent while the worst-case return plateaus](docs/learning.svg)

Between 1,000 and 16,000 episodes the mean return against the training opponent rose from +0.415 to +0.496 chips per hand. Against the exact best response it slipped from −0.320 to −0.339. Shading spans five training seeds. CI retrains the policy and compares the chart byte for byte.

## One hand, two pots

The button moves all-in for 1,000 chips. The small blind raises to 3,000 and the big blind calls. Both remaining players check all three streets. The aces win the main pot. The kings win the side pot because the short stack never contributed to it.

![Three-seat terminal replay. The button gains 2,000 chips, the small blind gains 1,000 and the big blind loses 3,000.](docs/showdown.svg)

The illustration comes from [an executable episode](pokerlab/trace.py). CI replays it and compares the SVG byte for byte. Hole cards appear together only in the post-hand illustration.

## Run an episode

Use Python 3.11–3.13 on macOS or Linux.

```sh
git clone https://github.com/Xaik89/poker-ai-showcase.git
cd poker-ai-showcase
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests --ignore=tests/test_batch.py
```

The [Gymnasium adapter](pokerlab/gym_env.py) exposes seat zero in a heads-up game. The following loop samples legal actions. No model, account or external service is required.

```python
import numpy as np
from pokerlab.gym_env import HeadsUpEnv

env = HeadsUpEnv()
rng = np.random.default_rng(7)
obs, _ = env.reset(seed=17)
while True:
    action = rng.choice(np.flatnonzero(obs["action_mask"]))
    obs, reward, terminated, truncated, _ = env.step(action)
    if terminated or truncated:
        print(f"Seat 0 reward: {reward:+.2f} big blinds")
        break
```

| Interface | Decision model | Reward |
| --- | --- | --- |
| [HeadsUpEnv](pokerlab/gym_env.py) | Six masked actions at 200 BB. An optional callback handles seat one. | Seat zero, in big blinds |
| [Batched simulator](pokerlab/batch.py) | Each active row advances one decision per step. Action 1 pads completed rows. | Vector of seat-zero payoffs in big blinds |
| [TableEnv](pokerlab/env.py) | 2–6 seats, variable stacks, antes, side pots and explicit raise-to amounts. One acting seat per step. | One integer chip delta per seat |

The heads-up feature vector contains 690 values. It encodes the acting player's two cards, the revealed board, street, public action history, seat, pot and stacks. The simulator holds the full deal internally. Pass only the observation and action mask to an agent. The engine checks each action before applying it.

For the optional tensor backend, install PyTorch for your device and run `python -m pytest -q tests/test_batch.py`. CI compares 128 games against the scalar engine on CPU. The parity test also runs on CUDA when available. In [one CPU run](docs/performance.md), the scalar engine led at batch size 1 and the tensor backend led at 1,024. The same timing script supports CUDA.

## Compare agents

```sh
python -m pokerlab.report --seats 6 --deals 256 --seed 17 --out dist/six
python -m pokerlab.report --verify dist/six/bundle.json
```

This runs two arms on every seat of each deal. The shipped controls sample legal actions from separate random streams. **3,072 episodes yield 256 independent deal clusters.** The report averages seat rotations within each deal before calculating the paired difference, standard error and approximate 95% interval. The sample measures the evaluation pipeline, with no trained policy involved.

- [Protocol and receipts](pokerlab/benchmark.py) freeze the deal schedule, record actions and verify payouts by replay.
- [Scorecards](pokerlab/score.py) support paired estimates, trigger subsampling, chance corrections, clustered decision errors and minimum detectable effects.
- [Control variates](pokerlab/variance.py) fit coefficients on disjoint groups of deals. All rotations of a given deal stay together.
- [Regression tests](tests/) cover duplicated or missing episodes, invalid actions, observation isolation, returned bets, split pots, hand rankings and parity between backends.

The [full protocol](docs/protocol.md) includes a callback example, conventions and statistical limitations. The [CFR example](examples/README.md) measures convergence using exact best responses.

## Reproducibility

[GitHub Actions](.github/workflows/validate.yml) tests three Python versions, compares the PyTorch and NumPy paths, and reproduces the two-seat and six-seat panels. After a successful push to main, the `offline-lab` artifact contains a source archive, both replay bundles, summaries, the showdown and learning graphics, commit ID and checksums. Artifacts are retained for 14 days.

## Selected results

These earlier experiments used several different agents. They are separate from the UniversalNet checkpoint study above. The unit is big blinds per 100 hands (bb/100), and ± is one standard error.

| Question | Result | How to read it |
|---|---|---|
| Six-max internal match against five copies of an earlier checkpoint | +35.9 ± 3.2 over 600,000 hands | One deal seed. Both policies come from the same Pluribus-style implementation. The original Pluribus system did not participate. |
| Heads-up agent with river search against Slumbot, a public benchmark bot | +0.49 ± 5.09 over 64,000 hands | Statistically indistinguishable from break-even |
| Six-max policy with search, against five copies of an external bot that also searches | +5.61 ± 0.49 on average over six stack depths, 116,000 deals | A win against this opponent; the search used the external bot's engine and a model of its play |
| Does the same search still help against a player who calls too much? | −6.92 ± 1.93 compared with playing without search | No. The gain did not carry over to this opponent |
| Does 11 times more self-play make an agent harder to exploit? | A trained exploiter won 402.0 ± 3.4 instead of 176.0 ± 2.7 | The trained opponent won about 2.3× as much on one training seed. True exploitability remains unknown. |

The negative results are here on purpose: they changed what I trained next.

## How experiments are run

- For the main comparisons, the aim is to write the decision rule down before opening the results.
- Candidates and baselines play the same deals, so luck largely cancels out.
- Key results get a separate review pass, usually by another AI agent.
- Ideas that miss their threshold are closed and logged, with the reason.
- AI coding agents do much of the implementation and review, under a fixed set of rules and a shared experiment log.

## Stack

Python · NumPy · Gymnasium · PyTorch · self-play · counterfactual regret minimization · GitHub Actions

## Use

This is a research project. No bot is offered for download or for play on poker sites. No license is granted for reuse of this text.
