# Poker AI Lab · RL environments and agent evaluation

[![Validate and replay](https://github.com/Xaik89/poker-ai-showcase/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/poker-ai-showcase/actions/workflows/validate.yml)

I used to play poker professionally. I started this project as a hobby and now lead the research behind a paper we’re writing on no-limit Texas Hold’em. Our goal is a single agent that can play heads-up, six-max cash games and tournaments. We still evaluate each format separately.

I extracted the game engines and evaluation tools here from my research code. The public lab runs offline on synthetic deals. It includes a Gymnasium environment, a batched PyTorch simulator and a multi-seat chip engine. The trained policies, search system and research data remain private.

[Run an episode](#run-an-episode) · [Compare agents](#compare-agents) · [Evaluation protocol](docs/protocol.md) · [Research results](#selected-results)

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

The heads-up feature vector contains 690 values. It encodes the acting player's two cards, the revealed board, street, public action history, seat, pot and stacks. The simulator holds the full deal internally. Pass only the observation and action mask to an agent. Illegal actions are rejected before the engine mutates state.

For the optional tensor backend, install PyTorch for your device and run `python -m pytest -q tests/test_batch.py`. CI compares 128 games against the scalar engine on CPU. The parity test also runs on CUDA when available. No GPU performance claims are made.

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

The [full protocol](docs/protocol.md) includes a callback example, conventions and statistical limitations. The [original teaching examples](examples/) cover paired bounded scores and exact best responses in three-card Kuhn poker.

## Reproducibility

[GitHub Actions](.github/workflows/validate.yml) tests three Python versions, compares the PyTorch and NumPy paths, and reproduces the two-seat and six-seat panels. After a successful push to main, the `offline-lab` artifact contains a source archive, both replay bundles, summaries, the showdown graphic, commit ID and checksums. Artifacts are retained for 14 days.

## Private research

We built a reinforcement learning environment for self-play and a benchmark that compares policies on identical deals. In one six-max experiment, the search agent earned **+5.61 ± 0.49 bb/100** against five copies of a particular opponent. In a separate heads-up match against Slumbot, **+0.49 ± 5.09 bb/100** left the outcome unresolved. The [results table](#selected-results) explains the setups and limitations.

The sections below describe the larger research system. Its measurements cannot be reproduced with the synthetic controls above.

## What it covers

| Area | What I work on |
|---|---|
| Strategy learning | Counterfactual regret minimization on GPU, and neural policies trained by self-play |
| Search | Real-time search on later streets on top of a trained policy |
| Evaluation | Paired matches on shared deals, variance reduction, confidence intervals, exploitability tests |
| Defense | Detecting automated play from session behavior, measured by false-alarm rate on held-out data |

Formats: heads-up, six-max cash games and tournaments.

## Architecture

```mermaid
flowchart LR
  E[Game engine and simulator] --> T[Training: CFR and self-play]
  T --> P[Frozen policies]
  P --> S[Optional search]
  P --> B[Bot evaluation]
  S --> B
  E --> B
  E --> D[Bot detection]
  D --> V[Security evaluation]
  B --> R[Results registry]
  V --> R
```

Playing strength and detection are evaluated separately, on a shared engine and log format.

## Selected results

Results come from my own evaluations. The unit is big blinds per 100 hands (bb/100), and ± is one standard error.

| Question | Result | How to read it |
|---|---|---|
| Six-max internal match against five copies of an earlier checkpoint | +35.9 ± 3.2 over 600,000 hands | One deal seed. Both policies come from the same Pluribus-style implementation. The original Pluribus system did not participate. |
| Heads-up agent with river search against Slumbot, a public benchmark bot | +0.49 ± 5.09 over 64,000 hands | Statistically indistinguishable from break-even |
| Six-max policy with search, against five copies of an external bot that also searches | +5.61 ± 0.49 on average over six stack depths, 116,000 deals | A win against this opponent; the search used the external bot's engine and a model of its play |
| Does the same search still help against a player who calls too much? | −6.92 ± 1.93 compared with playing without search | No. The gain did not carry over to this opponent |
| Does 11 times more self-play make an agent harder to exploit? | A trained exploiter won 402.0 ± 3.4 instead of 176.0 ± 2.7 | No. It became about 2.3 times more exploitable (one training seed) |

The negative results are here on purpose: they changed what I trained next.

## How experiments are run

- For the main comparisons, the aim is to write the decision rule down before opening the results.
- Candidates and baselines play the same deals, so luck largely cancels out.
- Key results get a separate review pass, usually by another AI agent.
- Ideas that miss their threshold are closed and logged, with the reason.
- AI coding agents do much of the implementation and review, under a fixed set of rules and a shared experiment log.

## Stack

Python, GPU training, self-play reinforcement learning, CFR, GitHub Actions.

## Use

This is a research project. No bot is offered for download or for play on poker sites. No license is granted for reuse of this text.
