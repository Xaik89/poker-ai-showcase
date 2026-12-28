# Poker AI Lab

[![Validate and replay](https://github.com/Xaik89/poker-ai-showcase/actions/workflows/validate.yml/badge.svg)](https://github.com/Xaik89/poker-ai-showcase/actions/workflows/validate.yml)

I used to play poker professionally. Now I lead **UniversalNet**, a multi-agent reinforcement learning project. Can one policy adapt to different stack sizes and numbers of players? We test that by changing the table, keeping the model fixed and measuring where its decisions break down. We’re writing a paper on this work. Our longer-term goal is to cover both cash games and tournaments.

![The simulator feeds decisions to a neural policy. Training estimates profitable deviations. Evaluation compares frozen checkpoints on matched deals.](docs/system.svg)

**What you can run here.** The public lab includes a Gymnasium environment, a batched PyTorch simulator, a two-to-six-player chip engine and tools for comparing agents on synthetic deals. You can train a small policy in Kuhn poker. The UniversalNet diagrams and measurements describe our private Hold’em research. Its trainer, search system, weights and datasets stay private.

[Replay a hand](docs/environment.md) · [Inspect the network](docs/architecture.md) · [Follow training](docs/training.md) · [Compare agents](#compare-agents)

## Inside the RL environment

**One episode is one hand.** At each decision the agent sees its own cards, the public board, betting history, stacks and a mask of legal moves. The heads-up simulator plays the opponent’s turn. In the [recorded episode](docs/environment.md#one-episode) the agent acts four times, wins a 24 BB pot and earns **+12 big blinds** after subtracting its own contribution.

## How UniversalNet learns

Before the flop, the model groups starting hands into 169 classes. After the flop, one policy network handles the flop, turn and river. A sizing module proposes bet amounts. The policy assigns probabilities to legal actions.

![Separate preflop and postflop sizing and policy modules select actions. Critics V and D estimate continuation values during training.](docs/architecture.svg)

Suppose an agent folds too often on the river. An opponent could profit by bluffing more. **Exploitability descent** estimates how much an opponent could gain by changing strategy and updates our policy to reduce that gain. Two critics help estimate the effect of decisions that lead to later rounds.

[Network inputs and outputs](docs/architecture.md) · [Training iteration and critic error](docs/training.md)

## Selected results

In a heads-up experiment, we trained for another 20,000 steps. The later checkpoint gained **3.64 bb/100 at 30 BB** and lost **1.50 bb/100 at 10 BB** relative to the previous one. The mean gain was +0.69 big blinds per 100 hands, with a planned interval of [−0.35, +1.73]. **We kept the earlier checkpoint.**

[Results by stack depth](docs/universal.md#where-the-average-misled-us) · [Other experiments and negative results](docs/experiments.md)

## Run an episode

Use Python 3.11–3.13 on macOS or Linux.

```sh
git clone https://github.com/Xaik89/poker-ai-showcase.git
cd poker-ai-showcase
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests --ignore=tests/test_batch.py
python -m pokerlab.episode
```

[Run the Python loop](docs/environment.md#run-an-episode) · [CPU and GPU measurements](docs/performance.md)

## A reproducible learning curve

```sh
python examples/learning.py > learning.svg
```

This [Kuhn poker experiment](docs/training.md#a-reproducible-learning-curve) trains against a fixed opponent. Watch how its return changes when the evaluator switches to an exact best response.

## Compare agents

```sh
python -m pokerlab.report --seats 6 --deals 256 --seed 17 --out dist/six
python -m pokerlab.report --verify dist/six/bundle.json
```

Both controls play every seat on the same 256 deals. That gives 3,072 episodes but only 256 independent deal clusters. We average seat rotations within each deal before estimating the uncertainty of the difference.

[Evaluation protocol](docs/protocol.md) · [Reproducibility and CI](docs/reproducibility.md) · [Tests](tests/)

## Use

This is a research project. No bot is offered for download or for play on poker sites. No license is granted for reuse of this text.
