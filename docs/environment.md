# The public RL environment

## One episode

An **episode** starts when `reset(seed)` deals a new hand and posts the blinds. A **step** applies the agent’s move and advances the opponent until the agent acts again or the hand ends. The resulting sequence of observations, actions and rewards is a **trajectory**.

![A recorded hand. Raise half pot, check, raise pot, check. Seat zero earns 12 big blinds at showdown.](episode-flow.svg)

[Download the interactive replay](https://github.com/Xaik89/poker-ai-showcase/raw/refs/heads/main/docs/episode.html) and open it locally. Use the arrow keys to follow a single episode. The viewer shows the acting player's observations and reveals the opponent’s cards at showdown. [CI checks the replay against Gymnasium](../tests/test_episode.py).

Each row is one decision for seat zero. The mask is ordered by action ID. A zero disables that action. The first step includes an opponent call and a check on the next street.

| Decision | Pot before | Mask | Recorded action | Reward returned |
| --- | ---: | --- | --- | ---: |
| Preflop | 1.5 BB | `111111` | Raise half pot | 0 |
| Flop | 4 BB | `011111` | Check | 0 |
| Turn | 6 BB | `111111` | Raise pot | 0 |
| River | 24 BB | `011111` | Check | +12 BB |

Each player put in 12 BB. Seat zero won the 24 BB pot, so its net reward was +12 BB. A natural end returns `terminated=True` and `truncated=False`. A broken opponent invalidates the episode and requires a reset.

On the flop the board is 3♦ 7♠ 9♥. The opponent has checked, so the agent can check for free. The first bit of the mask is zero because folding is disabled here. The opponent’s K♣ K♦ appear only at showdown. A fold can end a heads-up episode before the river.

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

The [Gymnasium adapter](../pokerlab/gym_env.py) exposes seat zero in a heads-up game. The following loop samples legal actions. No model, account or external service is required.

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
| [HeadsUpEnv](../pokerlab/gym_env.py) | Six masked actions at 200 BB. An optional callback handles seat one. | Seat zero, in big blinds |
| [Batched simulator](../pokerlab/batch.py) | Each active row advances one decision per step. Action 1 pads completed rows. | Vector of seat-zero payoffs in big blinds |
| [TableEnv](../pokerlab/env.py) | 2–6 seats, variable stacks, antes, side pots and explicit raise-to amounts. One acting seat per step. | One integer chip delta per seat |

The heads-up feature vector contains 690 values. It encodes the acting player's two cards, the revealed board, street, public action history, seat, pot and stacks. The simulator holds the full deal internally. Pass only the observation and action mask to an agent. The engine checks each action before applying it.

For the optional tensor backend, install PyTorch for your device and run `python -m pytest -q tests/test_batch.py`. CI compares 128 games against the scalar engine on CPU. The parity test also runs on CUDA when available. In [one CPU run](performance.md), the scalar engine led at batch size 1 and the tensor backend led at 1,024. The same timing script supports CUDA.

The six action IDs above belong to the public heads-up adapter. The [research policy](architecture.md) uses a different action representation with learned sizing.

## One hand, two pots

The button moves all-in for 1,000 chips. The small blind raises to 3,000 and the big blind calls. Both remaining players check all three streets. The aces win the main pot. The kings win the side pot because the short stack never contributed to it.

![Three-seat terminal replay. The button gains 2,000 chips, the small blind gains 1,000 and the big blind loses 3,000.](showdown.svg)

The illustration comes from [an executable episode](../pokerlab/trace.py). CI replays it and compares the SVG byte for byte. Hole cards appear together only in the post-hand illustration.

[Back to Poker AI Lab](../README.md)
