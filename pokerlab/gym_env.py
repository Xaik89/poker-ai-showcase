"""Single-agent Gymnasium adapter for the six-action heads-up game."""

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import heads_up as hu


class HeadsUpEnv(gym.Env):
    """One step covers seat zero's decision and any intervening seat-one actions.

    Pass a callable opponent(features, mask, rng) to override the test sampler.
    Illegal seat-zero moves leave the episode unchanged. Opponent failures
    invalidate the episode because seat zero's move has already been applied.
    """
    metadata = {"render_modes": []}

    def __init__(self, opponent=None):
        self.action_space = spaces.Discrete(hu.N_ACTIONS)
        self.observation_space = spaces.Dict({
            "features": spaces.Box(0., float(hu.MAX_PER_STREET), (hu.OBS_DIM,), np.float32),
            "action_mask": spaces.MultiBinary(hu.N_ACTIONS),
        })
        self._game = None
        self._opponent = opponent

    def _view(self):
        g = self._game
        return {"features": (np.zeros(hu.OBS_DIM, np.float32) if g.done else g.obs()),
                "action_mask": g.legal().astype(np.int8)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        cards = (options or {}).get("cards")
        if cards is None:
            cards = hu.deal(1, self.np_random)[0]
        self._game = hu.Game(cards)
        self._opponent_rng = np.random.default_rng(int(self.np_random.integers(2**32)))
        return self._view(), {}

    def step(self, action):
        g = self._game
        if g is None or g.done or g.to_act != 0:
            raise RuntimeError("Reset before acting")
        g.step(action)
        try:
            while not g.done and g.to_act == 1:
                if self._opponent is None:
                    move = self._opponent_rng.choice(np.flatnonzero(g.legal()))
                else:
                    move = self._opponent(g.obs(), g.legal(), self._opponent_rng)
                g.step(move)
        except Exception:
            # A retry must never apply the caller's action to seat one.
            self._game = None
            raise
        reward = float(hu.payoffs([g])[0]) if g.done else 0.
        return self._view(), reward, g.done, False, {}
