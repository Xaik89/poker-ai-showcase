"""Offline multi-agent Hold'em. One transition per acting seat."""

from dataclasses import dataclass
from random import Random

from .multiway import CALL, CHECK, FOLD, RAISE, Hand, Obs

ACTIONS = (FOLD, CHECK, CALL, RAISE)


@dataclass(frozen=True)
class Turn:
    observation: Obs | None
    mask: tuple[bool, ...]
    rewards: tuple[int, ...]
    terminated: bool


class TableEnv:
    """Acting-seat protocol, integer chips. Only pass Turn to an agent."""

    def __init__(self, stacks=(2000, 2000), *, button=0, bb=20, ante=0):
        self.stacks = tuple(stacks)
        self.button, self.bb, self.ante = button, bb, ante
        self._hand = None

    def reset(self, *, seed=None, deck=None) -> Turn:
        if seed is not None and deck is not None:
            raise ValueError("Choose either an explicit deck or a seed")
        self._hand = Hand(self.stacks, self.button, bb=self.bb, ante=self.ante,
                          rng=Random(seed), deck=deck)
        return self._turn()

    def _turn(self):
        if self._hand.done:
            return Turn(None, (False,) * 4, tuple(self._hand.result), True)
        o = self._hand.obs()
        mask = (bool(o.to_call), not o.to_call, bool(o.to_call), o.can_raise)
        return Turn(o, mask, (0,) * len(self.stacks), False)

    def step(self, action: str, raise_to: int = 0) -> Turn:
        if self._hand is None or self._hand.done:
            raise RuntimeError("Reset before acting")
        self._hand.apply(action, raise_to)
        return self._turn()


def sample_action(turn, rng):
    """Seedable test input. Uniform legal action type, then uniform legal size."""
    if turn.terminated:
        raise ValueError("No actions after termination")
    move = rng.choice([a for a, ok in zip(ACTIONS, turn.mask) if ok])
    obs = turn.observation
    size = rng.randint(obs.min_raise_to, obs.max_raise_to) if move == RAISE else 0
    return move, size
