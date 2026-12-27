"""Heads-up no-limit hold'em, fixed stacks (200bb, blinds 0.5/1, amounts in bb), for self-play training.

Seat 0 is the small blind / button (acts first preflop, last postflop). Actions:
0 fold, 1 check/call, 2 bet/raise half pot, 3 pot, 4 two pots, 5 all-in.
A raise of fraction f puts in to_call + f * (pot + to_call). Sizes that would reach the stack are illegal (use 5).
"""
import numbers
import numpy as np

from . import evaluator

STACK, SB, BB = 200.0, 0.5, 1.0
N_ACTIONS = 6
FRACTIONS = {2: 0.5, 3: 1.0, 4: 2.0}
MAX_PER_STREET = 16  # enough for the fixed 200bb, half-pot-or-larger menu
OBS_SCHEMA = "hu-history-v1"
HIST_FEATS = 2 + N_ACTIONS + 1  # actor is me / opponent, action one-hot, amount / pot
OBS_DIM = 52 + 52 + 4 + 4 * MAX_PER_STREET * HIST_FEATS + 6
BOARD_AT = (0, 3, 4, 5)


class Game:
    __slots__ = ("cards", "street", "contrib", "street_contrib", "to_act", "acted", "hist", "done", "folded")

    def __init__(self, cards):
        self.cards = evaluator.validate([cards])[0]
        self.street = 0
        self.contrib = [SB, BB]
        self.street_contrib = [SB, BB]
        self.to_act = 0
        self.acted = 0
        self.hist = [[] for _ in range(4)]
        self.done = False
        self.folded = -1

    def pot(self):
        return self.contrib[0] + self.contrib[1]

    def legal(self):
        if self.done:
            return np.zeros(N_ACTIONS, dtype=bool)
        p = self.to_act
        to_call = self.street_contrib[1 - p] - self.street_contrib[p]
        stack_left = STACK - self.contrib[p]
        opp_left = STACK - self.contrib[1 - p]
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[0] = to_call > 0
        mask[1] = True
        if stack_left > to_call and opp_left > 0:
            for a, f in FRACTIONS.items():
                mask[a] = to_call + f * (self.pot() + to_call) < stack_left
            mask[5] = True
        return mask

    def step(self, a):
        if self.done:
            raise ValueError("Cannot act on a finished game")
        if isinstance(a, bool) or not isinstance(a, numbers.Integral):
            raise ValueError("Action must be an integer ID")
        if not 0 <= a < N_ACTIONS or not self.legal()[a]:
            raise ValueError(f"Illegal action: {a}")
        if len(self.hist[self.street]) >= MAX_PER_STREET:
            raise ValueError("History capacity exceeded; update the observation schema")
        p = self.to_act
        to_call = self.street_contrib[1 - p] - self.street_contrib[p]
        pot_before = self.pot()
        if a == 0:
            self.done, self.folded = True, p
            self.hist[self.street].append((p, 0, 0.0))
            return
        if a == 1:
            put = min(to_call, STACK - self.contrib[p])
        elif a == 5:
            put = STACK - self.contrib[p]
        else:
            put = to_call + FRACTIONS[a] * (pot_before + to_call)
        self.contrib[p] += put
        self.street_contrib[p] += put
        self.hist[self.street].append((p, a, put / pot_before))
        self.acted += 1
        self.to_act = 1 - p
        # A check or call closes the street once both players have acted on it (a preflop limp does not).
        if a == 1 and self.acted >= 2:
            self._next_street()

    def _next_street(self):
        if max(self.contrib) >= STACK or self.street == 3:  # all-in run-out or river closed: showdown
            self.done = True
            return
        self.street += 1
        self.street_contrib = [0.0, 0.0]
        self.acted = 0
        self.to_act = 1  # BB first postflop

    def obs(self):
        if self.done:
            raise ValueError("No acting seat after termination")
        p = self.to_act
        x = np.zeros(OBS_DIM, dtype=np.float32)
        x[self.cards[p * 2]] = x[self.cards[p * 2 + 1]] = 1.0  # cards 0-1 for seat 0, 2-3 for seat 1
        for c in self.cards[4 : 4 + BOARD_AT[self.street]]:
            x[52 + c] = 1.0
        x[104 + self.street] = 1.0
        off = 108
        for s in range(4):
            if len(self.hist[s]) > MAX_PER_STREET:
                raise ValueError("History exceeds observation capacity")
            for i, (actor, act, amt) in enumerate(self.hist[s]):
                base = off + (s * MAX_PER_STREET + i) * HIST_FEATS
                x[base + (0 if actor == p else 1)] = 1.0
                x[base + 2 + act] = 1.0
                x[base + 2 + N_ACTIONS] = min(amt, 5.0)
        off += 4 * MAX_PER_STREET * HIST_FEATS
        to_call = self.street_contrib[1 - p] - self.street_contrib[p]
        x[off : off + 6] = (p, self.pot() / STACK, to_call / max(self.pot(), 1.0),
                            (STACK - self.contrib[p]) / STACK, (STACK - self.contrib[1 - p]) / STACK, self.acted)
        return x


def deal(n, rng):
    """n x 9 card arrays: SB hole (2), BB hole (2), board (5)."""
    return np.argsort(rng.random((n, 52)), axis=1)[:, :9]


def payoffs(games):
    """Seat-0 winnings in bb for finished games (showdowns evaluated in one batch)."""
    if any(not g.done for g in games):
        raise ValueError("Unfinished game")
    out = np.zeros(len(games))
    sd = [i for i, g in enumerate(games) if g.folded < 0]
    if sd:
        cards = np.array([games[i].cards for i in sd])
        s0 = evaluator.evaluate(np.concatenate([cards[:, 0:2], cards[:, 4:9]], axis=1))
        s1 = evaluator.evaluate(np.concatenate([cards[:, 2:4], cards[:, 4:9]], axis=1))
        for k, i in enumerate(sd):
            g = games[i]
            win = min(g.contrib)  # equal at showdown except an uncalled all-in excess, returned
            out[i] = win * np.sign(s0[k] - s1[k])
    for i, g in enumerate(games):
        if g.folded >= 0:
            out[i] = -g.contrib[0] if g.folded == 0 else g.contrib[1]
    return out
