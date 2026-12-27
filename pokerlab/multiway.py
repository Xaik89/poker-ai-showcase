"""Minimal no-limit hold'em engine for 2-6 players: any stacks, ante, side pots.

Chips are integers. Default unit: big blind = 200 chips, so an ante of 0.125bb is 25 chips.
Cards are ints 0..51: rank = c >> 2 (0 = deuce .. 12 = ace), suit = c & 3.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def card_str(c: int) -> str:
    return RANKS[c >> 2] + SUITS[c & 3]


def parse_card(s: str) -> int:
    if len(s) != 2:
        raise ValueError("Expected rank and suit")
    return RANKS.index(s[0]) * 4 + SUITS.index(s[1])


# ---------------------------------------------------------------- evaluator
def _popcount(x: int) -> int:
    return bin(x).count("1")


def _straight_high(mask: int) -> int:
    """Highest rank of a 5-long straight in a 13-bit rank mask, -1 if none (wheel = 3)."""
    wheel = (mask & 0b1000000001111) == 0b1000000001111
    for hi in range(12, 3, -1):
        need = 0b11111 << (hi - 4)
        if mask & need == need:
            return hi
    return 3 if wheel else -1


_STRAIGHT = [_straight_high(m) for m in range(1 << 13)]


def _top_ranks(mask: int, k: int) -> list[int]:
    out = []
    r = 12
    while r >= 0 and len(out) < k:
        if mask >> r & 1:
            out.append(r)
        r -= 1
    return out


def _pack(cat: int, ranks: list[int]) -> int:
    v = cat
    for i in range(5):
        v = (v << 4) | (ranks[i] if i < len(ranks) else 0)
    return v


_TOP5 = [_top_ranks(m, 5) for m in range(1 << 13)]


def eval7(cards) -> int:
    """Strength of the best 5-card hand among 5-7 cards; higher is better."""
    if not 5 <= len(cards) <= 7 or len(set(cards)) != len(cards) or any(
            type(c) is not int or not 0 <= c < 52 for c in cards):
        raise ValueError("Expected 5 to 7 distinct card IDs")
    rc = [0] * 13
    sm = [0, 0, 0, 0]
    rb = 0
    for c in cards:
        r = c >> 2
        rc[r] += 1
        sm[c & 3] |= 1 << r
        rb |= 1 << r
    for s in range(4):
        if _popcount(sm[s]) >= 5:
            sf = _STRAIGHT[sm[s]]
            if sf >= 0:
                return _pack(8, [sf])
            flush = _pack(5, _TOP5[sm[s]])
            break
    else:
        flush = -1
    quads = trips = -1
    pairs = []
    trips2 = []
    for r in range(12, -1, -1):
        n = rc[r]
        if n == 4:
            quads = r
        elif n == 3:
            if trips < 0:
                trips = r
            else:
                trips2.append(r)
        elif n == 2:
            pairs.append(r)
    if quads >= 0:
        kick = _top_ranks(rb & ~(1 << quads), 1)
        return _pack(7, [quads] + kick)
    if trips >= 0 and (pairs or trips2):
        p = max(pairs + trips2)
        return _pack(6, [trips, p])
    if flush >= 0:
        return flush
    st = _STRAIGHT[rb]
    if st >= 0:
        return _pack(4, [st])
    if trips >= 0:
        return _pack(3, [trips] + _top_ranks(rb & ~(1 << trips), 2))
    if len(pairs) >= 2:
        p1, p2 = pairs[0], pairs[1]
        return _pack(2, [p1, p2] + _top_ranks(rb & ~(1 << p1) & ~(1 << p2), 1))
    if pairs:
        return _pack(1, [pairs[0]] + _top_ranks(rb & ~(1 << pairs[0]), 3))
    return _pack(0, _TOP5[rb])


# ---------------------------------------------------------------- game
FOLD, CHECK, CALL, RAISE = "f", "k", "c", "r"
STREETS = ("preflop", "flop", "turn", "river")


@dataclass
class Obs:
    """What the acting player sees."""
    seat: int
    hole: tuple
    board: tuple
    street: int
    n_seats: int
    button: int
    bb: int
    ante: int
    stacks: list            # chips behind, all seats
    bets: list              # this-street commitment, all seats
    committed: list         # whole-hand commitment, all seats
    folded: list
    allin: list
    pot: int                # all chips committed so far (incl. this street)
    to_call: int
    min_raise_to: int       # 0 if no raise allowed
    max_raise_to: int       # 0 if no raise allowed (= all-in level)
    history: list           # (seat, street, action, raise_to or amount)
    start_stacks: list
    positions: list         # position name per seat

    @property
    def n_active(self) -> int:
        return sum(1 for i in range(self.n_seats) if not self.folded[i])

    @property
    def can_raise(self) -> bool:
        return self.max_raise_to > 0


POS6 = ["LJ", "HJ", "CO", "BTN", "SB", "BB"]


def position_names(n: int, button: int) -> list:
    """Position name per seat; heads-up the button is the SB."""
    if n == 2:
        names = {button: "SB", (button + 1) % 2: "BB"}
        return [names[i] for i in range(2)]
    order = POS6[6 - n:]  # last n names, ending with BTN, SB, BB
    # seat button+1 = SB, button+2 = BB, then LJ... up to BTN
    out = [None] * n
    out[button] = "BTN"
    out[(button + 1) % n] = "SB"
    out[(button + 2) % n] = "BB"
    early = [p for p in order if p not in ("BTN", "SB", "BB")]
    for k, p in enumerate(early):
        out[(button + 3 + k) % n] = p
    return out


class Hand:
    """One hand with integer chips and explicit raise-to amounts."""

    def __init__(self, stacks, button, bb=200, sb=None, ante=0, deck=None, rng=None):
        self.n = len(stacks)
        if not 2 <= self.n <= 6 or type(button) is not int or not 0 <= button < self.n:
            raise ValueError("Expected 2 to 6 seats with a valid button")
        if any(type(x) is not int or x < 1 for x in stacks):
            raise ValueError("Stacks must be positive integers")
        if type(bb) is not int or bb < 2 or type(ante) is not int or ante < 0:
            raise ValueError("Invalid blind or ante")
        if sb is not None and (type(sb) is not int or not 0 < sb <= bb):
            raise ValueError("Invalid small blind")
        self.start = list(stacks)
        self.stacks = list(stacks)
        self.button = button
        self.bb = bb
        self.sb = bb // 2 if sb is None else sb
        self.ante = ante
        if deck is None:
            deck = list(range(52))
            (rng or random).shuffle(deck)
        deck = tuple(deck)
        if len(deck) != 52 or any(type(c) is not int for c in deck) or set(deck) != set(range(52)):
            raise ValueError("Expected a permutation of the deck")
        self.deck = deck
        self.hole = [tuple(deck[2 * i:2 * i + 2]) for i in range(self.n)]
        self.board_cards = deck[2 * self.n:2 * self.n + 5]
        self.board = ()
        self.street = 0
        self.bets = [0] * self.n
        self.committed = [0] * self.n
        self.folded = [False] * self.n
        self.allin = [False] * self.n
        self.history = []
        self.positions = position_names(self.n, button)
        self.done = False
        self.result = None
        self._post_forced()

    # forced bets
    def _put(self, i, amt):
        amt = min(amt, self.stacks[i])
        self.stacks[i] -= amt
        self.bets[i] += amt
        self.committed[i] += amt
        if self.stacks[i] == 0:
            self.allin[i] = True
        return amt

    def _post_forced(self):
        n = self.n
        if self.ante:
            for i in range(n):
                a = self._put(i, self.ante)
                self.history.append((i, 0, "ante", a))
            # antes are dead money: move them out of the street bets
            self.bets = [0] * n
        if n == 2:
            sb_seat, bb_seat = self.button, (self.button + 1) % 2
        else:
            sb_seat, bb_seat = (self.button + 1) % n, (self.button + 2) % n
        self.history.append((sb_seat, 0, "sb", self._put(sb_seat, self.sb)))
        self.history.append((bb_seat, 0, "bb", self._put(bb_seat, self.bb)))
        self.current = self.bb      # nominal big blind even when the BB posts short (TDA)
        self.last_raise = self.bb
        self.acted = set()          # acted since the last full raise
        self.level_at_act = [0] * self.n  # bet level each seat last acted at (re-opening by cumulative raises)
        self.to_act = (bb_seat + 1) % n
        self.bb_seat = bb_seat
        self._advance_if_needed()

    # helpers
    def _live(self):
        return [i for i in range(self.n) if not self.folded[i]]

    def _can_act(self, i):
        return not self.folded[i] and not self.allin[i]

    def _needs(self, i):
        return self._can_act(i) and (i not in self.acted or self.bets[i] < self.current)

    def _next_needing(self, start):
        for k in range(self.n):
            i = (start + k) % self.n
            if self._needs(i):
                return i
        return None

    def _advance_if_needed(self):
        while True:
            live = self._live()
            if len(live) == 1:
                return self._finish()
            nxt = self._next_needing(self.to_act)
            if nxt is not None:
                # if only one player can still act and he has matched, betting is over
                actors = [i for i in live if self._can_act(i)]
                if len(actors) == 1 and self.bets[nxt] >= max(self.bets):
                    return self._finish()
                else:
                    self.to_act = nxt
                    return
            # street over
            if self.street == 3:
                return self._finish()
            actors = [i for i in live if self._can_act(i)]
            self.street += 1
            self.board = tuple(self.board_cards[:(3, 4, 5)[self.street - 1]])
            self.bets = [0] * self.n
            self.current = 0
            self.last_raise = self.bb
            self.acted = set()
            self.level_at_act = [0] * self.n
            if len(actors) <= 1:
                continue  # run out the board
            first_seat = (self.button + 1) % self.n
            self.to_act = first_seat

    def pot(self):
        return sum(self.committed)

    def legal(self, i):
        if self.done or i != self.to_act:
            raise ValueError("Seat is not acting")
        level = self.current if sum(self._can_act(j) for j in self._live()) > 1 else max(self.bets)
        to_call = min(level - self.bets[i], self.stacks[i])
        # a seat that already acted may raise again only if the raises since then add up to a full raise
        reopened = i not in self.acted or self.current - self.level_at_act[i] >= self.last_raise
        can_raise = (self.stacks[i] > self.current - self.bets[i]) and reopened
        others = [j for j in self._live() if j != i and not self.allin[j]]
        if not others:
            can_raise = False
        mn = mx = 0
        if can_raise:
            mx = self.bets[i] + self.stacks[i]
            mn = min(self.current + max(self.last_raise, self.bb), mx)
        return to_call, mn, mx

    def obs(self):
        i = self.to_act
        to_call, mn, mx = self.legal(i)
        return Obs(i, self.hole[i], self.board, self.street, self.n, self.button, self.bb, self.ante,
                   list(self.stacks), list(self.bets), list(self.committed), list(self.folded),
                   list(self.allin), self.pot(), to_call, mn, mx, list(self.history), list(self.start),
                   list(self.positions))

    def apply(self, action, amount=0):
        """Apply one legal action. Raise amounts denote total street commitment."""
        i = self.to_act
        to_call, mn, mx = self.legal(i)
        allowed = (FOLD, CALL) if to_call else (CHECK,)
        if type(amount) is not int:
            raise ValueError("Chip amounts must be integers")
        if action == RAISE:
            if not mx or not mn <= amount <= mx:
                raise ValueError("Raise outside legal range")
        elif action not in allowed or amount:
            raise ValueError("Illegal action")
        if action == FOLD:
            self.folded[i] = True
            self.history.append((i, self.street, FOLD, 0))
        elif action == CHECK:
            self.acted.add(i)
            self.history.append((i, self.street, CHECK, 0))
        elif action == CALL:
            self._put(i, to_call)
            self.acted.add(i)
            self.history.append((i, self.street, CALL, self.bets[i]))
        else:
            to = int(max(mn, min(amount, mx)))
            inc = to - self.current
            self._put(i, to - self.bets[i])
            if inc >= self.last_raise:      # full raise reopens the action
                self.last_raise = inc
                self.acted = {i}
            else:                           # incomplete all-in raise
                self.acted.add(i)
            self.current = max(self.current, self.bets[i])
            self.history.append((i, self.street, RAISE, self.bets[i]))
        self.level_at_act[i] = self.current
        self.to_act = (i + 1) % self.n
        self._advance_if_needed()

    def _finish(self):
        self.done = True
        live = self._live()
        payoff = [-c for c in self.committed]
        if len(live) == 1:
            payoff[live[0]] += self.pot()
            self.result = payoff
            return
        self.board = tuple(self.board_cards)
        score = {i: eval7(self.hole[i] + self.board) for i in live}
        levels = sorted(set(self.committed[i] for i in range(self.n) if self.committed[i] > 0))
        prev = 0
        for lv in levels:
            amount = sum(max(0, min(self.committed[j], lv) - prev) for j in range(self.n))
            elig = [j for j in live if self.committed[j] >= lv]
            if not elig:  # only folded players reached this level: give it back to them
                elig = [j for j in range(self.n) if self.committed[j] >= lv]
                best = None
            else:
                best = max(score[j] for j in elig)
            winners = elig if best is None else [j for j in elig if score[j] == best]
            share, odd = divmod(amount, len(winners))
            order = sorted(winners, key=lambda j: (j - self.button - 1) % self.n)
            for k, j in enumerate(order):
                payoff[j] += share + (1 if k < odd else 0)
            prev = lv
        self.result = payoff
