"""Paired, seat-balanced experiments on synthetic deals."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from random import Random
from statistics import mean

from .env import TableEnv, sample_action
from .score import mde, paired


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(canonical(obj).encode()).hexdigest()


@dataclass(frozen=True)
class Protocol:
    deals: int = 256
    seed: int = 17
    seats: int = 6
    same_stream: bool = False

    def __post_init__(self):
        if any(type(v) is not int for v in (self.seed, self.seats, self.deals)):
            raise ValueError("Integer settings required")
        if self.deals < 2 or not 2 <= self.seats <= 6 or type(self.same_stream) is not bool:
            raise ValueError("Require at least two deals and 2–6 seats")

    def deck(self, deal):
        cards = list(range(52))
        Random(digest(["cards", self.seed, deal])).shuffle(cards)
        return cards

    def grid(self):
        for deal in range(self.deals):
            for focal in range(self.seats):
                for arm in ("A", "B"):
                    yield deal, focal, arm


def play(protocol, key, candidate=sample_action, replay=None):
    """Return one episode receipt. The callback sees only its Turn and an RNG."""
    deal, focal, arm = key
    deck = protocol.deck(deal)
    env = TableEnv(stacks=(2000,) * protocol.seats, button=deal % protocol.seats)
    turn = env.reset(deck=deck)
    state = digest([deck, env.stacks, env.button, env.bb, env.ante])
    streams = []
    for seat in range(protocol.seats):
        label = "field" if seat != focal else ("A" if protocol.same_stream else arm)
        streams.append(Random(digest(["actions", protocol.seed, deal, focal, seat, label])))
    actions = []
    while not turn.terminated:
        seat = turn.observation.seat
        if replay is None:
            actor = candidate if seat == focal else sample_action
            action, size = actor(turn, streams[seat])
        else:
            if len(actions) >= len(replay):
                raise ValueError("Truncated action log")
            recorded, action, size = replay[len(actions)]
            if recorded != seat:
                raise ValueError("Wrong acting seat")
        turn = env.step(action, size)
        actions.append([seat, action, size])
    if replay is not None and len(replay) != len(actions):
        raise ValueError("Actions after terminal state")
    return {"key": list(key), "state": state, "actions": actions,
            "payouts": list(turn.rewards)}


def collect(protocol, a=sample_action, b=sample_action):
    """Supply stateless callbacks. Both arms default to the same random sampler."""
    return [play(protocol, key, a if key[2] == "A" else b) for key in protocol.grid()]


def validate(protocol, rows):
    """Check the frozen grid and replay every receipt before scoring."""
    expected = set(protocol.grid())
    seen = {}
    for row in rows:
        key = tuple(row["key"])
        if key not in expected or key in seen:
            raise ValueError("Duplicate or unexpected cell")
        p = row["payouts"]
        if (len(p) != protocol.seats or any(type(v) is not int for v in p)
                or sum(p) != 0 or min(p) < -2000):
            raise ValueError("Invalid payouts")
        if not isinstance(row["actions"], list):
            raise ValueError("Missing action log")
        actual = play(protocol, key, replay=row["actions"])
        if canonical(actual) != canonical(row):
            raise ValueError("Replay mismatch")
        seen[key] = row
    if expected != set(seen):
        raise ValueError("Incomplete grid")
    return seen


def summarize(protocol, rows):
    grid = validate(protocol, rows)
    arms = {"A": [], "B": []}
    for deal in range(protocol.deals):
        for arm in arms:
            group = [grid[deal, i, arm] for i in range(protocol.seats)]
            # Each base deal contributes exactly one observation per arm.
            payout = mean(row["payouts"][i] for i, row in enumerate(group)) / 20
            arms[arm].append({"id": deal, "state": group[0]["state"],
                              "bb": payout, "bb_raked": payout})
    raw = paired(arms["A"], arms["B"], range(protocol.deals))["bb"]
    return {"protocol": asdict(protocol), "episodes": len(grid),
            "independent_deals": protocol.deals, "units": "bb/100",
            "paired": raw, "mde_80pct": mde(raw["b_minus_a"]["se"])}
