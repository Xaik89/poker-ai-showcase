"""Generate a step-by-step offline trace from the six-action engine."""
import json

import numpy as np

from . import heads_up as hu
from .multiway import parse_card, card_str

CARDS = [parse_card(s) for s in "As Ad Kc Kd 3d 7s 9h 2c Jh".split()]
HERO = (2, 1, 3, 1)
VILLAIN = (1, 1, 2, 1, 1)
STREETS = ("Preflop", "Flop", "Turn", "River", "Showdown")


def frames():
    game = hu.Game(CARDS)
    opponent = iter(VILLAIN)
    actions = []
    for action in (*HERO, None):
        if game.done != (action is None) or (not game.done and game.to_act != 0):
            raise AssertionError("Unexpected actor or episode boundary")
        end = game.done
        features = np.zeros(hu.OBS_DIM) if end else game.obs()
        yield dict(street=STREETS[4 if end else game.street],
                   pot=game.pot(), stacks=[hu.STACK - v for v in game.contrib],
                   board=[card_str(c) for c in CARDS[4:4 + hu.BOARD_AT[game.street]]],
                   hero=[card_str(c) for c in CARDS[:2]],
                   opponent=[card_str(c) for c in CARDS[2:4]] if end else [],
                   mask=game.legal().astype(int).tolist(), action=action,
                   incoming=actions, nonzero=int(np.count_nonzero(features)),
                   reward=float(hu.payoffs([game])[0]) if end else 0.,
                   terminated=end)
        if end:
            return
        actions = []
        while True:
            seat = game.to_act
            move = next(opponent) if seat else action
            facing = game.contrib[1 - seat] > game.contrib[seat]
            verb = ("Fold", "Call" if facing else "Check", "Half pot", "Pot", "2× pot", "All-in")[move]
            actions.append(("Opponent" if seat else "Agent") + " · " + verb)
            game.step(move)
            if game.done or game.to_act == 0:
                break


if __name__ == "__main__":
    print(json.dumps(list(frames())))
