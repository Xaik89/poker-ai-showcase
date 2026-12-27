import numpy as np
import pytest

from pokerlab import heads_up as hu
from pokerlab.multiway import parse_card


@pytest.mark.parametrize("text, actions, expected", [
    ("As Ad Ks Kd 2c 3d 7h 9s Jc", [0], -.5),
    ("As Ad Ks Kd 2c 3d 7h 9s Jc", [5, 1], 200),
    ("2c 3d 4c 5d Ts Js Qs Ks As", [5, 1], 0),
])
def test_known_payoffs(text, actions, expected):
    game = hu.Game([parse_card(c) for c in text.split()])
    with pytest.raises(ValueError):
        hu.payoffs([game])
    for move in actions:
        game.step(move)
    assert game.done and not game.legal().any()
    assert hu.payoffs([game])[0] == expected
    with pytest.raises(ValueError):
        game.step(1)


def test_hidden_card_invariance_at_every_decision():
    game = hu.Game(np.arange(9))
    for _ in range(8):
        p, n = game.to_act, hu.BOARD_AT[game.street]
        hidden = [2*(1-p), 2*(1-p)+1, *range(4+n, 9)]
        before = game.obs()
        original = game.cards.copy()
        game.cards[hidden] = np.arange(51, 51-len(hidden), -1)
        np.testing.assert_array_equal(before, game.obs())
        game.cards[:] = original
        assert before[:52].sum() == 2 and before[52:104].sum() == n
        game.step(1)
    assert game.done


@pytest.mark.parametrize("cards", [[0]*9, list(range(8)), list(range(8))+[52],
                                   list(range(8))+[-1], np.arange(9, dtype=float)])
def test_reject_invalid_deals(cards):
    with pytest.raises(ValueError):
        hu.Game(cards)
