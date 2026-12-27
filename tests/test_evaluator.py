import numpy as np
import phevaluator

from pokerlab import evaluator


def _sign(x):
    return np.sign(x).astype(int)


def test_matches_reference_ordering():
    rng = np.random.default_rng(0)
    for n_cards in (5, 6, 7):
        hands = np.array([rng.choice(52, n_cards, replace=False) for _ in range(6000)])
        ours = evaluator.evaluate(hands)
        # phevaluator: smaller is stronger; its card id is rank * 4 + suit, same as ours.
        reference = -np.array([phevaluator.evaluate_cards(*map(int, h)) for h in hands])
        left, right = rng.integers(0, len(hands), (2, 20000))
        assert (_sign(ours[left] - ours[right]) == _sign(reference[left] - reference[right])).all()
