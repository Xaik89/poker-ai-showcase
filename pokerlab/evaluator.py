"""Vectorized best-five-of-N hold'em evaluator: larger score is a stronger hand.

Cards are ints 0..51, rank = card // 4 (0 is a deuce, 12 an ace), suit = card % 4.
"""

import numpy as np

_RANKS = np.arange(13)
_BASE = 13
_CATEGORY_SCALE = _BASE**5
# Straight windows: high card 12 (A) down to 3 (the wheel, A-2-3-4-5).
_STRAIGHT_HIGHS = np.arange(12, 2, -1)


def _straight_high(present: np.ndarray) -> np.ndarray:
    """Highest straight top rank per row of a N x 13 presence mask, -1 if none."""
    with_low_ace = np.concatenate([present[:, 12:13], present], axis=1)  # index 0 is the low ace
    best = np.full(present.shape[0], -1)
    for high in _STRAIGHT_HIGHS[::-1]:
        window = with_low_ace[:, high - 3 : high + 2]  # shifted by one for the low ace column
        best = np.where(window.all(axis=1), high, best)
    return best


def _top_ranks(mask: np.ndarray, k: int) -> np.ndarray:
    """The k highest ranks set in a N x 13 mask, padded with 0 (never decides a tie)."""
    keyed = np.where(mask, _RANKS + 1, 0)
    top = -np.sort(-keyed, axis=1)[:, :k] - 1
    return np.maximum(top, 0)


def _digits(*columns: np.ndarray) -> np.ndarray:
    score = np.zeros(columns[0].shape[0], dtype=np.int64)
    for column in columns:
        score = score * _BASE + column
    for _ in range(5 - len(columns)):
        score = score * _BASE
    return score


def validate(cards, widths=(9,)):
    cards = np.asarray(cards)
    if (cards.ndim != 2 or not len(cards) or cards.shape[1] not in widths
            or cards.dtype.kind not in "iu" or np.any(cards < 0) or np.any(cards >= 52)
            or np.any(np.diff(np.sort(cards, axis=1), axis=1) == 0)):
        raise ValueError(f"Expected distinct card IDs 0..51 per row, width in {widths}")
    return cards.astype(np.int64, copy=True)


def evaluate(cards: np.ndarray) -> np.ndarray:
    """Scores for a N x n array of cards (5 <= n <= 7)."""
    cards = validate(cards, (5, 6, 7))
    ranks = cards // 4
    suits = cards % 4
    rank_counts = (ranks[:, :, None] == _RANKS).sum(axis=1)
    present = rank_counts > 0

    suit_rank = np.zeros((cards.shape[0], 4, 13), dtype=bool)
    rows = np.repeat(np.arange(cards.shape[0]), cards.shape[1])
    suit_rank[rows, suits.ravel(), ranks.ravel()] = True
    suit_counts = suit_rank.sum(axis=2)
    has_flush = suit_counts.max(axis=1) >= 5
    flush_mask = suit_rank[np.arange(cards.shape[0]), suit_counts.argmax(axis=1)]

    straight_flush_high = np.where(has_flush, _straight_high(flush_mask), -1)
    straight_high = _straight_high(present)

    quads = _top_ranks(rank_counts == 4, 1)[:, 0]
    has_quads = (rank_counts == 4).any(axis=1)
    trips = _top_ranks(rank_counts == 3, 2)
    n_trips = (rank_counts == 3).sum(axis=1)
    pairs = _top_ranks(rank_counts == 2, 3)
    n_pairs = (rank_counts == 2).sum(axis=1)

    score = np.zeros(cards.shape[0], dtype=np.int64)
    decided = np.zeros(cards.shape[0], dtype=bool)

    def assign(condition, category, tiebreak):
        nonlocal score, decided
        take = condition & ~decided
        score = np.where(take, category * _CATEGORY_SCALE + tiebreak, score)
        decided |= take

    assign(straight_flush_high >= 0, 8, _digits(np.maximum(straight_flush_high, 0)))
    quad_kicker = _top_ranks(present & (_RANKS != quads[:, None]), 1)[:, 0]
    assign(has_quads, 7, _digits(quads, quad_kicker))
    full_house_pair = np.where(n_trips >= 2, np.maximum(trips[:, 1], pairs[:, 0]), pairs[:, 0])
    assign((n_trips >= 1) & ((n_trips >= 2) | (n_pairs >= 1)), 6, _digits(trips[:, 0], full_house_pair))
    flush_top = _top_ranks(flush_mask, 5)
    assign(has_flush, 5, _digits(*flush_top.T))
    assign(straight_high >= 0, 4, _digits(np.maximum(straight_high, 0)))
    trip_kickers = _top_ranks(present & (_RANKS != trips[:, :1]), 2)
    assign(n_trips >= 1, 3, _digits(trips[:, 0], *trip_kickers.T))
    two_pair_kicker = _top_ranks(present & (_RANKS != pairs[:, :1]) & (_RANKS != pairs[:, 1:2]), 1)[:, 0]
    assign(n_pairs >= 2, 2, _digits(pairs[:, 0], pairs[:, 1], two_pair_kicker))
    pair_kickers = _top_ranks(present & (_RANKS != pairs[:, :1]), 3)
    assign(n_pairs == 1, 1, _digits(pairs[:, 0], *pair_kickers.T))
    assign(np.ones_like(decided), 0, _digits(*_top_ranks(present, 5).T))
    return score
