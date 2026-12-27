import itertools
import random

from pokerlab.multiway import CHECK, CALL, FOLD, RAISE, Hand, eval7, parse_card


def ref5(cards):
    """Slow reference 5-card ranking (category, tiebreak ranks)."""
    rs = sorted((c >> 2 for c in cards), reverse=True)
    flush = len({c & 3 for c in cards}) == 1
    uniq = sorted(set(rs), reverse=True)
    straight = None
    if len(uniq) == 5 and uniq[0] - uniq[4] == 4:
        straight = uniq[0]
    if uniq == [12, 3, 2, 1, 0]:
        straight = 3
    cnt = sorted(((rs.count(r), r) for r in uniq), reverse=True)
    if straight is not None and flush:
        return (8, straight)
    if cnt[0][0] == 4:
        return (7, cnt[0][1], cnt[1][1])
    if cnt[0][0] == 3 and cnt[1][0] == 2:
        return (6, cnt[0][1], cnt[1][1])
    if flush:
        return (5, *rs)
    if straight is not None:
        return (4, straight)
    if cnt[0][0] == 3:
        return (3, cnt[0][1], *[r for c, r in cnt[1:]])
    if cnt[0][0] == 2 and cnt[1][0] == 2:
        return (2, cnt[0][1], cnt[1][1], cnt[2][1])
    if cnt[0][0] == 2:
        return (1, cnt[0][1], *[r for c, r in cnt[1:]])
    return (0, *rs)


def ref7(cards):
    return max(ref5(c) for c in itertools.combinations(cards, 5))


def test_eval_matches_reference_order():
    rng = random.Random(1)
    hands = [tuple(rng.sample(range(52), 7)) for _ in range(3000)]
    # add structured hands: boards with many pairs / flushes
    hands += [tuple(parse_card(x) for x in h.split()) for h in [
        "Ah Kh Qh Jh Th 2c 3d", "Ah 2h 3h 4h 5h Kc Kd", "As Ad Ah Ac Ks Kd 2c", "Ks Kd Kh Qs Qd Qh 2c",
        "2c 3d 4h 5s Ac Kd Qh", "9c 9d 9h 8s 8c 2d 2h", "Ac Kc Qc Jc 9c 8c 7c", "5c 5d 4h 4s 3c 3d 2h"]]
    vals = [(eval7(h), ref7(h)) for h in hands]
    for (a1, r1), (a2, r2) in zip(vals, vals[1:]):
        assert (a1 > a2) == (r1 > r2) and (a1 == a2) == (r1 == r2)


def play_random(n, stacks, ante, seed):
    rng = random.Random(seed)
    h = Hand(stacks, button=rng.randrange(n), ante=ante, rng=rng)
    while not h.done:
        legal = h.obs()
        choices = [CALL, FOLD] if legal.to_call else [CHECK]
        if legal.can_raise:
            choices.append(RAISE)
        action = rng.choice(choices)
        size = rng.randint(legal.min_raise_to, legal.max_raise_to) if action == RAISE else 0
        h.apply(action, size)
    return h, h.result


def test_chip_conservation_and_no_negative_stacks():
    for seed in range(3000):
        rng = random.Random(seed)
        n = rng.randint(2, 6)
        stacks = [rng.randint(1, 300) * 200 + rng.randint(0, 199) for _ in range(n)]
        h, res = play_random(n, stacks, rng.choice([0, 25]), seed)
        assert sum(res) == 0, (seed, res)
        for i in range(n):
            assert stacks[i] + res[i] >= 0
            assert res[i] >= -stacks[i]


def test_side_pot():
    # A wins the main pot and B wins the side pot
    deck = [parse_card(x) for x in "As Ad Kc Kd 2c 7d 3h 8s 9c Jd Qh".split()]
    deck += [c for c in range(52) if c not in deck]
    h = Hand([1000, 5000, 5000], button=0, ante=0, deck=deck)
    # preflop: seat0 BTN to act (3-handed: 0 btn, 1 sb, 2 bb)
    h.apply(RAISE, 1000)        # seat0 all-in 1000
    h.apply(RAISE, 3000)        # seat1 raises to 3000
    h.apply(CALL)               # seat2 calls 3000
    while not h.done:
        h.apply(CALL if h.obs().to_call else CHECK)
    # board 3h 8s 9c Jd Qh: seat0 AA, seat1 KK, seat2 72 -> seat0 wins main 3000, seat1 wins side 4000
    assert h.result == [2000, 1000, -3000], h.result


def test_cumulative_incomplete_raises_reopen():
    # two incomplete all-ins add up to a full raise -> seat3 may raise to 800
    h = Hand([2000, 500, 600, 2000], button=0, bb=200, deck=list(range(52)))
    assert h.to_act == 3
    h.apply(RAISE, 400)     # seat3 full raise
    h.apply(CALL)           # BTN calls 400
    h.apply(RAISE, 500)     # SB all-in 500 (incomplete)
    h.apply(RAISE, 600)     # BB all-in 600 (incomplete; cumulative +200 since seat3 acted)
    assert h.to_act == 3
    assert h.legal(3) == (200, 800, 2000)


def test_short_bb_is_nominal():
    # BB all-in for 70 chips; others still face the nominal 200 and min raise 400
    h = Hand([2000, 2000, 70], button=0, bb=200, deck=list(range(52)))
    assert h.to_act == 0
    assert h.legal(0) == (200, 400, 2000)


def test_single_incomplete_raise_does_not_reopen():
    h = Hand([3000, 3000, 500], button=0, bb=200, deck=list(range(52)))
    h.apply(RAISE, 400)     # BTN full raise
    h.apply(CALL)           # SB calls
    h.apply(RAISE, 500)     # BB all-in +100, incomplete
    assert h.to_act == 0
    assert h.legal(0) == (100, 0, 0)


def test_uncalled_chips_return():
    deck = [parse_card(x) for x in "As Ad 7c 2d 3h 8s 9c Jd Kh".split()]
    deck += [c for c in range(52) if c not in deck]
    h = Hand([5000, 1000], button=0, bb=200, deck=deck)
    h.apply(RAISE, 5000)    # SB/BTN shoves
    h.apply(CALL)           # BB calls all-in for 1000
    assert h.done and h.result == [1000, -1000]
