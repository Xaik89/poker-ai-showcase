"""Three-card Kuhn poker. All payoffs are net chips for seat zero.

A profile maps (own card, public history) to P(bet or call).
p = check/fold, b = bet/call. Both players ante one chip.
"""

from itertools import permutations, product

DEALS = tuple(permutations("JQK", 2))
KEYS = tuple(product("JQK", ("", "p", "b", "pb")))


def payoff(cards, h):
    """Return None at decision nodes."""
    if h in ("bp", "pbp"):
        return 1 if h == "bp" else -1
    if h in ("pp", "bb", "pbb"):
        win = "JQK".index(cards[0]) > "JQK".index(cards[1])
        return (1 if win else -1) * (1 if h == "pp" else 2)


def traverse(policy, cards, h="", reach=(1., 1.), regrets=None, sums=None):
    score = payoff(cards, h)
    if score is not None:
        return score
    i = len(h) % 2
    key = cards[i], h
    p = policy[key]

    def child(action, prob):
        r = list(reach)
        r[i] *= prob
        return traverse(policy, cards, h + action, r, regrets, sums)

    lo, hi = child("p", 1 - p), child("b", p)
    ev = (1 - p) * lo + p * hi
    if regrets is not None:
        # Opponent reach weights regrets, own reach weights the average.
        # Uniform chance contributes the same constant to every update.
        w = reach[1 - i] * (1 if i == 0 else -1)
        regrets[key][0] += w * (lo - ev)
        regrets[key][1] += w * (hi - ev)
        sums[key][0] += reach[i] * (1 - p)
        sums[key][1] += reach[i] * p
    return ev


def normalize(a, b):
    a, b = max(a, 0), max(b, 0)
    return b / (a + b) if a + b else 0.5


def train(rounds=10000):
    """Full-tree simultaneous CFR. Return the reach-weighted average."""
    if type(rounds) is not int or rounds < 1:
        raise ValueError("rounds must be a positive integer")
    regrets = {k: [0., 0.] for k in KEYS}
    sums = {k: [0., 0.] for k in KEYS}
    for _ in range(rounds):
        # Freeze the strategy for all six equiprobable deals.
        policy = {k: normalize(*regrets[k]) for k in KEYS}
        for cards in DEALS:
            traverse(policy, cards, regrets=regrets, sums=sums)
    return {k: normalize(*sums[k]) for k in KEYS}


def validate(policy):
    if policy.keys() != set(KEYS) or not all(0 <= x <= 1 for x in policy.values()):
        raise ValueError("expected one probability per information set")


def value(policy):
    validate(policy)
    return sum(traverse(policy, d) for d in DEALS) / len(DEALS)


def bounds(policy):
    """Exact best-response bounds from 64 pure responses per seat."""
    validate(policy)

    def responses(i):
        keys = [k for k in KEYS if len(k[1]) % 2 == i]
        for actions in product((0, 1), repeat=len(keys)):
            yield value({**policy, **dict(zip(keys, actions))})

    return min(responses(1)), max(responses(0))


if __name__ == "__main__":
    avg = train()
    ev, (lo, hi) = value(avg), bounds(avg)
    print(f"EV={ev:.8f} bounds=[{lo:.8f}, {hi:.8f}] gap={hi - lo:.8f}")
