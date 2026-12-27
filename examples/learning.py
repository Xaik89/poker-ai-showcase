"""Offline REINFORCE on three-card Kuhn poker. Run from examples/."""
from math import exp
from random import Random
from statistics import mean

from kuhn import DEALS, KEYS, bounds, payoff, value

STEPS = (0, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000)
SEEDS = (3, 7, 13, 17, 23)


def learn(seed):
    """Seat 0 learns from sampled terminal returns. Seat 1 stays uniform."""
    rng = Random(seed)
    logits = dict.fromkeys(KEYS, 0.)
    for episode in range(STEPS[-1] + 1):
        if episode in STEPS:
            policy = {k: 1 / (1 + exp(-z)) for k, z in logits.items()}
            yield value(policy), bounds(policy)[0]
        if episode == STEPS[-1]:
            break
        cards, h, grads = rng.choice(DEALS), "", []
        while (reward := payoff(cards, h)) is None:
            seat = len(h) % 2
            key = cards[seat], h
            prob = 1 / (1 + exp(-logits[key]))
            action = rng.random() < prob
            if seat == 0:
                grads.append((key, action - prob))
            h += "b" if action else "p"
        for key, grad in grads:
            logits[key] += 0.04 * reward * grad


def curves():
    runs = [list(learn(seed)) for seed in SEEDS]
    for step, checkpoint in zip(STEPS, zip(*runs)):
        yield step, *[(min(xs), mean(xs), max(xs)) for xs in zip(*checkpoint)]


def render(rows):
    """Exact evaluation at sparse checkpoints. Bands span training seeds."""
    def x(step):
        return 84 + step * 770 / STEPS[-1]

    def y(v):
        return 239 - 225 * v

    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 458" role="img">'
    yield '<title>Kuhn poker | Training return and worst-case return</title>'
    yield '<rect width="920" height="458" rx="16" fill="#101d30"/>'
    yield '<g font-family="DejaVu Sans,sans-serif" fill="#e9f1fa">'
    yield '<text x="35" y="41" font-size="23" font-weight="bold">One policy, two different tests</text>'
    yield '<text x="35" y="70" font-size="15">Kuhn poker   /   net chips per hand   /   mean and range of five training seeds</text>'
    for v in (-.6, -.4, -.2, 0, .2, .4):
        yield f'<path d="M84 {y(v)}H854" stroke="#385169"/>'
        yield f'<text x="68" y="{y(v)+5}" text-anchor="end" font-size="14">{v:.1f}</text>'
    for k in range(0, 16001, 4000):
        yield f'<text x="{x(k)}" y="404" text-anchor="middle" font-size="14">{k:,}</text>'
    yield '<text x="469" y="436" font-size="15" text-anchor="middle">Training episodes</text>'
    for i, color, label in [(1, "#53ded1", "Uniform opponent"), (2, "#ffad74", "Exact best response")]:
        def points(series, pos):
            return " ".join(f"{x(r[0]):.2f},{y(r[i][pos]):.2f}" for r in series)
        band = points(rows, 0) + " " + points(reversed(rows), 2)
        yield f'<polygon points="{band}" fill="{color}" opacity=".2"/>'
        yield f'<polyline points="{points(rows, 1)}" stroke="{color}" stroke-width="3" fill="none"/>'
        for r in rows:
            yield f'<circle cx="{x(r[0]):.2f}" cy="{y(r[i][1]):.2f}" r="4" fill="{color}"/>'
        yield f'<text x="{84+(i-1)*350}" y="101" font-weight="bold" fill="{color}">{label}   {rows[-1][i][1]:+.3f}</text>'
    yield '</g></svg>'


if __name__ == "__main__":
    print("\n".join(render(list(curves()))))
