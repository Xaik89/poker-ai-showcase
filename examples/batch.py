"""Optional vectorized best responses. Run on CPU, CUDA or Apple MPS."""

import argparse
from itertools import product

import torch

from kuhn import validate, train


def batch_bounds(profiles, device="cpu"):
    """Return [lower, upper] for each profile as a tensor of shape (B, 2)."""
    if not profiles:
        raise ValueError("empty batch")
    for policy in profiles:
        validate(policy)

    # Six columns per seat: three bets, then three calls (J, Q, K).
    def table(rows):
        return torch.tensor(rows, device=device, dtype=torch.float32)

    def seat(first, second):
        keys = list(product((first, second), "JQK"))
        return table([[p[c, h] for h, c in keys] for p in profiles])[:, None, :]

    pure = table(list(product((0., 1.), repeat=6)))[None, :, :]
    a, b = seat("", "pb"), seat("p", "b")

    def expected(x, y):
        # Broadcast B profiles against 64 responses and all six deals.
        # This closed form is independent of the recursive CFR traversal.
        i = [0, 0, 1, 1, 2, 2]
        j = [1, 2, 0, 2, 0, 1]
        win = table([-1, -1, 1, -1, 1, 1])
        bet, call = x[..., :3][..., i], x[..., 3:][..., i]
        stab, defend = y[..., :3][..., j], y[..., 3:][..., j]
        after_bet = (1 - defend) + defend * 2 * win
        after_check = (1 - stab) * win + stab * (call * 2 * win - (1 - call))
        return (bet * after_bet + (1 - bet) * after_check).mean(dim=-1)

    lower = expected(a, pure).amin(dim=1)
    upper = expected(pure, b).amax(dim=1)
    return torch.stack((lower, upper), dim=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    rounds = (1, 100, 1000, 10000)
    results = batch_bounds([train(n) for n in rounds], args.device)
    print("rounds       lower       upper         gap")
    for n, (lo, hi) in zip(rounds, results.tolist()):
        print(f"{n:6d}  {lo:10.6f}  {hi:10.6f}  {hi - lo:10.6f}")
