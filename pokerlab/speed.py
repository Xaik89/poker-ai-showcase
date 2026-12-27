"""Matched offline simulator timing. Example: python -m pokerlab.speed --device cpu"""
import argparse
import json
import platform
from statistics import median
from time import perf_counter

import numpy as np

from . import heads_up as hu


def scalar(cards):
    games = [hu.Game(row) for row in cards]
    for game in games:
        for _ in range(8):
            game.obs()
            game.legal()
            game.step(1)
    return hu.payoffs(games)


def benchmark(device, sizes, repeats):
    import torch
    from .batch import Env

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(1)
    gpu = device == "cuda"

    def tensor(cards):
        game = Env(cards, device)
        actions = torch.ones(len(cards), dtype=torch.long, device=device)
        for _ in range(8):
            game.obs()
            game.legal()
            game.step(actions)
        return game.payoffs().cpu().numpy()

    def sync():
        if gpu:
            torch.cuda.synchronize()

    def measure(fn):
        fn(cards)
        sync()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        times = []
        for _ in range(repeats):
            sync()
            start = perf_counter()
            result = fn(cards)
            sync()
            times.append(perf_counter() - start)
            np.testing.assert_array_equal(result, expected)
        elapsed = median(times)
        stats = dict(median_ms=round(elapsed * 1000, 3),
                     decisions_per_second=round(8 * n / elapsed))
        if gpu and fn is tensor:
            stats["peak_tensor_bytes"] = torch.cuda.max_memory_allocated()
        return stats

    rows = []
    for n in sizes:
        cards = hu.deal(n, np.random.default_rng(17))
        expected = scalar(cards)
        rows.append(dict(batch=n, scalar_cpu=measure(scalar), tensor=measure(tensor)))
    return dict(device=device, gpu=torch.cuda.get_device_name() if gpu else None,
                arch=platform.machine(), python=platform.python_version(),
                torch=torch.__version__, numpy=np.__version__, threads=torch.get_num_threads(),
                repeats=repeats, seed=17, decisions_per_hand=8, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1, 64, 1024])
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if min(*args.sizes, args.repeats) <= 0:
        parser.error("batch sizes and repeats must be positive")
    print(json.dumps(benchmark(args.device, args.sizes, args.repeats), indent=2))
