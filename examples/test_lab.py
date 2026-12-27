import io
import random
import unittest

from kuhn import DEALS, KEYS, bounds, payoff, train, value
from paired import paired
from report import html, read_pairs

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class EvaluationTests(unittest.TestCase):
    def test_pair_before_resampling(self):
        a = {1: .25, 2: .50, 3: .75}
        b = {3: 1., 1: .50, 2: .75}
        result = paired(a, b, margin=.1)
        self.assertEqual(result["ci95"], (.25, .25))
        self.assertEqual(result["verdict"], "improved")
        self.assertEqual(paired(b, a, margin=.1)["verdict"], "regressed")
        self.assertEqual(paired(a, b, margin=.25)["verdict"], "inconclusive")

    def test_seed_is_local_and_order_independent(self):
        a = dict.fromkeys(range(30), .5)
        b = {i: i / 30 for i in a}
        state = random.getstate()
        result = paired(a, b, margin=.02, seed=8)
        rev = dict(reversed(list(a.items())))
        self.assertEqual(result, paired(rev, b, margin=.02, seed=8))
        self.assertEqual(state, random.getstate())
        self.assertEqual(result["verdict"], "inconclusive")
        self.assertLess(result["ci95"][0], 0)
        self.assertGreater(result["ci95"][1], 0)

    def test_bad_inputs(self):
        a = {1: 0, 2: 1}
        for b in ({1: 0, 3: 1}, {1: 0}, {}, {1: -1, 2: 0},
                  {1: float("nan"), 2: 0}, {1: 1, 2: float("inf")}):
            with self.subTest(b=b), self.assertRaises(ValueError):
                paired(a, b, margin=.1)
        with self.assertRaises(ValueError):
            paired({1: 0}, {1: 1}, margin=.1)
        for kw in (dict(margin=-.01), dict(margin=0, resamples=0)):
            with self.assertRaises(ValueError):
                paired(a, a, **kw)

    def test_duplicate_and_blank_ids(self):
        for key in ("x", " ", " x "):
            with self.assertRaises(ValueError):
                read_pairs(io.StringIO(f"case_id,baseline,candidate\nx,1,0\n{key},0,1\n"))

    def test_html(self):
        scores = read_pairs(io.StringIO("case_id,baseline,candidate\nx,0,1\ny,1,0\n"))
        page = html(paired(*scores, margin=.05))
        self.assertIn("+0.00 pp · inconclusive", page)
        self.assertIn("±5.00 pp", page)


class KuhnTests(unittest.TestCase):
    def test_terminal_payoffs(self):
        self.assertEqual(len(set(DEALS)), 6)
        for a, b in DEALS:
            sign = 1 if (a, b) in (("Q", "J"), ("K", "J"), ("K", "Q")) else -1
            for h, expected in zip(("pp", "bp", "pbp", "bb", "pbb"),
                                   (sign, 1, -1, 2 * sign, 2 * sign)):
                self.assertEqual(payoff((a, b), h), expected)

    def test_uniform(self):
        p = dict.fromkeys(KEYS, .5)
        self.assertAlmostEqual(value(p), 1 / 8)
        lo, hi = bounds(p)
        self.assertAlmostEqual(hi - lo, 11 / 12)

    def test_equilibrium(self):
        p = dict.fromkeys(KEYS, 0.)
        p.update({("Q", "pb"): 1/3, ("K", "pb"): 1, ("J", "p"): 1/3,
                  ("K", "p"): 1, ("Q", "b"): 1/3, ("K", "b"): 1})
        for x in (value(p), *bounds(p)):
            self.assertAlmostEqual(x, -1 / 18)

    def test_cfr(self):
        p = train(10000)
        self.assertEqual(len(p), 12)
        lo, hi = bounds(p)
        self.assertLessEqual(lo, -1 / 18)
        self.assertGreaterEqual(hi, -1 / 18)
        self.assertLess(hi - lo, .005)
        self.assertAlmostEqual(value(p), -1 / 18, delta=.0001)
        self.assertEqual(train(50), train(50))

    def test_invalid_profiles(self):
        with self.assertRaises(ValueError):
            train(0)
        for p in ({}, dict.fromkeys(KEYS, 1.1)):
            with self.assertRaises(ValueError):
                bounds(p)

    @unittest.skipIf(torch is None, "optional PyTorch backend")
    def test_batch_against_scalar(self):
        from batch import batch_bounds
        rng = random.Random(23)
        profiles = [{k: rng.random() for k in KEYS} for _ in range(8)]
        profiles.extend([train(1), train(123)])
        ref = torch.tensor([bounds(p) for p in profiles], dtype=torch.float32)
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            devices.append("mps")
        for device in devices:
            with self.subTest(device=device):
                actual = batch_bounds(profiles, device).cpu()
                self.assertEqual(actual.shape, ref.shape)
                self.assertTrue(torch.allclose(actual, ref, rtol=0, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
