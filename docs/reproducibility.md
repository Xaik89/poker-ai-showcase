# Reproducing an evaluation

Start with the [installation and test commands](environment.md#run-an-episode).

## Compare agents

```sh
python -m pokerlab.report --seats 6 --deals 256 --seed 17 --out dist/six
python -m pokerlab.report --verify dist/six/bundle.json
```

This runs two arms on every seat of each deal. The shipped controls sample legal actions from separate random streams. **3,072 episodes yield 256 independent deal clusters.** The report averages seat rotations within each deal before calculating the paired difference, standard error and approximate 95% interval. The controls exercise the evaluation pipeline without requiring a trained policy.

- [Protocol and receipts](../pokerlab/benchmark.py) freeze the deal schedule, record actions and verify payouts by replay.
- [Scorecards](../pokerlab/score.py) support paired estimates, trigger subsampling, chance corrections, clustered decision errors and minimum detectable effects.
- [Control variates](../pokerlab/variance.py) fit coefficients on disjoint groups of deals. All rotations of a given deal stay together.
- [Regression tests](../tests/) cover duplicated or missing episodes, invalid actions, observation isolation, returned bets, split pots, hand rankings and parity between backends.

The [full protocol](protocol.md) includes a callback example, conventions and statistical limitations. The [CFR example](../examples/README.md) measures convergence using exact best responses.

## Reproducibility

[GitHub Actions](../.github/workflows/validate.yml) tests three Python versions, compares the PyTorch and NumPy paths, and reproduces the two-seat and six-seat panels. After a successful push to main, the `offline-lab` artifact contains a source archive, both replay bundles, summaries, the showdown and learning graphics, commit ID and checksums. Artifacts are retained for 14 days.

[Train a small policy](training.md#a-reproducible-learning-curve) · [Step through a hand](environment.md#one-episode) · [Time the simulator](performance.md)

[Back to Poker AI Lab](../README.md)
