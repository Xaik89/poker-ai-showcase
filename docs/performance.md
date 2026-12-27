# What the timing includes

Run from the repository root after installing PyTorch for your device.

```sh
python -m pokerlab.speed --device cpu
python -m pokerlab.speed --device cuda --sizes 1 64 1024 --repeats 7
```

The [benchmark](../pokerlab/speed.py) gives both backends identical synthetic deals. It times initialization, observation and mask construction, eight check/call actions per hand and final settlement. It excludes deck sampling and model inference. Each measured batch must match the scalar payouts. There is one warm-up followed by seven repetitions. CUDA timing waits for device completion and includes transfers, CPU showdown preparation and any synchronization in the engine. The JSON records the GPU name and peak allocated tensor bytes when CUDA is selected. A missing CUDA device raises an error.

## Public simulator on CPU

[GitHub Actions run](https://github.com/Xaik89/poker-ai-showcase/actions/runs/52135192366/job/161211009711) on x86-64, Python 3.12.16, NumPy 2.3.5, PyTorch 2.8.0 CPU, one PyTorch thread. Decisions per second use median batch time.

| Hands | Scalar CPU | Tensor CPU | Scalar ms | Tensor ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 12,099 | 1,367 | 0.661 | 5.852 |
| 64 | 79,700 | 68,489 | 6.424 | 7.476 |
| 1,024 | 87,623 | 153,216 | 93.491 | 53.467 |

For this run, batching paid off at 1,024 hands. A shared runner is noisy, so CI checks payouts and records timings without enforcing a speed threshold. No CUDA measurement of this public simulator is included yet.

## Two separate systems experiments

The following results come from the private research system. The workloads and units differ from the simulator above.

**CPU history encoding.** On a Xeon Platinum 8375C, replay of 8,192 records dropped from 46.17 to 27.93 ms (median, ten timed calls per arm). Results were byte-identical. Peak process RSS rose from 311.0 to 334.4 MiB. With three paired training runs the approximate 95% interval for the throughput ratio was 0.918–1.059. We kept the old encoder. The faster component occupied too little of the training loop to establish an end-to-end gain.

**GPU search concurrency.** In an observational sample of roughly 10,000 turn solves on H200 GPUs without MPS, adding concurrent processes mostly increased latency. For one fixed tree size the figures were as follows.

| Other concurrent solves on the device | 0 | 1 | 2 | ≥3 |
| --- | ---: | ---: | ---: | ---: |
| Seconds per solve | 4.20 | 8.34 | 13.05 | 15.51 |
| Estimated solves per GPU-second | 0.24 | 0.24 | 0.23 | 0.26 |

The overlap buckets come from service logs. This is a capacity observation for a specific search workload. It cannot establish a CPU-to-GPU speedup for rollouts or training.

[Back to the lab](../README.md)
