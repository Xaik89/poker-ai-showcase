# Poker AI Lab

A research project on no-limit Texas Hold'em: training agents for an imperfect-information game, measuring them honestly, and detecting bots.

**[Run the offline examples →](examples/)** Compare two agents on matched cases, generate a confidence-interval report, or train a three-card Kuhn poker policy and check both players against exact best responses. The examples include an optional batched PyTorch evaluator and [tests](examples/test_lab.py).

The Hold'em research system remains private. The examples are standalone teaching implementations with synthetic data. The results below come from the private system.

## What it covers

| Area | What I work on |
|---|---|
| Strategy learning | Counterfactual regret minimization on GPU, and neural policies trained by self-play |
| Search | Real-time search on later streets on top of a trained policy |
| Evaluation | Paired matches on shared deals, variance reduction, confidence intervals, exploitability tests |
| Defense | Detecting automated play from session behavior, measured by false-alarm rate on held-out data |

Formats: heads-up, six-max cash games and tournaments.

## Architecture

```mermaid
flowchart LR
  E[Game engine and simulator] --> T[Training: CFR and self-play]
  T --> P[Frozen policies]
  P --> S[Optional search]
  P --> B[Bot evaluation]
  S --> B
  E --> B
  E --> D[Bot detection]
  D --> V[Security evaluation]
  B --> R[Results registry]
  V --> R
```

Playing strength and detection are evaluated separately, on a shared engine and log format.

## Selected results

Results come from my own evaluations. The unit is big blinds per 100 hands (bb/100), and ± is one standard error.

| Question | Result | How to read it |
|---|---|---|
| Heads-up agent with river search against Slumbot, a public benchmark bot | +0.49 ± 5.09 over 64,000 hands | Statistically indistinguishable from break-even |
| Six-max policy with search, against five copies of an external bot that also searches | +5.61 ± 0.49 on average over six stack depths, 116,000 deals | A win against this opponent; the search used the external bot's engine and a model of its play |
| Does the same search still help against a player who calls too much? | −6.92 ± 1.93 compared with playing without search | No. The gain did not carry over to this opponent |
| Does 11 times more self-play make an agent harder to exploit? | A trained exploiter won 402.0 ± 3.4 instead of 176.0 ± 2.7 | No. It became about 2.3 times more exploitable (one training seed) |

The negative results are here on purpose: they changed what I trained next.

## How experiments are run

- For the main comparisons, the aim is to write the decision rule down before opening the results.
- Candidates and baselines play the same deals, so luck largely cancels out.
- Key results get a separate review pass, usually by another AI agent.
- Ideas that miss their threshold are closed and logged, with the reason.
- AI coding agents do much of the implementation and review, under a fixed set of rules and a shared experiment log.

## Stack

Python, GPU training, self-play reinforcement learning, CFR, GitHub Actions.

## Use

This is a research project. No bot is offered for download or for play on poker sites. No license is granted for reuse of this text.
