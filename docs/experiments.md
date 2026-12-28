# Earlier experiments and decisions

These earlier experiments used several different agents. They are separate from the [UniversalNet checkpoint study](universal.md). The unit is big blinds per 100 hands (bb/100), and ± is one standard error.

| Question | Result | How to read it |
|---|---|---|
| Six-max internal match against five copies of an earlier checkpoint | +35.9 ± 3.2 over 600,000 hands | One deal seed. Both policies come from the same Pluribus-style implementation. The original Pluribus system did not participate. |
| Heads-up agent with river search against Slumbot, a public benchmark bot | +0.49 ± 5.09 over 64,000 hands | Statistically indistinguishable from break-even |
| Six-max policy with search, against five copies of an external bot that also searches | +5.61 ± 0.49 on average over six stack depths, 116,000 deals | A win against this opponent. The search used the external bot's engine and a model of its play |
| Does the same search still help against a player who calls too much? | −6.92 ± 1.93 compared with playing without search | No. The gain did not carry over to this opponent |
| Does 11 times more self-play make an agent harder to exploit? | A trained exploiter won 402.0 ± 3.4 instead of 176.0 ± 2.7 | The trained opponent won about 2.3× as much on one training seed. True exploitability remains unknown. |

The negative results are here because they changed what I trained next.

## How experiments are run

- For the main comparisons, the aim is to write the decision rule down before opening the results.
- Candidates and baselines play the same deals, so luck largely cancels out.
- Key results get a separate review pass, usually by another AI agent.
- Ideas that miss their threshold are closed and logged, with the reason.
- AI coding agents do much of the implementation and review, under a fixed set of rules and a shared experiment log.

[Back to Poker AI Lab](../README.md)
