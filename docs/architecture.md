# UniversalNet architecture

A **policy** gives the probability of each legal action given what the player knows. UniversalNet combines specialized networks in a single checkpoint. This page describes the learned-sizing research configuration. The [public Gymnasium adapter](environment.md) has its own observation layout and six discrete action IDs.

![Model paths for preflop and postflop decisions and the two training critics.](architecture.svg)

## From cards to a move

1. **Represent the decision.** Encode the acting player’s cards, public board, betting context, seat and stacks. Hidden opponent cards stay out of the observation. A *range* assigns weights to possible private hands given the play so far.
2. **Propose sizes.** The preflop sizing network proposes a raise size. The postflop module provides sizes for an opening bet and a raise. The game rules constrain the available amounts.
3. **Score actions.** The policy scores fold, check or call, a sized bet or raise, and all-in. Mask illegal entries before normalizing the scores. When checking is free, the check/call entry means check.
4. **Advance play.** The engine applies the move. In a match, a player acts with its actual hand. During training the model can score many possible hands at once.

## Tensor shapes in one configuration

| Module | Representation | Output |
| --- | --- | --- |
| Preflop policy | 169 starting hand classes. Hand and table projections feed four residual blocks of width 384. | Four logits per class and decision |
| Postflop policy | One set of weights for flop, turn and river. Board-dependent hand features, public context and range information feed residual blocks and aggregation over compatible hands. | Four logits per possible hand and decision |
| V critic | State and ranges at the end of a betting round | One value per seat, starting state and possible responder hand |
| D critic | State and ranges, including which hands reach this point under a response | One contribution per seat, starting state and possible policy hand |

A flop exposes three cards. There are 49 unseen cards from the public board’s perspective, giving 49 × 48 / 2 = **1,176** two-card combinations. For two seats and one flop state each critic therefore returns a tensor of shape **[2, 1, 1176]**. A turn leaves 1,128 combinations and a river leaves 1,081. The model accounts for card conflicts when combining ranges.

## Why two critics?

Imagine an opponent who can profit by bluffing into a range with too many folds. **V** estimates what that opponent could earn with each possible bluffing hand. **D** estimates how each hand in the defending range contributes to opponents’ response values. That distinction matters when an earlier decision changes which defending hands get to the river.

Both are regressors in chip units. D supplies an input to the gradient calculation. The calculation also accounts for reach probabilities, normalization and blocked cards. A direct policy decision uses the sizing and policy modules alone.

[Follow a training iteration](training.md) · [See the stack-depth study](universal.md)

[Back to Poker AI Lab](../README.md)
