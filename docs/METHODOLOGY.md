# Methodology

A short guide to the paper. Section numbers refer to it.

## Pre-match model (Section 5)

1. **Elo.** One rating per player, with a step size that falls with experience.
2. **State-space ratings.** Separate serve and return abilities with a covariance that grows with time away from play. Updates use serve points, game scores or the bare result, depending on what was recorded.
3. **Boosted trees.** 114 inputs known before the match, such as age, ranking, rest and workload. Trees were refitted quarterly, and the rating adjustment monthly, on earlier matches.
4. **Combination.** A weighted average on the logit scale, with weights fitted on July–December 2025. ATP and WTA matches use the boosted forecast alone.

## In-play model (Section 7)

The scoring rules turn point probabilities into game, set and match probabilities. The model keeps 495 weighted possibilities for serve level, ability gap and form, starts from the pre-match forecast, and updates the weights after each game with the points played.

## Evaluation (Sections 3 and 4)

- The main measure is log loss on identical matches. AUC and calibration are reported separately.
- Intervals resample whole days before matches and whole matches in play.
- A result enters a player's history only after it would have been available.
- Kalshi pre-match prices are taken two hours before the estimated start. They need a spread of at most five cents and at least one earlier trade.
- In-play samples are weighted for incomplete point records.
- Results are labelled descriptive, exploratory, validated once or pending. The ITF price-adjustment test was fixed in advance and read once on held-out matches.

## Differences between this code and the research code

- `state_space.py` leaves out the age effects of the research version. With those switched off, the rating updates agree with the original to rounding error on simulated matches.
- `inplay.py` is a slower, readable version of the original C program. With the same parameters, the two agreed to within 1e-9 on 182 score states.
- `boosted.py` contains the training method, not the feature set or the fitted model.
- Default parameters in the state-space and in-play modules are illustrative. They are not the fitted values.
- The two comparisons above were run against private code and are not part of the test suite.
