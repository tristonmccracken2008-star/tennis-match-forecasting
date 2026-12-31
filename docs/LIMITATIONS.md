# Limitations

- **Reused periods.** The final model was chosen after its evaluation periods had been seen. The improvements over Elo may be overstated.
- **No advantage over the market.** Pre-match prices were more accurate overall. The in-play interval includes zero, which shows neither an advantage nor equality.
- **One source for the qualifying results.** Two implementations gave similar effects, but both used the same added data. This is not an independent replication. The two periods disagreed for players with no known matches.
- **Simulated trading only.** There was no complete order-book history. Fills, queue position and delays are approximations.
- **Small samples.** Many trading tests could not detect an edge of one or two cents. Failing a test does not prove that no edge exists.
- **Short holdout.** The ITF price-adjustment holdout covers 16–31 October 2026 only.
- **Timing.** Match starts were estimated. About 2% of the quotes taken two hours before the estimated start were still from during play.
- **Incomplete records.** Point records are missing more often for long ITF matches. Weighting reduces this bias but may not remove it.
- **Pending tests.** Forward tests fixed in December 2026 had not been scored when the paper was written. Their time stamps are local records, not outside registrations.

## Corrections

The paper keeps original and corrected results side by side (Section 11.1 and Appendix A). The main ones:

- An apparently profitable rule was withdrawn because some of its "pre-match" quotes were from during play.
- A result was withdrawn because listing the winner first let a small rounding difference reveal the outcome. Later models had to give complementary forecasts when the players were swapped.
- Average serve levels had been fitted partly on later data. Refitting reduced the gains for total games and game margin, and left the match-winner gains unchanged.
