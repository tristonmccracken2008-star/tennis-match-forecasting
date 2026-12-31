# Tennis Match Forecasting

Research on forecasting professional tennis matches, and on whether better forecasts are enough to trade profitably in prediction markets.

**Paper:** [Can Tennis Forecasting Models Generate Profitable Trading Strategies?](paper/Tennis-Forecasting-Paper.pdf) (Triston Mccracken, working paper, December 2026)

## Summary

- The final pre-match model had lower log loss than an Elo baseline in two periods of 2026: 0.5260 against 0.5674, and 0.5414 against 0.5728.
- Adding 112,074 missing ITF qualifying results improved forecasts, mostly for players with short recorded histories.
- Market prices were still more accurate than the model before matches. The comparison during matches was inconclusive.
- ITF prices adjusted slightly too slowly during matches, but the effect was smaller than estimated trading costs.
- None of 76 trading rules fixed in advance met its pass requirement. The research does not show a profitable strategy.

Most forecasting results are exploratory, because the same periods were used to choose the final model. All trading results are historical simulations. No live trade was placed by these models.

## Results

Log loss on identical matches (lower is better):

| Model | Jan–Jun 2026 (40,234 matches) | Jul–15 Oct 2026 (25,290 matches) |
|---|---|---|
| Elo | 0.5674 | 0.5728 |
| State-space rating with serve points | 0.5394 | 0.5518 |
| Boosted trees | 0.5283 | 0.5440 |
| Final combination | 0.5260 | 0.5414 |

Final model minus market log loss (positive means the market was more accurate):

| Comparison | Period | Matches | Difference (95% CI) |
|---|---|---|---|
| Pre-match, Kalshi | Jan–Jun 2026 | 9,895 | +0.0054 [+0.0024, +0.0081] |
| Pre-match, Kalshi | Jul–15 Oct 2026 | 6,742 | +0.0035 [+0.0006, +0.0064] |
| Pre-match, bookmaker close | Jan–Jun 2026 | 20,718 | +0.0061 [+0.0042, +0.0079] |
| Pre-match, bookmaker close | Jul–15 Oct 2026 | 16,636 | +0.0040 [+0.0021, +0.0059] |
| In-play, Kalshi | Sep–15 Oct 2026 | 987 | +0.0029 [−0.0033, +0.0092] |

![Model minus market log loss](figures/model_vs_market.png)

![Effect of added qualifying results](figures/qualifying_results_effect.png)

More figures are in [`figures/`](figures), and the aggregate tables behind them are in [`results/`](results).

## Contents

| Path | Contents |
|---|---|
| `paper/` | The working paper |
| `tennis_forecasting/scoring.py` | Exact game, set and match probabilities from point probabilities |
| `tennis_forecasting/elo.py` | Elo baseline with delayed availability of results |
| `tennis_forecasting/state_space.py` | Serve and return ratings with uncertainty |
| `tennis_forecasting/boosted.py` | Boosted trees on top of a rating forecast |
| `tennis_forecasting/combine.py` | Weighted combination of forecasts |
| `tennis_forecasting/inplay.py` | Bayesian in-play model |
| `tennis_forecasting/evaluation.py` | Log loss, calibration, clustered bootstrap, Holm correction |
| `tennis_forecasting/costs.py` | Break-even and sample-size calculations |
| `docs/` | [Methodology](docs/METHODOLOGY.md), [limitations](docs/LIMITATIONS.md), [data sources](docs/DATA.md) |

## Running the code

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
python scripts/synthetic_example.py   # simulated players only
python scripts/make_figures.py        # redraws the figures from results/
```

Tested with Python 3.14.

## What can be reproduced

The code contains cleaned versions of the core models, not the full research pipeline. The source data cannot be redistributed, so the forecasting results in the paper cannot be reproduced from this repository alone. The tests check the scoring engine, the models' basic properties, and the calculations in Section 10 of the paper. Fitted parameters, the full feature set and the trading rules are not included.

## AI assistance

I set the research objectives, directed the investigation, chose the research priorities and interpreted the results. Claude Code assisted with the analysis code, statistical analysis, figures, literature research and drafting, and prepared this repository. ChatGPT assisted with writing and formatting the paper. I take responsibility for the research decisions and conclusions.

This repository is for research and education. It is not financial or betting advice.

## License

The code is released under the [MIT License](LICENSE). The same terms apply to the aggregate results and figures in `results/` and `figures/`.

The paper in `paper/` is **not** covered by that license; all rights to it are reserved by the author.

The source data are not included. They remain subject to each provider's terms (see [docs/DATA.md](docs/DATA.md)).
