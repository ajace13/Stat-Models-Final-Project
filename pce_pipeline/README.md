# PCE forecast pipeline

Forecast of headline PCE inflation for November 2026, month over month and year over year.

## Start here
**`PCE_features_pipeline_final.ipynb`** is the short, current notebook: collect the data, build the features, choose the feature set, test it against alternatives, and forecast. Run all cells (about two minutes). It needs `pandas`, `numpy`, `statsmodels`, `scipy`, `matplotlib` and `requests`. No API key: data comes from FRED's public CSV endpoint.

Re-run it once more on or after December 1, when the last November gasoline reading is in. The forecast status then switches from PRELIMINARY to FINAL. Update section 8 of the notebook (the written conclusions) with the new numbers.

## Current result (run of 2026-11-30, preliminary)
| | Model A (headline) | Model B (sensitivity check) |
|---|---|---|
| Seasonality handled by | Seasonally adjusting gasoline beforehand | Calendar month as a categorical predictor |
| Features | 6: retail gasoline, 5-year breakeven, trimmed-mean CPI, dollar index, PPI airline passenger services, CPI airline fares | 5: the first four plus leisure and hospitality hourly earnings |
| Backtest MAE (104 months) | 0.077 pp | 0.077 pp |
| November 2026, month over month | +0.08% | +0.03% |
| November 2026, year over year | 3.72% | 3.67% |
| 80% of past misses, yearly rate | 3.61% to 3.82% | 3.57% to 3.77% |

The best naive benchmark has a backtest MAE of 0.139 pp. PCE is published through October 2026 (+0.32% month over month, 3.84% year over year).

## Files
| File | What it is |
|---|---|
| `PCE_features_pipeline_final.ipynb` | The pipeline and the feature decision. Section 4 runs the feature-set trials; section 8 is the written conclusion. |
| `pce_pipeline.py` | The functions: collect, build features, select, backtest, forecast, and the diagnostics. |
| `series_catalog.csv` | The candidate predictors (73). One row each: FRED id, driver group, transform, lag, and whether it is not seasonally adjusted. Edit this to add or remove data. |
| `series_catalog_extra.csv` | 14 more FRED series that were tested and not adopted (section 4, trial D). |
| `PCE_pipeline.ipynb` | The long diagnostics notebook for the same headline model: test-metric choice, selection rules, collinearity, lecture-only checks (normality, influence, SWEEP), gamma and logistic models, interactions. |
| `DECISIONS.md` | Written defense of each statistical choice. Its numbers are from the 2026-11-20 run; see the status note at the top. |
| `COURSE_ALIGNMENT.md` | Every technique mapped to the lecture it comes from. Same status note. |
| `data/raw/` | One cached CSV per FRED series, refreshed on every run. |
| `outputs/` | Written by the final notebook (see below). `outputs/checks/` is written by `PCE_pipeline.ipynb`. |

### `outputs/`
| File | Contents |
|---|---|
| `final_model_table.csv` | Target, the 2020–22 indicator and the six final features for every month, plus the November row with the target empty. **Use this to fit other model types.** |
| `candidate_table.csv` | The same table with all 73 candidates. |
| `final_features.csv` | Coefficients, p-values, VIF and Shapley share for the final features. |
| `selection_path.csv` | The forward-selection path (20 steps). |
| `backtest_scores_by_size.csv` | Out-of-sample error for every model size from 1 to 20, plus the naive benchmarks. |
| `feature_set_trials.csv` | Every competing feature set and selection rule, scored on the same backtest. |
| `model_a_vs_b.csv`, `forecast.csv` | The side-by-side comparison and the forecast with its ranges. |

## Method in five steps
1. **Collect** 72 FRED series (73 candidate predictors) plus the PCE price index.
2. **Build** each predictor with the lag we will really have in early December: lag 0 for daily and weekly series and regional Fed price surveys, lag 1 for CPI, PPI, import prices and jobs data, lag 2 for JOLTS and M2. Series published without seasonal adjustment are adjusted only when they test seasonal.
3. **Select**: drop near-duplicates (|corr| > 0.90), then forward selection by partial F.
4. **Backtest** (expanding window, 2018 on) with the selection re-run at the start of every year, scoring every model size from 1 to 20. The size is the one between 4 and 8 with the lowest MAE.
5. **Forecast** November's monthly change, chain it onto the published index for the yearly rate, and report the range of past misses.

## Decisions made (2026-11-30)
- **Model A is the headline, Model B the sensitivity check.**
- **Six features.** Five and six are tied on the backtest; seven and eight are measurably worse.
- **No extra data adopted.** A wider pool of 88 candidates and several sets chosen on economics were tested; none improved on the chosen set.

## Older material
`../archive/` holds the superseded notebooks and the 2026-11-20 run (the separate Model B notebook, both output folders and `MODEL_COMPARISON.md`). `../exploring_PCE.ipynb` is still the place for the five driver-group targets and the exploratory charts.
