# PCE forecast pipeline

One clean pass from data to forecast for headline PCE inflation (November 2026).

## Run it
Open `PCE_pipeline.ipynb` and run all cells (about one minute). It needs `pandas`, `numpy`, `statsmodels`, `matplotlib` and `requests`. No API key: data comes from FRED's public CSV endpoint.

Re-run it twice more before presenting:
1. After BEA publishes October PCE (November 25, 2026). The October nowcast step then disappears on its own.
2. On or after December 1, when every November market reading is in. The forecast status switches from PRELIMINARY to FINAL.

## Files
| File | What it is |
|---|---|
| `series_catalog.csv` | The single list of predictors. One row each: FRED id, driver group, transform, lag, and whether it is not seasonally adjusted. Edit this to add or remove data. |
| `pce_pipeline.py` | The functions: collect, build features, select, backtest, forecast. |
| `PCE_pipeline.ipynb` | Runs the functions in order and shows the results. Section 6 holds the tests behind each decision: metric choice (6.1), R² (6.2), error shape (6.3), selection rules (6.4), significance (6.5) and multicollinearity (6.6). Section 7 repeats the key checks with lecture tools only. Section 8 tests other lecture methods (calendar month as a categorical predictor, gamma with Deviance-test selection, logistic, best subset with AIC, interactions). |
| `PCE_pipeline_model_B.ipynb` | The same pipeline with `SEASONALITY = "month"`: calendar month as a categorical predictor, 4 features. Saves to `outputs_model_B/`. |
| `MODEL_COMPARISON.md` | Model A (`PCE_pipeline.ipynb`) and Model B side by side: forecasts, backtest error, diagnostics and the case for each. |
| `DECISIONS.md` | The written defense of each statistical choice (target, test metric, validation, feature selection, model size, model family), with the numbers behind it. |
| `COURSE_ALIGNMENT.md` | Every technique mapped to the lecture it comes from, the tools that are not in the slides, and the open decision on the final model. |
| `data/raw/` | One cached CSV per FRED series (created on first run). |
| `outputs/` | `model_table.csv` (target plus every candidate), `selection_path.csv`, `backtest_scores.csv`, `final_model_coefficients.csv`, `forecast.csv`, `selection_rule_backtest.csv`, `model_comparisons.csv`, `collinearity_by_stage.csv`, `lecture_rule_models.csv`, `normality_checks.csv`, `influential_months.csv`, `seasonality_variants.csv`, `logistic_coefficients.csv`. |

## Settings that choose the final model
In the Settings cell of the notebook:
- `SIZE_RULE`: `"backtest"` (size with the best out-of-sample error) or `"lecture"` (stop forward selection at the Week 3 entry threshold, `ENTRY_THRESHOLD`, default 0.05).
- `SEASONALITY`: `"adjust"` (seasonally adjust unadjusted predictors beforehand) or `"month"` (leave them as published and put calendar month into every model as a categorical predictor).

The defaults (`"backtest"`, `"adjust"`) are the model described in `DECISIONS.md`. Section 8.1 of the notebook shows all four combinations.

## Method in five steps
1. **Collect** 72 FRED series (73 candidate predictors) plus the PCE price index.
2. **Build** each predictor with the lag we will really have in early December: lag 0 for daily and weekly series and regional Fed price surveys, lag 1 for CPI, PPI, import prices and jobs data, lag 2 for JOLTS and M2. Not-seasonally-adjusted series are adjusted only when they test seasonal.
3. **Select**: drop near-duplicates (|corr| > 0.90), then forward selection by partial F.
4. **Backtest** (expanding window, 2018 on) with the selection re-run at the start of every year, scoring every model size from 1 to 20. The size is the smallest within 0.002 pp of the best MAE.
5. **Forecast** each unpublished month, chain to the year-over-year rate, and build intervals from the backtest errors.

## How this relates to the older notebooks
- `exploring_PCE.ipynb` is still the place for the five driver-group targets and the exploratory charts.
- `PCE_analysis.ipynb` is superseded for feature selection. Its M1, M4, M5, M6 and M7 sets were built on `features_full.csv`, whose lags are one month staler than necessary; this pipeline rebuilds every series from FRED with the right lag and uses one selection procedure instead of sixteen model variants.
- Not rebuilt here yet: the per-group (Option A) models.
- Section 7.5 of the notebook refits the final model with the course's `Regression.py` if it finds the file in this folder, the folder above, or `../../SMDS Code/`.
