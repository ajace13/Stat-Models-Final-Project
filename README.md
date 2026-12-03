# Forecasting November 2026 PCE inflation: data, EDA, feature selection and OLS models

Analysis Challenge project for ADSP 31014, *Statistical Models for Data Science* (University of Chicago, Autumn 2026). The problem: predict the **headline PCE inflation rate for November 2026** using only regression models covered in the course.

**Team:** _add team member names before publishing._

## What is here

The data are built from public FRED series **the way Aidan Long's pipeline builds them** (his recipe, re-implemented from his notebooks), then explored, selected on, and modeled with course methods. Run the notebooks in order:

| Order | Notebook | What it does |
|---|---|---|
| 1 | `01_pulling_data.ipynb` | Downloads each series in `series_catalog.csv` from FRED (no API key), builds one monthly predictor per catalog row (transform, seasonal adjustment where the data call for it, lag), and checks the result against the numbers saved in Aidan's notebooks. Writes `outputs/candidate_table.csv` |
| 2 | `02_eda.ipynb` | Exploratory analysis of that table: the target, every predictor, correlations, near-duplicates, stability over time, lags, outliers and the COVID window |
| 3 | `03_feature_selection_class_methods.ipynb` | Feature selection the class way: forward and backward selection (F test, 5%) on all published months, then nested F tests, Shapley values, best subset by AIC and residual checks. One labeled extra check that is not in the slides. Writes `outputs/selected_features_class_methods.csv` |
| 4 | `modeling_baseline_ols.ipynb` | The baseline OLS model on the selected predictors: coefficients, nested tests, diagnostics, November forecast with a prediction interval, chained to year over year |
| 5 | `modeling_ols_extensions.ipynb` | COVID interactions and alternative predictor sets (no lag-0 data, no energy group, no expectations group) |

Other files: `series_catalog.csv` is the list of 73 candidate predictors (72 FRED series) that defines the dataset, one row per predictor; `Regression.py` is the course helper module (used by notebooks 3 to 5); `requirements.txt` lists the packages.

## Run it

```bash
pip install -r requirements.txt
```

Open this folder in VS Code or JupyterLab and run notebook 1 first (it needs an internet connection; it caches each download in `fred_cache/`). Notebooks 2 to 5 read the tables notebook 1 and 3 write to `outputs/` and download nothing. Use each notebook's own folder as the working directory (the default).

## How the dataset is validated

The last section of notebook 1 recomputes numbers that Aidan's notebooks print and that depend only on the dataset: table shapes, the two months dropped (2025-11 and 2025-12), the seasonal-test p-values of his 17 unadjusted series, the five near-duplicates removed, the first twelve steps of his forward-selection path, and the six-feature model's coefficients, VIFs and Shapley shares. Every dataset check matches.

## Results snapshot (early-December 2026 data pull)

* **Forward selection at 5%** picks 7 predictors: retail gasoline, the 5-year breakeven inflation rate, trimmed-mean CPI, the broad dollar index, the airline PPI, airline fares CPI and the farm PPI, matching Aidan's full-sample path step for step.
* **November 2026 forecast** from the baseline OLS: **+0.03% month over month** (95% prediction interval -0.14% to +0.20%), or **3.67% year over year** (3.49% to 3.84%), against 3.84% in October.
* Predictor sets that keep same-month energy and breakeven data all forecast 3.64% to 3.69%; without same-month market data the fit falls from R-Square 0.87 to 0.53 and the forecast rises to about 3.96%.
* Interactions with the COVID window are not significant (joint F test p = 0.17), so one COVID indicator is enough.

The November values of the daily series are month-to-date averages until the month ends, so re-running later will move the forecast slightly.

## Limitations

* The F tests, p-values and R-Square are computed on the same months that chose the predictors, so they overstate forecasting accuracy. The one-month-ahead backtests are optimistic for the same reason; section 10 of notebook 3 re-runs the selection on early months only for an honest check.
* A 5% entry rule applied to 73 candidates lets a few through by chance: only four predictors survive a 1% threshold (gasoline, the breakeven, trimmed-mean CPI and the dollar index).
* Several coefficients have signs that look odd because predictors overlap; use the model for prediction, not for explaining individual effects.
* Residual diagnostics are clean, but monthly PCE is a time series, so the independence pillar is a limitation to state.
* The prediction interval covers one new month and ignores the uncertainty from choosing the predictors.

## Credits and terms

The data recipe is **Aidan Long's** (`PCE_features_pipeline_final.ipynb`, `PCE_pipeline.ipynb`); notebook 1 re-implements it from his notebooks' code and saved outputs, and any errors in the port are not his. `Regression.py` is the course helper module by Ming-Long Lam, Ph.D. (University of Chicago), included for use in this class project. All data are from FRED and the agencies that publish the series (BEA, BLS, EIA, the Federal Reserve and others).
