# Statistical decisions and why we made them

> **Status, 2026-11-30.** Two decisions have been made since this file was written: **Model A is the headline** (gasoline seasonally adjusted beforehand) with Model B as the sensitivity check, and the model has **6 features** (the five described here plus CPI airline fares; 5 and 6 are tied on the backtest). The numbers in the body are from the 2026-11-20 run (PCE published through September 2026, 5 features). The current numbers are in section 8 of `PCE_features_pipeline_final.ipynb` and in `outputs/`; they differ in the third decimal. Refresh this file after the final run. `MODEL_COMPARISON.md` and `PCE_pipeline_model_B.ipynb` are now in `../archive/pipeline_2026-11-20/`.

This is the written defense for the choices behind the November 2026 headline PCE forecast. The project is graded on whether our statistical decisions are appropriate and whether we can back them up, not on how close the final number lands. So each section below states the decision, the reasoning, the test we ran, and what would have changed our mind. Every number here comes from section 6 of `PCE_pipeline.ipynb` (run of 2026-11-20, PCE published through September 2026; backtest January 2018 to September 2026, 103 months, 69 outside 2020–22). Re-run the notebook after a data refresh and update the numbers if they move.

## Summary

| Decision | Choice | One-line reason |
|---|---|---|
| What we predict | Monthly % change in the PCE price index, then chained to the yearly rate | 11 of the 12 months in the November yearly rate are (or will be) published, so the only real unknown is one monthly change |
| Test metric | Out-of-sample MAE of the monthly change, in percentage points | It is the expected size of our miss, in the units we report; RMSE gives the same answer and is reported next to it |
| How it is measured | Expanding-window backtest, 2018 onward, with feature selection re-run inside it | Random cross-validation would train on the future; in-sample fit rewards extra features |
| Feature selection | Remove near-duplicates, then forward selection | 73 candidates for about 230 months is too many to start from the full model |
| Multicollinearity | Handled by the duplicate screen plus forward selection, checked with VIF | Largest VIF falls from 584 among all candidates to 2.0 in the final model |
| Number of features | 5, chosen by the backtest | Error is lowest at 5–6 and rises after; BIC independently picks 6 |
| Model | OLS | A gamma GLM with log link gives the same backtest error to three decimals |

## 1. Target: the monthly change, not the yearly rate

The yearly rate for November is `P_Nov2026 / P_Nov2025 − 1`. It is the product of 12 monthly changes, and by presentation day all but November's are published. So we model the monthly change and chain it onto the published index.

Modelling the yearly rate directly would look impressive and tell us nothing. Scored on the yearly rate over the backtest, our model has R² = 0.996, but "same as last month" has 0.986 and the plain historical mean has 0.980. Scored on the monthly change, the same three forecasts have R² of 0.775, 0.104 and −0.225. The monthly change is where forecasts can actually be told apart.

## 2. Test metric: out-of-sample MAE, with RMSE as a check

**Choice.** Mean absolute error of the one-month-ahead forecast, in percentage points of monthly change, over the expanding-window backtest.

**Why MAE fits this problem**

1. **It answers the question we are asked.** We hand in one number for one month. MAE is the average distance between forecast and outcome in the same units as the forecast. Because only one month is unknown, a miss of x pp on the monthly change is a miss of about x pp on the yearly rate, so MAE reads directly as "how far off we expect to be".
2. **It weights every month's miss in proportion to its size.** RMSE squares errors, so a few unusual months dominate it. In our backtest the five worst months make up 32% of total squared error but only 16% of total absolute error. Those months are mostly the 2020–22 shocks, which we do not expect November 2026 to resemble.
3. **The errors are not quite normal.** Across all backtest months they are skewed (skewness −0.69) and the Shapiro-Wilks test from Week 2 rejects normality (p = 0.003; Anderson-Darling agrees). Outside 2020–22 normality is not rejected (p = 0.28). RMSE is the natural summary when errors are normal; MAE does not rely on that.

**Why we still report RMSE.** OLS is fitted by minimising squared error, and the mean (what OLS estimates) is the best forecast under squared-error loss, so RMSE is the metric most consistent with the model itself. Someone who cares most about avoiding a large miss would prefer it. This turns out not to matter: MAE and RMSE choose the same model size (5 over all months, 4 excluding 2020–22), so the decision does not depend on which one we use.

**The test we ran.** Section 6.1 of the notebook applies the same size rule under four out-of-sample metrics (MAE and RMSE, with and without 2020–22) and four in-sample criteria, and tabulates the size each one picks. Had MAE and RMSE disagreed, we would have had to argue for one loss function over the other on the merits; they agree, so the conclusion is robust to that choice.

**Why not R² or adjusted R².** In-sample R² cannot fall when a feature is added. Going from 5 to 20 features raises in-sample R² from 0.860 to 0.888 and adjusted R² from 0.856 to 0.877, while the backtest MAE worsens from 0.077 to 0.097. A rule that maximises adjusted R² keeps about 20 features and is the worst-forecasting rule we tested. We keep R², adjusted R² and BIC for describing fit, not for choosing the model.

**Supporting numbers we also report:** bias (mean error; +0.011 pp outside 2020–22, so no systematic lean), error on Novembers only (0.079 pp, but that is just 7 months), and the improvement over naive benchmarks.

## 3. Validation design: expanding window with selection inside

- **Expanding window.** Each month is predicted by a model fitted only on earlier months. Random k-fold cross-validation would let 2024 data help predict 2022, which overstates accuracy for data ordered in time.
- **Selection inside the loop.** Features are re-selected at the start of each year using earlier data only. If we selected features once on all the data and then backtested, the backtest months would have helped choose the features and the score would be too good.
- **Benchmarks.** "Same as last month" (MAE 0.138) and "average of the last three months" (0.141). A model that cannot beat these is not worth presenting. Ours improves on them by about 0.06 pp, and a paired t-test on the monthly differences in absolute error rejects "no improvement" (t = −4.4 and −5.1, p < 0.001).
- **COVID months.** A 2020–22 dummy is in the fit, so those months do not distort the coefficients, but it is set to zero when predicting, because nobody knew in real time that a month would later be labelled unusual. Scores are shown both with and without those months.

## 4. Feature selection: duplicate screen, then forward selection

**The problem.** 73 candidate predictors and about 230 months. Many candidates measure nearly the same thing (WTI and Brent, rent and owners' equivalent rent).

**Step 1: remove near-duplicates.** Of any pair with correlation above 0.90 in absolute value, keep the one more correlated with PCE. Near-duplicates inflate variances (high VIF) and make coefficients unstable without adding information. Five candidates are removed this way.

**Step 2: forward selection.** Add, one at a time, the candidate with the largest partial F statistic.

**Why forward and not backward.** Backward elimination starts from the full model. With roughly 68 predictors and as few as 131 training months at the start of the backtest, that is about two observations per coefficient, so the starting p-values are unreliable. In the backtest, backward elimination to "all p < 0.05" kept 9 to 15 features and had MAE 0.093, against 0.077 to 0.082 for the forward rules. We still run backward elimination as a cross-check: at five features it agrees with forward selection on four of them.

**Why the stopping point is chosen by the backtest and not by p-values.** After a stepwise search the p-values are too small, because each one was the best of many tries. So we use the search only to *order* the candidates and let out-of-sample error decide how far down the list to go.

**How this differs from the lecture rule.** The Week 3 procedure stops at the first candidate whose F significance is 0.05 or more. On our data that keeps 7 features (it adds CPI airline fares and PPI farm products). The two models are not distinguishable in the backtest (MAE 0.077 against 0.082, paired t-test p = 0.11) and give the same yearly rate (3.74%). Setting `SIZE_RULE = "lecture"` in the notebook switches to the lecture rule; section 7.1 shows both side by side.

**How the competing rules did** (each applied in real time, re-run every year):

| Rule for choosing the feature set | Features kept | MAE 2018 on | MAE 2021 on |
|---|---|---|---|
| Forward, size 5 (chosen on the whole backtest) | 5 | 0.077 | 0.087 |
| Forward, stop when p ≥ 0.05 | 6–9 | 0.081 | 0.087 |
| Forward, minimum BIC | 5–8 | 0.082 | 0.088 |
| Forward, size chosen from earlier years' backtest only | 3–5 | n/a | 0.095 |
| Backward, drop until all p < 0.05 | 9–15 | 0.093 | 0.100 |
| Forward, maximum adjusted R² | 18–20 | 0.097 | 0.100 |
| Forward, minimum AIC | 14–20 | 0.097 | 0.101 |

What this shows: the rules that keep 5 to 8 features are tied, and the rules that keep more are clearly worse. BIC, an in-sample criterion built on a completely different principle, lands on almost the same size as the backtest. That agreement is the strongest argument that a small model is right.

**A caveat we should state ourselves.** The size 5 was chosen by looking at the whole backtest, so its 0.077 is slightly optimistic. The fully honest version (choose the size each year from earlier years' backtest only) scores 0.095 from 2021 on, compared with 0.087 for fixed size 5 over the same months. The gap comes entirely from 2021, when it had only three years of history and picked 3 features; from 2022 on it picks 5 every year and is identical to our choice.

**Methods we did not use.** The course rule is that the prediction must come from the regression models covered in class (no time series, no neural networks, no large language models). Lasso, ridge, random forests and principal components are not among them.

## 5. Multicollinearity

**Why it matters here.** Our candidates overlap heavily by construction: core CPI is built from the component CPIs we also include, WTI and Brent are nearly the same series, and rent and owners' equivalent rent move together. Collinearity does not bias a forecast, but it inflates the variance of the coefficients. Unstable coefficients are hard to interpret and forecast worse out of sample, which is exactly what the large models in the backtest show.

**How we measure it.** The variance inflation factor, `VIF_j = 1 / (1 − R²_j)`, where `R²_j` comes from regressing predictor j on all the others (above 5 is a warning, above 10 is serious); the condition number of the standardized predictors (above about 30 is strong collinearity); and the rank of the design matrix, which counts exactly aliased columns, the case the SWEEP algorithm detects.

**What we found** (section 6.6 of the notebook):

| Stage | Predictors | Aliased columns | Largest VIF | VIFs above 5 | Condition number |
|---|---|---|---|---|---|
| All candidates | 73 | 0 | 584 | 43 | 119 |
| After the duplicate screen | 68 | 0 | 113 | 37 | 50 |
| Final model | 5 | 0 | 2.0 | 0 | 2.4 |
| 13-feature comparison model | 13 | 0 | 4.1 | 0 | 4.5 |

**How it is handled, and why two steps.**
1. *Duplicate screen.* Of any pair correlated above 0.90, keep the one more related to PCE. This removes the obvious cases, but the table shows it is not enough: pairwise correlation cannot see a predictor that is a combination of several others (core CPI against its components), so 37 VIFs are still above 5.
2. *Forward selection.* A candidate enters only for what it adds beyond the predictors already in the model (its partial F). A predictor that is mostly a combination of ones already chosen has little left to add, so it is not picked. That is why the final VIFs are all below 2 without any explicit VIF rule.

**No exact aliasing.** The design matrix has full rank at every stage, so no column needed to be dropped for being an exact linear combination of others. We avoided creating any by entering each underlying series once: for example, the original `features_full.csv` and our component proxies both contained headline CPI, and entering both at the same lag would have made two identical columns.

**Why not other remedies.** Ridge regression and principal components also handle collinearity but are outside the course toolkit, and principal components would cost us interpretable coefficients.

## 6. Model size: 5 features

| Features | In-sample adj. R² | Backtest MAE | Backtest RMSE |
|---|---|---|---|
| 2 | 0.836 | 0.088 | 0.115 |
| 5 | 0.856 | 0.077 | 0.099 |
| 6 | 0.861 | 0.077 | 0.098 |
| 13 | 0.870 | 0.090 | 0.124 |
| 20 | 0.877 | 0.097 | 0.135 |

- 5 versus 6: no detectable difference (paired t-test p = 0.74). We take the smaller model.
- 5 versus 13: the 5-feature model is more accurate by 0.012 pp on average, and the difference is statistically significant (p = 0.026).
- 5 versus 20: more accurate by 0.020 pp (p = 0.002).

This is the principle of parsimony from Weeks 3 and 4: when two models fit about equally well, keep the one with fewer parameters. Each extra coefficient is estimated with error, and beyond the fifth or sixth feature that estimation error costs more than the feature's signal adds.

The five features, and why each makes economic sense:

| Feature | Lag | Share of explained R² (Shapley) | Why it belongs |
|---|---|---|---|
| Retail gasoline price, seasonally adjusted | same month | 55% | Energy is about 4% of spending but about 60% of the month-to-month variance in headline PCE |
| 5-year breakeven inflation rate | same month | 29% | Market's view of the inflation regime; picks up the general level that single components miss |
| Trimmed-mean CPI | previous month | 9% | Underlying, persistent inflation with outlier components removed |
| Broad dollar index | same month | 7% | A stronger dollar lowers import prices |
| PPI for airline passenger services | previous month | under 1% | BEA uses this PPI, not CPI airfares, for air travel; its negative sign reflects volatile fares reversing |

VIFs are all below 2, so the coefficients are stable enough to interpret.

## 7. Model family: OLS

The backtest was repeated with a gamma GLM (log link) on the gross ratio `1 + m/100`. MAE is 0.077 for both and RMSE 0.099 for both. Monthly changes are a fraction of a percent, so the log link is almost exactly linear over that range. We present OLS as the main model because its coefficients read directly as "pp of PCE per unit of the predictor", and show the gamma GLM as a robustness check. A Poisson model does not apply because inflation is not a count.

## 8. Prediction intervals

Intervals are the quantiles of the backtest errors outside 2020–22, not the textbook OLS interval. The textbook interval assumes the model is correctly specified with constant variance and independent errors; backtest errors already include model error and coefficients drifting over time.

## Weaknesses we should raise ourselves

- The model size was chosen on the whole backtest, so its score is slightly optimistic (section 4).
- The backtest uses today's revised data, not the figures first published, so real-time accuracy would be a little worse.
- 69 normal months is a small test sample; differences of a few thousandths of a point between similar models are noise, which is why we only claim that small models beat large ones.
- November 2025 and December 2025 are dropped because October 2025 CPI was never published.
- The breakeven rate and gasoline price for November are month-to-date averages until the month ends.

## Open points to confirm

- **Which model is final.** See section 5 of `COURSE_ALIGNMENT.md`: calendar month as a categorical predictor (Week 1) passes the nested F test and changes the forecast.
- **Whether lags of PCE itself are allowed.** They are not used anywhere in this pipeline, and an autoregressive term would be hard to square with "no time series".
- **Still to build:** the per-group models. The logistic model (section 8.3 of the notebook) and the influence diagnostics from Week 3 (section 7.3) are now done.

## Tools here that are not in the lecture slides

The backtest, MAE and RMSE, BIC, adjusted R², VIF, the condition number, the 0.90 correlation screen, the seasonal adjustment of gasoline and the intervals built from backtest errors are our own additions. None of them is a model, so the prediction still comes from course models only, but each should be introduced as our choice. `COURSE_ALIGNMENT.md` pairs each one with the lecture tool that does the same job, and section 7 of the notebook repeats the key checks with lecture tools alone (the Week 3 stopping rule, Shapiro-Wilks and Anderson-Darling, leverage and residuals, SWEEP aliasing, the correlation matrix).
