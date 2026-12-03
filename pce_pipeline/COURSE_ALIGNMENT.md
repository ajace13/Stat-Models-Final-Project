# How the project lines up with the lectures

> **Status, 2026-11-30.** Two decisions have been made since this file was written: **Model A is the headline** (gasoline seasonally adjusted beforehand) with Model B as the sensitivity check, and the model has **6 features**, which settles the open decision in section 5 (5 and 6 are tied on the backtest). The numbers in the body are from the 2026-11-20 run (PCE published through September 2026, 5 features). The current numbers are in section 8 of `PCE_features_pipeline_final.ipynb` and in `outputs/`; they differ in the third decimal. Refresh this file after the final run. `MODEL_COMPARISON.md` and `PCE_pipeline_model_B.ipynb` are now in `../archive/pipeline_2026-11-20/`.

Checked on 2026-11-20 against the slides for Weeks 1 to 8 (Week 9, Gamma Regression, has not been held yet). The numbers below come from sections 7 and 8 of `PCE_pipeline.ipynb`, run the same day with PCE published through September 2026. The few that come from a one-off check outside the notebook are marked as such.

## The short version

1. **The model itself is inside the course.** It is a linear regression fitted by least squares, with features chosen by forward selection on the F test, cross-checked with backward selection, AIC, Shapley values and a gamma model. No time series model, neural network or language model produces any part of the prediction.
2. **Several supporting tools are not in the slides.** The backtest, MAE and RMSE, BIC, adjusted R², VIF, the condition number, the 0.90 correlation screen, the seasonal adjustment of gasoline prices and the prediction intervals. None of them is a model, and the TA told us to pick and defend a test metric, so most can stay if they are labelled as our own additions. Section 2 lists each one with the lecture tool that does the same job.
3. **One thing differs from the lecture procedure:** we stop forward selection where the backtest error is lowest (5 features), while the slides stop at the first candidate whose F significance is 0.05 or more (7 features). The forecast is the same either way (3.74% yearly rate).
4. **One lecture method changes the forecast:** calendar month as a categorical predictor. The nested F test says it belongs in the model (significance 0.0002), and it lowers the November forecast from +0.14% to +0.09% month over month (yearly rate 3.74% to 3.67%). This is the decision that needs a team call. See section 5.
5. **Lecture diagnostics found a weak spot.** The fifth feature (PPI for airline passenger services) has a coefficient whose sign disagrees with its own correlation with PCE, loses significance when influential months are removed, and is strongly seasonal. The first four features pass every lecture check.

## 1. What the course allows

- Week 2, "Analysis Scope": *"Your team's prediction must be based on the statistical models covered in this course. Therefore, only regression models. No time series, no neural networks, and no large language models."* Data can be "any trustworthy, publicly available data".
- Week 7, grading rubric (20 points each): everyone presents; the business problem and the statistical quantities to estimate are clearly described; data sources are explained with URLs and how they connect; "the team shows its ability to train Linear, Logistic, Poisson, or Gamma models and interpret the results to estimate key statistical quantities"; polished delivery.

The restriction is on the **model that makes the prediction**. The slides do not restrict how a team checks its model, but they also never teach out-of-sample testing, so anything we use for that needs to be presented as our own choice and explained from first principles.

## 2. Tool by tool

### In the lectures and used here

| What we do | Where it is taught | Where it is in the notebook |
|---|---|---|
| Linear regression by least squares | Weeks 1 to 3 | Sections 3 to 5 |
| Indicator for 2020–22 | Week 1 (categorical predictors, dummy variables); Week 3 ("mark the outliers with indicator variables and retrain") | Every fit |
| Forward selection: enter the candidate with the lowest F significance | Week 3 (algorithm, entry threshold 0.05) | Section 3; exact lecture version in 7.1 |
| Backward selection | Week 3 (removal threshold 0.05) | Sections 3, 6.4 and 7.1 |
| AIC = −2 log L + 2p | Week 3 (best subset) | Sections 6.1, 7.1 and 8.4 |
| R² and why a high or low value is not the goal | Weeks 2 and 3 | Section 6.2 |
| Principle of parsimony | Weeks 3 and 4 | Model size, `DECISIONS.md` section 6 |
| Shapley values on R² | Weeks 2 and 3 | Coefficient table, section 3 |
| t tests and 95% confidence intervals for coefficients | Week 2 | Coefficient table |
| Pearson correlation matrix of the predictors | Week 3 (mortgage mini-project) | Section 7.4 |
| Aliasing found with the SWEEP operator | Week 1 | Sections 6.6 and 7.4 (no aliased columns among the 73 candidates) |
| Normality: Q-Q correlation, mean absolute distance, Shapiro-Wilks, Anderson-Darling | Week 2 | Section 7.2 |
| Leverage, standardized, deleted and studentized residuals; refit without flagged months | Week 3 | Section 7.3 |
| Gamma distribution, log link, Deviance test, forward selection for a GLM | Week 4 (and Week 9 to come) | Sections 4 and 8.2 |
| Logistic regression, odds ratios, McFadden / Cox & Snell / Nagelkerke / Tjur | Weeks 5 and 6 | Section 8.3 |
| Classification accuracy at a threshold | Week 8 | Section 8.3 |
| Nested F test for a block of predictors | Week 3 | Section 8.1 |
| Interaction effects | Weeks 5 and 6 | Section 8.5 |

The final model was also refitted with the course's own `Regression.py` (`LinearRegression`, SWEEP-based). Estimates match statsmodels to 15 decimal places and no parameter is flagged as aliased (section 7.5).

### Not in the lectures

| Tool | Where we use it | Closest lecture tool | What I did or suggest |
|---|---|---|---|
| Expanding-window backtest (any train/test split) | Sections 3 and 6: model size, test metric | Deleted residuals (Week 3): the error for an observation predicted by a model fitted without it. A backtest error is the same idea using earlier months only | Keep, as the test the TA asked for. Introduce it in the talk through deleted residuals |
| MAE and RMSE | Test metric | RMSE is the square root of the average squared residual, the quantity least squares minimises (Week 3). MAE has no lecture counterpart. Week 8 says other performance metrics are left to Machine Learning I | Keep both. If you want the metric closest to class, lead with RMSE; both pick the same model |
| Stopping forward selection at the best backtest error | Section 3 | Entry threshold 0.05 on the F significance (Week 3) | Now a setting, `SIZE_RULE`. Section 7.1 shows both. Team decision, see section 5 |
| BIC and adjusted R² | Sections 6.1, 6.2, 6.4 | AIC (Week 3) | Supporting evidence only. Label as outside the slides or drop from the talk |
| VIF and condition number | Section 6.6, coefficient table | Aliasing and SWEEP (Week 1), correlation matrix and sign check (Week 3) | VIF is `1 / (1 − R²)` from regressing one predictor on the others, so it can be explained with lecture concepts. Lead with the lecture checks in 7.4 and present VIF as an extra |
| 0.90 correlation screen | Before forward selection | None. The mortgage example keeps 12 predictors correlated up to 0.999 and lets selection handle them | Unnecessary: the forward path is identical without it for the first 16 steps (7.1). Can be described as a convenience or removed |
| Seasonal adjustment of gasoline prices by calendar-month averages | Section 2 | Calendar month as a categorical predictor (Week 1) | Now a setting, `SEASONALITY`. See section 5 |
| Jarque-Bera test | Was in 6.3 | Shapiro-Wilks, Anderson-Darling (Week 2) | **Replaced** with Shapiro-Wilks. Same conclusion |
| Cook's distance | Was on the to-do list | Leverage and the four residuals (Week 3) | **Dropped** from the to-do list; 7.3 does the lecture version |
| "Bias-variance trade-off" | Wording in `DECISIONS.md` | Principle of parsimony | **Reworded** |
| Prediction intervals from backtest errors | Section 5 | Only confidence intervals for parameters are taught | Keep as a plain "range of past misses", not as a formal interval |
| Paired t-test on forecast errors | Section 6.5 | Student's t test (Week 2). We run it as a regression on an intercept | Fine as an application of the t test |
| Durbin-Watson, lag-1 autocorrelation | Old notebook notes; one column in 6.5 | None | Do not present |

### Things that could look like time series but are not

- **Lagged predictors.** Using October CPI to predict November PCE is a choice about which data exist on forecast day. The model is still an ordinary regression of one month's PCE on other series.
- **Lags of PCE itself.** Not used anywhere in the pipeline. The old `PCE_analysis.ipynb` has a model "M7" with last month's PCE as a predictor, marked there as a gray area. An autoregressive term is the defining feature of a time series model, so leave M7 out.
- **Naive benchmarks** ("same as last month", "three-month average"). These are yardsticks to beat, not our prediction.
- **Week 4 note on independence.** The slides say the independence assumption covers nearly all models "except time series". Our residuals are monthly, so say plainly that we treat months as independent given the predictors.

## 3. What the lecture diagnostics found

**Normality (7.2).** The final model's residuals pass: Shapiro-Wilks p = 0.31, Anderson-Darling 0.62 against a 5% critical value of 0.75, Q-Q correlation 0.996. So the F and t tests behind the selection are on solid ground. Backtest errors fail over all months (p = 0.003) and pass outside 2020–22 (p = 0.28).

**Influential months (7.3).** 19 of 234 months are flagged (10 with leverage above three times the average, 10 with a standardized or studentized residual above 2). Nine are inside 2020–22 and already covered by the indicator. The largest residuals are June 2008 and March 2013; the highest leverage is October and November 2008. Refitting without all 19 moves the November forecast from +0.142% to +0.154% and leaves the first four coefficients close to where they were.

**The fifth feature is fragile.** PPI for airline passenger services:
- has a negative coefficient but a positive correlation with PCE (7.4), the same puzzle the Week 3 slides raise for the 10-year Treasury;
- is no longer significant when the flagged months are removed (significance 0.15);
- is strongly seasonal on its own (8.1), and it does not enter the model at all once calendar month is a predictor. It was partly standing in for a calendar effect.

**Multicollinearity (7.4).** SWEEP finds no aliased column among the 73 candidates or in the final model. Six candidate pairs are correlated above 0.90. Among the final predictors the largest pairwise correlation is 0.61. Backward selection from all 73 candidates keeps 14 features, including headline CPI, core CPI, core goods and services less energy together, which is the collinear cluster forward selection avoids.

## 4. Lecture methods we tried adding

| Method | Lecture | Result | Verdict |
|---|---|---|---|
| Forward selection with the 0.05 entry threshold | Week 3 | 7 features; adds CPI airline fares and PPI farm products. Backtest MAE 0.082 against 0.077 for 5 features (paired t-test p = 0.11). November +0.132% against +0.142% | Either is defensible; forecast barely moves |
| Calendar month as a categorical predictor | Week 1, F test Week 3 | F = 3.41 on (11, 216), significance 0.0002. November runs about 0.05 pp below an average month. In a one-off check the effect was still significant in each half of the sample and without 2008 or 2020–22 | **Changes the forecast. See section 5** |
| Gamma regression with Deviance-test forward selection | Week 4 | Selects exactly the same 7 features as the linear model; November +0.131% against +0.132% | Confirms the model family does not matter. Good slide for "we can train a Gamma model" |
| Logistic regression: will the yearly rate rise in November? | Weeks 5, 6, 8 | Event = monthly change above 0.20% (November 2025's change). Probability 16%; the linear model implies 25%. McFadden 0.55, Tjur 0.60. Backtest accuracy 81%, the same as classifying with the linear forecast (82%), against 42% for always guessing the more common outcome | Worth adding as a second quantity: "probability the yearly rate rises". Does not change the point forecast |
| Best-subset search with AIC | Week 3 | Over the first 12 forward-path predictors AIC keeps all 12. Backtest MAE 0.086, worse than forward selection | Not adopted. Same outcome as the slides, where the chosen model was the forward/backward one, not the lowest-AIC one |
| Interaction effects | Weeks 5 and 6 | One of 10 enters (gasoline × dollar, significance 0.021). Backtest error unchanged (0.0763 against 0.0762) | Not adopted, by parsimony |
| Poisson, zero-inflated Poisson | Weeks 7 and 8 | For counts; an inflation rate is continuous and can be negative | Does not apply |
| Box-Cox transformation | Week 2 | Residuals are already normal and the response can be negative | Does not apply |

## 5. The decision that is open

Two settings at the top of the notebook now control the final model: `SEASONALITY` and `SIZE_RULE`. Section 8.1 runs all four combinations side by side:

| Seasonality handled by | Stopping rule | Features | Backtest MAE | MAE on Novembers | October MoM | November MoM | November YoY |
|---|---|---|---|---|---|---|---|
| Adjusting gasoline beforehand (current) | Backtest | 5 | 0.077 | 0.079 | +0.297 | +0.142 | 3.74 |
| Adjusting gasoline beforehand | Lecture, 0.05 | 7 | 0.082 | 0.091 | +0.302 | +0.132 | 3.74 |
| Calendar month as a categorical predictor | Backtest | 4 | 0.077 | 0.062 | +0.271 | +0.093 | 3.66 |
| Calendar month as a categorical predictor | Lecture, 0.05 | 7 | 0.085 | 0.069 | +0.267 | +0.086 | 3.65 |

What the table says:
- **The stopping rule hardly matters** for the forecast (about 0.01 pp on the yearly rate).
- **The seasonal treatment matters** (about 0.08 pp on the yearly rate). The two treatments are tied on overall backtest error (paired t-test p = 0.99). The calendar-month version is better on the seven Novembers in the backtest, where the current model over-predicted five times.

My recommendation is the third row: calendar month as a categorical predictor, four features (gasoline, 5-year breakeven, trimmed-mean CPI, dollar index). Reasons:
- Every step is from the slides: a categorical predictor (Week 1) kept because of a nested F test (Week 3), forward selection on the F test, and it replaces our home-made seasonal adjustment, the one modelling step with no lecture behind it.
- Each of the four features enters with F significance of 0.0002 or less, and the next candidate only at 0.036. The backtest and a 0.01 entry threshold both stop at four.
- All four coefficients have the same sign as their correlation with PCE, the largest pairwise correlation is 0.61, and the residuals are close to perfectly normal (Shapiro-Wilks p = 0.97).

The cost: the forecast moves further below the Cleveland Fed nowcast (3.78% on 2026-11-20), and the evidence that November runs low rests on 18 Novembers in the sample and 7 in the backtest. A reasonable alternative is to keep the current model as the headline and show the calendar-month version as a sensitivity check.

To switch, set `SEASONALITY = "month"` (and `SIZE_RULE` / `ENTRY_THRESHOLD` as wanted) in the Settings cell and re-run. `DECISIONS.md` still describes the current 5-feature model and will need its sections 4 to 6 updated once the team picks.

## 6. What changed in the files on 2026-11-20

- `PCE_pipeline.ipynb`: new settings `SIZE_RULE`, `ENTRY_THRESHOLD`, `SEASONALITY` (defaults reproduce the earlier forecast exactly); new section 7 (lecture-only checks) and section 8 (other lecture methods); Shapiro-Wilks replaces Jarque-Bera in 6.3.
- `pce_pipeline.py`: functions for the above (`lecture_rule_size`, `sweep_aliased`, `normality_checks`, `influence_table`, `coefficient_signs`, `nested_f_test`, `glm_forward_selection`, `best_subset_aic`, `logistic_event_model`) and the calendar-month option.
- `DECISIONS.md`: Shapiro-Wilks numbers, "principle of parsimony" wording, the course rule quoted correctly, and a pointer to this file.
- `outputs/`: `lecture_rule_models.csv`, `normality_checks.csv`, `influential_months.csv`, `seasonality_variants.csv`, `logistic_coefficients.csv`.

## 7. Worth confirming with the TA

- That an out-of-sample test metric (MAE or RMSE from a backtest) is acceptable even though the slides do not cover one. The TA's request for a test metric suggests yes.
- Whether lagged predictors from other series are fine under "no time series". We believe so, since the model is a plain regression.
