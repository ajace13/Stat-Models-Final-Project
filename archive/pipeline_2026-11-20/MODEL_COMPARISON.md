# Model A and Model B side by side

Two complete versions of the November 2026 headline PCE forecast, so the team can choose. Both were run on 2026-11-20 with PCE published through September 2026. Both forecasts are preliminary until October PCE is out (November 25) and November's market data is complete (December 1); re-run both notebooks then.

The only difference between them is how calendar-month patterns are handled. Data, lags, candidate list, forward selection, backtest and every check are identical.

| | Model A | Model B |
|---|---|---|
| Notebook | `PCE_pipeline.ipynb` | `PCE_pipeline_model_B.ipynb` |
| Results folder | `outputs/` | `outputs_model_B/` |
| Setting | `SEASONALITY = "adjust"` | `SEASONALITY = "month"` |
| Seasonality | Retail gasoline is seasonally adjusted before modelling (our own step, not in the slides) | Predictors are left as published; calendar month is a categorical predictor in every model (Week 1) |
| Features chosen | 5: retail gasoline, 5-year breakeven, trimmed-mean CPI, dollar index, PPI airline passenger services | 4: retail gasoline, 5-year breakeven, trimmed-mean CPI, dollar index (plus the 11 month indicators) |
| **October 2026, month over month** | **+0.30%** | **+0.27%** |
| **November 2026, month over month** | **+0.14%** | **+0.09%** |
| **November 2026, year over year** | **3.74%** | **3.66%** |
| 80% range of past misses, yearly rate | 3.62% to 3.86% | 3.55% to 3.78% |
| Backtest MAE, all 103 months | 0.077 | 0.077 |
| Backtest RMSE | 0.099 | 0.099 |
| Backtest MAE outside 2020–22 | 0.061 | 0.060 |
| Backtest MAE on the 7 Novembers | 0.079 | 0.062 |
| In-sample R² | 0.860 | 0.881 |
| Lecture rule (entry threshold 0.05) would keep | 7 features | 7 features |
| Coefficient signs agree with simple correlations | 4 of 5 (airline PPI does not) | 4 of 4 |
| Largest VIF | 2.0 | 2.0 |
| Residual normality, Shapiro-Wilks p | 0.31 | 0.97 |
| Backtest-error normality outside 2020–22, Shapiro-Wilks p | 0.28 | 0.05 |
| Months flagged as influential | 19 | 11 |
| Forecast if flagged months are removed | +0.154% | +0.101% |
| Probability the yearly rate rises in November (logistic) | 16% | 9% |
| Cleveland Fed nowcast on 2026-11-20, for reference | 3.78% yearly, +0.17% monthly | same |

## How to read the difference

- The two models are tied on overall out-of-sample error (paired t-test on absolute errors, p = 0.99). Neither can be called more accurate overall.
- They disagree by about 0.05 pp on November and 0.03 pp on October, which adds up to 0.08 pp on the yearly rate.
- The gap is a calendar effect. In Model A the month indicators are jointly significant when added (nested F test, F = 3.41 on 11 and 216 degrees of freedom, significance 0.0002), and November runs about 0.05 pp below an average month. Model A ignores that; Model B includes it.

## The case for each

**Model A**
- It is the model the team has already seen and `DECISIONS.md` documents.
- It is closer to the Cleveland Fed nowcast.
- Fewer parameters (7 against 17 with the month indicators).
- Weak spots: the seasonal adjustment of gasoline is not a lecture method, and the fifth feature (airline PPI) has a sign that disagrees with its correlation, loses significance without the influential months, and is strongly seasonal.

**Model B**
- Every step is a lecture method: a categorical predictor (Week 1), kept because of a nested F test (Week 3), with forward selection on the F test.
- All four features enter with F significance of 0.0002 or less; the next candidate enters only at 0.036.
- Cleaner diagnostics: all signs agree, residuals are closer to normal, fewer influential months.
- Better on past Novembers (7 months, so weak evidence on its own).
- Weak spots: the November effect rests on 18 Novembers in the sample; it uses 11 extra parameters; its backtest errors outside 2020–22 are borderline non-normal (p = 0.05); and it sits further from the Cleveland Fed nowcast.

## If the team picks Model B

`DECISIONS.md` describes Model A. Sections 4 to 6 (feature selection, multicollinearity, model size) would need rewriting for Model B. `COURSE_ALIGNMENT.md` applies to both.
