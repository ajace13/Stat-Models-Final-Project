# Predicting U.S. PCE Inflation: Predictor Rationale

[Course name / number] · [Your name(s)] · [Quarter, year]

This project asks which economic variables best predict **headline PCE inflation** (the monthly change in the PCE price index) and tests them in a pseudo-out-of-sample nowcasting backtest from 2018 to October 2026. This README explains **why each predictor was included**, with peer-reviewed support, and documents the design choices, results and limitations.

> **Credit.** The selection and backtest code in `PCE_analysis_haley.ipynb` is adapted from the `PCE_analysis` notebook by **[original author]**. The notebook adapts the data inputs and series-specific configuration of the original pipeline. The uploaded notebook does not contain the referenced change log; the original notebook was not supplied for comparison. [Add the original's license or permission note here.]

---

## 1. Repository contents

| File | What it is |
|---|---|
| `PCE_analysis_haley.ipynb` | Original `PCE_analysis` pipeline run on our theory-based predictor set: forward/backward selection on 2007–2017, expanding-window backtest 2018–2026 against naive benchmarks |
| `README.md` | This file |

[Edit this table to match what you upload.]

## 2. How to run

1. Install: `pip install pandas numpy statsmodels matplotlib requests`
2. Get a free FRED API key at <https://fred.stlouisfed.org/docs/api/api_key.html>.
3. Set it as an environment variable **before** launching Jupyter (never put it in a notebook or commit it): `export FRED_API_KEY="your_key"` (macOS/Linux) or `setx FRED_API_KEY "your_key"` (Windows).
4. Open the notebook and run all cells. Without a key it falls back to FRED's public CSV endpoint. Setting `DEMO = True` in the data cell runs on synthetic data to test that the notebook works (results are meaningless).

FRED data are revised, so rerunning later can change the numbers slightly.

## 3. The predictor set at a glance

The target is the monthly % change in the PCE price index (`PCEPI`). Candidates include economic drivers and timely price indicators. The BEA aggregates detailed PCE price indexes using a Fisher chain-weighted formula, drawing in part on CPI and PPI source data (BEA, n.d.). We avoid using contemporaneous PCE component indexes themselves; gasoline and lagged CPI shelter nevertheless measure prices closely related to the target. Their inclusion is motivated by prediction rather than causal identification.

| Predictor | FRED series | Transformation | Lag | PCE bucket | Notebook name |
|---|---|---|---|---|---|
| WTI crude oil | `DCOILWTICO` | monthly % change | 1 and 0 | Energy | `oil_wti_L1`, `wti_oil_L0` |
| Retail gasoline | `GASREGW` | monthly % change | 0 | Energy | `retail_gasoline_weekly_L0` |
| PPI farm products | `WPU01` | monthly % change | 1 | Food | `ppi_farm_products_L1` |
| Import prices | `IR` | monthly % change | 1 | Core goods | `import_px_all_L1` |
| Broad dollar index | `DTWEXBGS` | monthly % change | 1 and 0 | Core goods | `usd_index_L1`, `usd_broad_index_L0` |
| Average hourly earnings | `CES0500000003` | monthly % change | 1 | Core services | `ahe_private_L1` |
| CPI shelter | `CUSR0000SAH1` | monthly % change | 1 | Core services | `cpi_shelter_L1` |
| Unemployment gap (rate minus noncyclical rate) | `UNRATE`, `NROU` | monthly change | 1 | Core services / slack | `unemp_gap_d_L1` |
| 5-year breakeven inflation | `T5YIE` | level | 1 | Expectations | `breakeven_5y_L1` |
| M2 money stock | `M2SL` | monthly % change | 2 | Money | `m2_L2` |
| Financial conditions index | `NFCI` | level | 1 | Financial conditions | `nfci_L1` |
| Fed funds rate change | `FEDFUNDS` | monthly change | 1 | Policy | `fed_funds_chg_L1` |
| COVID dummy (Mar 2020 to Dec 2022) | built from dates | 0/1 | 0 | Control | `covid_2020_2022` |

Lag 1 means last month's value. M2 uses lag 2 because it is published with a delay. Daily and weekly series (oil, gasoline, dollar, breakevens, NFCI) are averaged within the month. Gasoline enters only at lag 0; oil and the dollar are candidates at both lag 0 and lag 1. The table contains 12 distinct economic predictors plus a COVID control. Counting both oil and dollar lags gives 14 candidate regressors; the COVID dummy and intercept are separate, giving 16 coefficients in the full-sample M4 fit. See Section 5.

## 4. Why each predictor is included

*Citations are listed in Section 8. The literature motivates the economic channels and choice of candidate variables; it does not establish the precise monthly transformations, lags or coefficients used here. Publication records, abstracts and selected accessible research texts underpin this summary; not every full-text result has been independently checked. Selection outcomes below have been checked against the uploaded notebook’s saved outputs, but the live FRED regressions have not been independently reproduced.*

**WTI crude oil (energy).** Energy produces many of the largest monthly swings in headline PCE, and crude sits upstream of gasoline and other fuels. Choi et al. (2018), using 72 economies from 1970 to 2015, find that a 10% rise in global oil inflation raises domestic inflation by about 0.4 percentage points on impact, with the effect fading within about two years. They also find that oil increases matter more than decreases and that the effect has shrunk over time, in part because of more credible monetary policy and reduced reliance on energy imports. Chen (2009), studying 19 industrialized countries, likewise finds a pass-through that varies over time and has declined. That decline is a caution for a sample starting in 2007, since one average coefficient may overstate the recent effect. These international estimates are not estimates of a monthly U.S. PCE regression coefficient. Oil enters at lag 1 and lag 0 as empirical specifications; timely daily observations also motivate its use in nowcasting (Knotek & Zaman, 2017).

**Retail gasoline (energy).** Retail gasoline prices provide a timely indicator of one important energy category in headline PCE. Knotek and Zaman (2017) develop a U.S. CPI and PCE inflation nowcasting model; the Cleveland Fed’s implementation uses weekly gasoline and daily oil prices (Federal Reserve Bank of Cleveland, n.d.). Gasoline enters at lag 0, using a completed reference month subject to actual release availability. In the reported 2007–2017 selection window its correlation with monthly PCE inflation is 0.82, the highest of any candidate, and it was the first predictor added by forward selection. Gasoline is not seasonally adjusted while PCE is, which is a limitation (Section 7).

**PPI farm products (food).** Farm products are the raw materials of retail food, so upstream price changes should eventually reach food prices. Leibtag (2009) uses BLS price indexes across stages of food production, along with energy and wage costs, to estimate how much of a commodity cost change passes through to retail prices, how that differs by food type, and how long it takes. Berck, Leibtag, Solis and Villas-Boas (2009) assess whether and how firms pass upstream cost increases through to final prices, documenting rigidity patterns that depend on the commodity's share in the final good. These studies motivate an upstream food-cost indicator, but do not establish that aggregate farm PPI predicts PCE at exactly one month. A single aggregate index and lag are therefore simplifying empirical choices. Food is also only one part of headline PCE, which dilutes any effect. It was not chosen by forward or backward selection.

**Import prices (core goods).** Import prices proxy external goods-price pressures. The BLS import price index excludes tariffs and import duties, although foreign suppliers may adjust prices in response to tariffs (BLS, n.d.). McCarthy (2007) estimates the effect of exchange rates and import prices on domestic producer and consumer prices in industrialized economies and finds that import prices have a stronger effect than exchange rates, with larger pass-through in countries that import more. Campa and Goldberg (2005), studying 23 OECD countries, find that import prices themselves respond only partially to exchange rates in the short run, so the import price index is a more direct measure of the cost shock than the currency alone. The `IR` index includes imported fuels, so it overlaps partly with the oil terms. It was chosen in every forward and backward selection run in which it was a candidate (6 of 6).

**Broad dollar index (core goods).** Dollar appreciation tends to reduce dollar-denominated import-price pressures, all else equal, so a negative coefficient is a theoretical hypothesis. Campa and Goldberg (2005) find partial pass-through in the short run, especially in manufacturing, and more complete pass-through over the long run for many goods. McCarthy (2007) finds that exchange rates have only a modest direct effect on domestic inflation. These findings motivate testing the dollar alongside import prices rather than assuming complete or immediate pass-through. They do not establish the magnitude, sign conditional on other regressors, or exact lag of the coefficient in this model. The index is also available daily, so it is included at lag 0 as well as lag 1. The same-month dollar was chosen in every selection run in which it was a candidate (4 of 4), with the expected negative sign.

**Average hourly earnings (core services).** Labor is the main input cost for services, so wage growth is the standard cost-push channel to prices. Hooper, Mishkin and Sufi (2020) find that evidence for a negative Phillips-curve slope weakened since the 1980s for prices but not for wages, so wages still respond to labor-market tightness. The key caution is Peneva and Rudd (2017), who find little evidence that independent movements in labor costs have materially affected price inflation in recent years, even for compensation measures where some pass-through remains. Average hourly earnings are a timely but imperfect proxy for labor costs: productivity, nonwage compensation and employment composition also matter. The literature motivates testing wages but does not promise a stable effect. Wages were not chosen by forward or backward selection, although they remain in the full 14-predictor model, where their coefficient is small and not significant.

**CPI shelter (core services).** Housing is a major services category, and gradual adjustment of rents motivates testing lagged shelter inflation. Genesove (2003) finds that 29% of U.S. rental units in his 1974–1981 sample experienced no annual nominal rent change, with greater rigidity among continuing tenants and in smaller buildings. Ambrose, Coulson and Yoshida (2023) construct a quality-adjusted marginal rent index from landlord net rental income that leads the official rent index by seven months in their analysis. These results suggest measured housing inflation can adjust slowly, but neither establishes that lagged CPI shelter predicts monthly headline PCE. Shelter was not selected in 2007–2017 but is reported significant in the full-sample fit (p = 0.004). Differences in sample size, controls or relationships could explain this; the result alone does not establish a stronger later-period effect.

**Unemployment gap (core services / slack).** The expectations-augmented Phillips curve motivates testing labor-market slack: unemployment below its equilibrium rate can place upward pressure on inflation. Stock and Watson (1999) find that Phillips-curve forecasts generally outperform forecasts based on several alternative indicators in their historical U.S. analysis. Hooper, Mishkin and Sufi (2020) find weaker recent national evidence for the price Phillips curve, but emphasize identification limitations and stronger regional evidence. This notebook uses the monthly change in the gap rather than its level, so the predictor measures changes in slack, not persistent tightness. Differencing is an empirical choice motivated by persistence; a negative coefficient is a hypothesis, not a direct implication of the conventional level-gap specification. The notebook converts the quarterly CBO noncyclical rate (NROU) to monthly frequency by forward-filling the quarterly observations before differencing. This does not establish that the historical CBO vintage was available at each prediction date. The variable was not selected, which does not establish that the Phillips curve is flat. A lagged level-gap specification would be a useful robustness test.

**5-year breakeven inflation (expectations).** Breakevens measure market-based inflation compensation and proxy medium-term inflation expectations, which may influence price and wage setting. The five-year CPI-linked annualized measure is not a direct forecast of monthly PCE inflation. They are used because they are available daily, unlike survey measures that arrive with a delay. Gürkaynak, Sack and Wright (2010) show how to compute inflation compensation from TIPS and nominal yields and provide evidence that it is not a pure measure of expectations because of inflation-risk and liquidity premiums. Ang, Bekaert and Wei (2007) find that surveys outperform other methods of forecasting inflation, while term-structure specifications perform relatively poorly. Their findings motivate comparing survey measures if release timing permits; breakevens are chosen here for their daily availability, not because surveys are necessarily unavailable or inferior. They enter as a level and were chosen in every selection run in which they were a candidate (4 of 4).

**M2 money stock (money).** The quantity theory links money growth to inflation over long horizons, and M2 is the broad aggregate in FRED. It enters with a two-month lag because it is published with a delay. Gertler and Hofmann (2018), using 46 economies, find that the link between money growth and inflation has weakened over time, especially in regimes with low inflation and liberalised financial systems. Stock and Watson (1999) find that money indexes gave marginal improvements in some samples but seriously worsened CPI inflation forecasts in the 1970s and early 1980s. M2 is therefore better thought of as a long-horizon theory variable than a strong monthly predictor. The two-month lag is a data-timing convention, not an estimated monetary transmission lag; historical release availability still needs verification. It was not chosen by forward or backward selection.

**Financial conditions index (financial conditions).** The expected sign is negative: tight financial conditions cool demand and prices. Brave and Butters (2012) show that the Chicago Fed's NFCI, in their historical specification using indicators of risk, credit and leverage, is a highly predictive and robust indicator of financial stress at horizons up to one year. That is evidence the index measures real stress, not that it predicts inflation. Gilchrist, Schoenle, Sim and Zakrajšek (2017) find that liquidity-constrained firms raised prices in 2008 while unconstrained firms cut them, so financial stress can push prices either way. The assumed negative sign is therefore less secure than it looks. It was not chosen by forward or backward selection.

**Fed funds rate change (policy).** This variable stands in for the stance of monetary policy, and its expected sign is left unspecified. Romer and Romer (2004) argue that the funds rate is influenced by forces other than monetary policy and that central banks adjust it in response to information about the future, so estimates using it are biased. After constructing a measure intended to isolate exogenous policy innovations, they find that policy has large, relatively rapid and statistically significant effects on output and inflation, stronger and quicker than with conventional indicators. The raw monthly change in the funds rate is therefore a noisy policy indicator, not an identified policy shock; a one-month lag is a modeling choice rather than an established transmission horizon. Stock and Watson (1999) also find that interest-rate variables fail to improve on Phillips-curve forecasts at the one-year horizon. It was not chosen by forward or backward selection.

**COVID dummy (control).** The pandemic generated unusually large macroeconomic observations that may influence coefficient estimates. Lenza and Primiceri (2022) discuss estimation and forecasting of vector autoregressions with exceptional pandemic observations, emphasizing the importance of accounting for elevated shock variance when forecasting. This motivates treating pandemic disruptions separately, but their method does not validate a binary mean-shift dummy. The March 2020–December 2022 window is an investigator-defined control. It can accommodate an average conditional shift, not the increase in volatility. The reported backtest fits the dummy in training but sets it to zero for prediction, avoiding use of the retrospectively defined regime endpoint in the prediction input; this also means predicted inflation during pandemic months does not incorporate the fitted dummy effect. The pandemic itself was known in real time, but its eventual duration was not. This convention is not equivalent to a fully real-time design.

## 5. Design decisions

- **Economic drivers and price indicators.** Candidates are organized by PCE bucket and cross-cutting channels. Direct contemporaneous PCE component indexes are excluded; related gasoline and CPI shelter indicators are retained for predictive information. CPI and PCE are distinct indexes with overlapping source data.
- **Lags are motivated by timing.** Most predictors enter at lag 1 and M2 at lag 2. These conventions aim to accommodate publication delays but do not establish historical availability; release dates and vintage data must be checked against an explicit prediction cutoff. PCE's own past values are not used as predictors, because the course scope treats autoregressive terms as a gray area; one clearly labelled model (M7) adds last month's PCE change for comparison.
- **Same-month market data.** Gasoline, oil and the dollar are observed daily or weekly, so a whole month is known almost as soon as it ends, well before PCE is published. They enter at lag 0, making the exercise a nowcast of the completed reference month before its PCE release, rather than a forecast made before that month begins. This is only valid once the month is observed; a forecast made mid-month would have only a month-to-date average, which the backtest does not test.
- **A short list.** With 131 months in the selection window, M4 has 14 regressors and an intercept (8.7 observations per estimated coefficient). The COVID dummy is excluded from selection because it is identically zero in that window. Limiting the candidate pool reduces estimation and selection complexity; no universal observations-per-parameter threshold establishes adequacy.
- **Limited lag set.** Most variables use one lag; oil and the dollar are exceptions. Additional lags increase parameter count and may introduce collinearity, which should be assessed empirically.

## 6. What the analysis found

*Reported from the original run on FRED data through October 2026. These values have not been independently reproduced; rerunning on updated data may change them. The saved notebook outputs confirm the model counts and reported results. The common sample contains 235 months, of which 131 are used for selection and 104 for backtesting.*

**What "selected" means here.** It always refers to the forward and backward selection step run on 2007–2017. It does not mean "in the final model" or "in a forecast": this notebook does not forecast a future month, and the reported full model (M4) retains its candidate regressors. "Not chosen" says only that a predictor did not earn a place in the selected sets.

- **Selected predictors.** Forward and backward selection applied to M4 on 2007–2017 agree exactly on four: same-month gasoline, import prices, the same-month dollar, and breakevens. Each was chosen in every selection run in which it was a candidate: import prices in 6 of 6, and the other three in 4 of 4. The four matrices (M1 to M4) contain different candidates, so there are 8 runs in total. Lagged oil and lagged dollar are each selected in both M1 runs but not in M4; six distinct terms are selected at least once.
- **Accuracy.** In the expanding-window backtest (2018 to October 2026), the four-predictor sets (M5, M6) score a mean absolute error of 0.104 percentage points of monthly PCE change, against 0.139 for last month's value and 0.140 for a 3-month average, about 25% lower. RMSE is 0.142 against 0.189 to 0.197.
- **Not chosen by any forward or backward run:** farm PPI, hourly earnings, shelter, unemployment gap, M2, NFCI, fed funds change and same-month oil. Shelter and same-month oil are reported significant in the full-sample fit. This does not establish a structural change or independent predictive value. By the notebook’s stated rule (lowest backtest error excluding COVID), M4 ranks first among the eligible primary models by MAE outside COVID (0.067 pp), excluding benchmarks and M7. Its overall MAE is 0.102 and RMSE is 0.160 pp. M7 has lower overall MAE (0.099), while M5/M6 have lower overall RMSE (0.142) than M4.
- **Selection agreement and collinearity.** The M4-selected sets have a maximum VIF of 2.22 on the selection sample, and forward and backward selection agree. Neither result establishes stability across time or data vintages.

## 7. Limitations

- **Lagged and same-month predictors.** Using lagged predictors may conflict with a "no time series" restriction, and same-month values require the month to be observed. [Confirm with your instructor.]
- **Optimistic "best model".** The notebook picks its best model by backtest score on the same months it is scored on, so that score is optimistic. The frozen four-predictor sets, selected using only pre-2018 observations, are the cleaner result for evaluating the selection procedure, subject to revised data and ex post pandemic handling. Section 5.2 of the notebook additionally reports a five-predictor model chosen using full-sample p-values (MAE 0.095); this is exploratory and suffers from feature-selection leakage. Its two-predictor alternative uses 2007–2017 p-values within the retrospectively chosen M4 and has MAE 0.140.
- **Seasonality.** Gasoline and some other series are not seasonally adjusted while PCE is. This was not corrected in the notebook.
- **One data vintage and missing observations.** Revised FRED data may incorporate information unavailable at historical prediction dates, so this is a pseudo-out-of-sample backtest rather than a verified real-time exercise. A real-time evaluation would require historical vintages (e.g., ALFRED), release calendars and a consistent prediction cutoff. The saved output drops November and December 2025 from every model and benchmark because lagged unemployment-gap changes, import-price changes and shelter-price changes are missing. The shared complete-case sample makes comparisons consistent but excludes months even for models that do not use the missing predictors.
- **Benchmark definition.** B0 is labeled an expanding mean, but the code includes a COVID dummy once training contains pandemic months and sets it to zero in prediction; it is then a fitted non-COVID intercept, not the unconditional historical mean. B1 and B2 use calendar-month lags from the PCE series.
- **Prediction cutoff.** The notebook indexes observations by reference month, not release date. Its training rule uses all prior reference months, so it cannot verify what was published by each historical prediction date. Weekly and daily averages for a still-incomplete current month must not be used as completed-month inputs.
- **Selection statistics.** Forward and backward selection p-values are optimistic because the same data choose and fit the model.
- **Regime changes.** The 2007 to 2026 sample spans the financial crisis, near-zero rates, COVID and the 2021–2023 inflation surge, and relationships may differ across them.
- **Inference.** Ordinary full-sample p-values do not establish predictive usefulness or causal effects; serial correlation and heteroskedasticity may also affect conventional standard errors.
- **Sources.** The literature cited here is evidence for including each variable, not proof it works in this sample, and several papers show weak or declining relationships.

## 8. References (peer-reviewed journal articles)

- Ambrose, B. W., Coulson, N. E., & Yoshida, J. (2023). Housing rents and inflation rates. *Journal of Money, Credit and Banking*, 55(4), 975–992. https://doi.org/10.1111/jmcb.12971
- Ang, A., Bekaert, G., & Wei, M. (2007). Do macro variables, asset markets, or surveys forecast inflation better? *Journal of Monetary Economics*, 54(4), 1163–1212.
- Berck, P., Leibtag, E., Solis, A., & Villas-Boas, S. (2009). Patterns of pass-through of commodity price shocks to retail prices. *American Journal of Agricultural Economics*, 91(5), 1456–1461.
- Brave, S., & Butters, R. A. (2012). Diagnosing the financial system: Financial conditions and financial stress. *International Journal of Central Banking*, 8(2), 191–239.
- Campa, J. M., & Goldberg, L. S. (2005). Exchange rate pass-through into import prices. *Review of Economics and Statistics*, 87(4), 679–690.
- Chen, S.-S. (2009). Oil price pass-through into inflation. *Energy Economics*, 31(1), 126–133.
- Choi, S., Furceri, D., Loungani, P., Mishra, S., & Poplawski-Ribeiro, M. (2018). Oil prices and inflation dynamics: Evidence from advanced and developing economies. *Journal of International Money and Finance*, 82, 71–96. https://doi.org/10.1016/j.jimonfin.2017.12.004
- Genesove, D. (2003). The nominal rigidity of apartment rents. *Review of Economics and Statistics*, 85(4), 844–853.
- Gertler, P., & Hofmann, B. (2018). Monetary facts revisited. *Journal of International Money and Finance*, 86, 154–170.
- Gilchrist, S., Schoenle, R., Sim, J., & Zakrajšek, E. (2017). Inflation dynamics during the financial crisis. *American Economic Review*, 107(3), 785–823.
- Gürkaynak, R. S., Sack, B., & Wright, J. H. (2010). The TIPS yield curve and inflation compensation. *American Economic Journal: Macroeconomics*, 2(1), 70–92.
- Hooper, P., Mishkin, F. S., & Sufi, A. (2020). Prospects for inflation in a high pressure economy: Is the Phillips curve dead or is it just hibernating? *Research in Economics*, 74(1), 26–62.
- Knotek, E. S., II, & Zaman, S. (2017). Nowcasting U.S. headline and core inflation. *Journal of Money, Credit and Banking*, 49(5), 931–968. https://doi.org/10.1111/jmcb.12401
- Leibtag, E. (2009). How much and how quick? Pass through of commodity and input cost changes to retail food prices. *American Journal of Agricultural Economics*, 91(5), 1462–1467.
- Lenza, M., & Primiceri, G. E. (2022). How to estimate a vector autoregression after March 2020. *Journal of Applied Econometrics*, 37(4), 688–699.
- McCarthy, J. (2007). Pass-through of exchange rates and import prices to domestic inflation in some industrialized economies. *Eastern Economic Journal*, 33(4), 511–537.
- Peneva, E. V., & Rudd, J. B. (2017). The passthrough of labor costs to price inflation. *Journal of Money, Credit and Banking*, 49(8), 1777–1802.
- Romer, C. D., & Romer, D. H. (2004). A new measure of monetary shocks: Derivation and implications. *American Economic Review*, 94(4), 1055–1084.
- Stock, J. H., & Watson, M. W. (1999). Forecasting inflation. *Journal of Monetary Economics*, 44(2), 293–335.

### Official data and methodology sources

- Bureau of Economic Analysis (BEA). (n.d.). [How are personal consumption expenditures (PCE) prices and quantities derived?](https://www.bea.gov/help/faq/521)
- Bureau of Labor Statistics (BLS). (n.d.). [Import/Export Price Indexes: Frequently asked questions](https://www.bls.gov/mxp/questions-and-answers.htm)
- Federal Reserve Bank of Cleveland. (n.d.). [Inflation nowcasting](https://www.clevelandfed.org/indicators-and-data/inflation-nowcasting)
- Congressional Budget Office. (n.d.). [Noncyclical rate of unemployment (NROU)](https://fred.stlouisfed.org/series/NROU), via FRED.

## 9. Data

All data come from the Federal Reserve Bank of St. Louis' FRED database (<https://fred.stlouisfed.org>), which republishes series from the BEA, BLS, EIA, the Federal Reserve Board, the Chicago Fed and other sources. Check FRED's terms of use before redistributing any downloaded data. This repository pulls data live and does not include data files.

## 10. Items to confirm before submission

- Reproduce the saved results using a dated data snapshot; the current notebook downloads live data without a fixed end date.
- Verify release timing and historical data vintages against a consistent early-next-month cutoff, including the availability of last month’s PCE for the benchmarks and M7.
- For an actual November 2026 nowcast, wait until the reference month is complete, construct a separate predictor row and predict before the PCE release. The uploaded notebook does not implement this final nowcast.
- Correct stale notebook comments (the selection window has 131 observations and 15 coefficients in M4, not approximately two observations per parameter; the full sample has 235 rather than 232 observations; fetched data start in 2005, not 1990).
- Confirm course restrictions on lagged predictors, fill in author/course details and resolve the original notebook’s attribution and license.
