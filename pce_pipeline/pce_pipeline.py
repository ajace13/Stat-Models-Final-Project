"""Headline PCE forecast pipeline: collect data -> build features -> select features -> backtest -> forecast.

Everything the pipeline pulls is listed in series_catalog.csv (one row per candidate predictor).
Only course regression models are used: OLS (general linear model) and a gamma GLM with log link as a check.

Timing convention. A forecast for month t is made in early month t+1, so:
  lag 0 = daily/weekly series and surveys whose month-t value is already known,
  lag 1 = monthly releases (CPI, PPI, import prices, jobs) whose latest value is for month t-1,
  lag 2 = releases that run a further month behind (JOLTS).
The "nowcast" information set is for a month whose own CPI/PPI are already published: every lag is
reduced by one (not below zero). It is used only to fill a month BEA has not released yet.
"""
from __future__ import annotations

import math
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

PIPELINE_DIR = Path(__file__).resolve().parent
CATALOG_PATH = PIPELINE_DIR / "series_catalog.csv"
EXTRA_CATALOG_PATH = PIPELINE_DIR / "series_catalog_extra.csv"  # candidates that were tested and not adopted
RAW_DIR = PIPELINE_DIR / "data" / "raw"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"  # public CSV endpoint, no API key needed

TARGET_SERIES = "PCEPI"
TARGET = "pce_mom"
COVID = "covid_2020_2022"
MONTH_PREFIX = "month_"  # calendar-month indicator columns (month_2 ... month_12; January is the reference category)
COVID_START, COVID_END = pd.Timestamp("2020-03-01"), pd.Timestamp("2022-12-01")
BACKTEST_START = pd.Timestamp("2018-01-01")
SEASONAL_TEST_END = pd.Timestamp("2017-12-01")  # seasonality of NSA series is tested on data before the backtest
SEASONAL_MIN_YEARS = 5
MAX_FEATURES = 20  # longest forward-selection path that is scored
MAX_PAIR_CORRELATION = 0.90  # two candidates above this are treated as duplicates
LECTURE_RULE = "forward, stop at p >= 0.05"  # the Week 3 forward-selection stopping rule (entry threshold 0.05)
MIN_CANDIDATE_COVERAGE = 0.97  # share of target months a candidate must cover to stay in the pool


# ----------------------------------------------------------------------------------------------------------------------
# 1. Collect
# ----------------------------------------------------------------------------------------------------------------------
def load_catalog(path: Path = CATALOG_PATH) -> pd.DataFrame:
    """Read a series catalog (default series_catalog.csv); one row per candidate predictor."""
    catalog = pd.read_csv(path)
    assert catalog["feature"].is_unique, f"feature names in {path.name} must be unique"
    return catalog


def download_series(series_id: str) -> pd.Series:
    """Download the full history of one FRED series (latest vintage). Missing values come back as NaN."""
    response = requests.get(FRED_CSV_URL, params={"id": series_id}, timeout=60)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text), na_values=".")
    frame.columns = ["date", series_id]
    return pd.Series(pd.to_numeric(frame[series_id], errors="coerce").to_numpy(), index=pd.to_datetime(frame["date"]).rename("date"), name=series_id)


def load_series(series_id: str, refresh: bool = True) -> tuple[pd.Series, str]:
    """One FRED series through the cache in data/raw/<ID>.csv, plus where it came from.

    refresh=True re-downloads; if the download fails the cached copy is used and the source string says so.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RAW_DIR / f"{series_id}.csv"
    source = "cache"
    if refresh or not cache_path.exists():
        try:
            download_series(series_id).to_csv(cache_path)
            source = "downloaded"
        except Exception as error:  # network problem: fall back to the cache if there is one
            if not cache_path.exists():
                raise RuntimeError(f"Could not download {series_id} and no cached copy exists") from error
            source = f"cache (download failed: {type(error).__name__})"
    return pd.read_csv(cache_path, index_col="date", parse_dates=True)[series_id], source


def collect(catalog: pd.DataFrame, refresh: bool = True) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Download the target and every catalog series, cache each to data/raw/<ID>.csv, and report coverage.

    refresh=True re-downloads everything; if a download fails the cached copy is used and flagged in the report.
    """
    raw, report = {}, []
    for series_id in [TARGET_SERIES] + sorted(set(catalog["series_id"])):
        series, source = load_series(series_id, refresh)
        raw[series_id] = series
        valid = series.dropna()
        report.append({"series_id": series_id, "source": source, "first_obs": valid.index.min().date(), "last_obs": valid.index.max().date(), "n_obs": len(valid)})
    return raw, pd.DataFrame(report).set_index("series_id")


# ----------------------------------------------------------------------------------------------------------------------
# 2. Build features
# ----------------------------------------------------------------------------------------------------------------------
def to_monthly(series: pd.Series) -> pd.Series:
    """Average daily/weekly observations within each calendar month; monthly series pass through unchanged."""
    return series.dropna().resample("MS").mean()


def pct_change(levels: pd.Series) -> pd.Series:
    """Month-over-month % change. A missing month (e.g. October 2025 CPI) makes two changes missing."""
    return 100 * (levels / levels.shift(1) - 1)


def remove_calendar_month_mean(changes: pd.Series, min_years: int = SEASONAL_MIN_YEARS) -> pd.Series:
    """Subtract the average change for the same calendar month over earlier years only (no look-ahead)."""
    earlier_mean = changes.groupby(changes.index.month).transform(lambda column: column.expanding(min_periods=min_years).mean().shift(1))
    return changes - earlier_mean


def calendar_month_p_value(changes: pd.Series) -> float:
    """p-value of the F-test that all calendar-month dummies are zero (small = seasonal)."""
    sample = changes.dropna()
    dummies = pd.get_dummies(sample.index.month, drop_first=True, dtype=float).set_index(sample.index)
    return float(sm.OLS(sample, sm.add_constant(dummies)).fit().f_pvalue)


def build_features(catalog: pd.DataFrame, raw: dict[str, pd.Series], sample_start: pd.Timestamp, seasonal_adjust: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Transform every catalog series to a monthly predictor at lag 0 (lags are applied later).

    NSA % change series are seasonally adjusted only if they test seasonal (p < 0.01) and the adjustment removes it (p > 0.05).
    With seasonal_adjust=False nothing is adjusted (use this when calendar month is a categorical predictor in the model,
    which handles the seasonality of every predictor inside the regression). The seasonal test is logged either way.
    Returns the unlagged feature table and a log of the seasonal decisions.
    """
    features, seasonal_log = {}, []
    test_window = slice(sample_start, SEASONAL_TEST_END)
    for row in catalog.itertuples():
        monthly = to_monthly(raw[row.series_id]).asfreq("MS")
        if row.transform == "pct":
            values = pct_change(monthly)
        elif row.transform == "diff":
            values = monthly.diff()
        elif row.transform == "level":
            values = monthly
        else:
            raise ValueError(f"Unknown transform {row.transform!r} for {row.feature}")
        if row.nsa == 1 and row.transform == "pct":
            adjusted = remove_calendar_month_mean(values)
            raw_p, adjusted_p = calendar_month_p_value(values.loc[test_window]), calendar_month_p_value(adjusted.loc[test_window])
            use_adjusted = seasonal_adjust and raw_p < 0.01 and adjusted_p > 0.05
            seasonal_log.append({"feature": row.feature, "raw_p": raw_p, "adjusted_p": adjusted_p, "seasonally_adjusted": use_adjusted})
            values = adjusted if use_adjusted else values
        features[row.feature] = values
    return pd.DataFrame(features), pd.DataFrame(seasonal_log).set_index("feature")


ENERGY_SPENDING_SERIES, TOTAL_SPENDING_SERIES = "DNRGRC1M027SBEA", "PCE"  # nominal PCE: energy goods and services, total


def gasoline_times_energy_share(features: pd.DataFrame, refresh: bool = True) -> tuple[pd.Series, dict]:
    """Engineered candidate: gasoline's % change x energy's share of consumer spending in the previous month.

    Headline PCE is a spending-weighted average, so a given move in gasoline matters more when energy is a larger share of
    spending (the share ranged from about 3% to 7% since 2007). The previous month's share is used because the forecast
    month's spending is not published yet. Scaled by 100 so the coefficient is near the plain gasoline one divided by the
    average share. Returns the series and a catalog row for it (lag 0, like gasoline itself).
    """
    energy, total = (to_monthly(load_series(series_id, refresh)[0]) for series_id in (ENERGY_SPENDING_SERIES, TOTAL_SPENDING_SERIES))
    share = (energy / total).asfreq("MS").reindex(features.index).shift(1)
    values = (features["retail_gasoline"] * share * 100).rename("gasoline_x_energy_share")
    row = {"feature": values.name, "series_id": "GASREGW", "group": "energy", "transform": "level", "lag": 0, "nsa": 0,
           "description": "Retail gasoline % change x energy share of consumer spending in the previous month"}
    return values, row


def build_model_table(catalog: pd.DataFrame, features: pd.DataFrame, target: pd.Series, info_set: str, sample_start: pd.Timestamp, end_month: pd.Timestamp, calendar_month: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Lag every feature for the given information set and line it up with the target.

    info_set = "forecast": catalog lags. info_set = "nowcast": every lag reduced by one, not below zero.
    Rows run from sample_start to end_month (the month being predicted; its target is NaN).
    Candidates that do not cover the sample or have no value for end_month are dropped and logged.
    calendar_month=True adds 11 indicator columns (month_2 ... month_12): calendar month as a categorical predictor
    with January as the reference category. They are forced into every fit, see forced_columns().
    """
    assert info_set in ("forecast", "nowcast")
    index = pd.date_range(sample_start, end_month, freq="MS")
    columns, log = {}, []
    for row in catalog.itertuples():
        lag = row.lag if info_set == "forecast" else max(row.lag - 1, 0)
        columns[f"{row.feature}_L{lag}"] = features[row.feature].shift(lag).reindex(index)
    table = pd.DataFrame(columns)
    target_months = target.reindex(index).notna()
    coverage = table.loc[target_months].notna().mean()
    available_at_end = table.loc[end_month].notna()
    for column in table.columns:
        reason = None
        if coverage[column] < MIN_CANDIDATE_COVERAGE:
            reason = f"covers only {100 * coverage[column]:.0f}% of the sample"
        elif not available_at_end[column]:
            reason = f"no value yet for {end_month:%Y-%m}"
        if reason:
            log.append({"candidate": column, "dropped_because": reason})
    kept = [column for column in table.columns if column not in {entry["candidate"] for entry in log}]
    table = table[kept]
    if calendar_month:
        for number in range(2, 13):
            table[f"{MONTH_PREFIX}{number}"] = (index.month == number).astype(float)
    table.insert(0, COVID, ((index >= COVID_START) & (index <= COVID_END)).astype(float))
    table.insert(0, TARGET, target.reindex(index))
    complete = table.drop(columns=TARGET).notna().all(axis=1)
    table = table.loc[complete]
    table.index.name = "month"
    return table, pd.DataFrame(log, columns=["candidate", "dropped_because"])


# ----------------------------------------------------------------------------------------------------------------------
# 3. Select
# ----------------------------------------------------------------------------------------------------------------------
def month_columns(frame: pd.DataFrame) -> list[str]:
    """Calendar-month indicator columns, present only when the table was built with calendar_month=True."""
    return [column for column in frame.columns if column.startswith(MONTH_PREFIX)]


def forced_columns(frame: pd.DataFrame) -> list[str]:
    """Columns that are in every fit and never up for selection: the COVID indicator once the window contains COVID
    months, and the calendar-month indicators when the table carries them (calendar month as a categorical predictor)."""
    return ([COVID] if frame[COVID].any() else []) + month_columns(frame)


def fit_ols(frame: pd.DataFrame, predictors: list[str]):
    """OLS of the target on an intercept plus the given columns."""
    design = pd.DataFrame({"const": 1.0}, index=frame.index).join(frame[predictors])
    return sm.OLS(frame[TARGET], design).fit()


def _r_squared(y: np.ndarray, design: np.ndarray) -> float:
    """R² of a least-squares fit (numpy, used where thousands of fits are needed)."""
    residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return 1 - residual @ residual / ((y - y.mean()) @ (y - y.mean()))


def screen_candidates(train: pd.DataFrame, candidates: list[str], max_correlation: float = MAX_PAIR_CORRELATION) -> tuple[list[str], pd.DataFrame]:
    """Drop near-duplicate candidates: of any pair with |corr| above the limit, keep the one more correlated with the target."""
    strength = train[candidates].corrwith(train[TARGET]).abs().sort_values(ascending=False)
    pair_correlation = train[candidates].corr().abs()
    kept, dropped = [], []
    for column in strength.index:
        duplicate_of = next((other for other in kept if pair_correlation.at[column, other] > max_correlation), None)
        if duplicate_of is None:
            kept.append(column)
        else:
            dropped.append({"candidate": column, "duplicate_of": duplicate_of, "pair_corr": pair_correlation.at[column, duplicate_of]})
    return kept, pd.DataFrame(dropped, columns=["candidate", "duplicate_of", "pair_corr"])


def forward_path(train: pd.DataFrame, candidates: list[str], max_features: int = MAX_FEATURES) -> pd.DataFrame:
    """Forward selection: each step adds the candidate with the largest partial F (smallest p-value to enter).

    The path is run to max_features without a stopping rule, so the size can be chosen afterwards by the backtest.
    The COVID dummy is forced into every fit once the training window contains COVID months.
    """
    forced = forced_columns(train)
    y = train[TARGET].to_numpy()
    base = np.column_stack([np.ones(len(train))] + [train[column].to_numpy() for column in forced])
    selected, remaining, steps = [], list(candidates), []
    while remaining and len(selected) < max_features:
        current = np.column_stack([base] + [train[column].to_numpy() for column in selected]) if selected else base
        gains = {column: _r_squared(y, np.column_stack([current, train[column].to_numpy()])) for column in remaining}
        best = max(gains, key=gains.get)
        selected.append(best)
        remaining.remove(best)
        model = fit_ols(train, forced + selected)
        steps.append({"step": len(selected), "added": best, "p_to_enter": model.pvalues[best], "r2": model.rsquared, "adj_r2": model.rsquared_adj, "aic": model.aic, "bic": model.bic})
    return pd.DataFrame(steps).set_index("step")


def backward_elimination(train: pd.DataFrame, candidates: list[str], keep: int) -> list[str]:
    """Backward elimination: start from every candidate, drop the largest p-value each step until `keep` remain."""
    forced = forced_columns(train)
    selected = list(candidates)
    while len(selected) > keep:
        p_values = fit_ols(train, forced + selected).pvalues[selected]
        selected.remove(p_values.fillna(1.0).idxmax())
    return selected


def select_ordered(train: pd.DataFrame, candidates: list[str], max_features: int = MAX_FEATURES) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Screen duplicates, then forward-select. Returns the ordered predictors, the selection path and the duplicate log."""
    screened, duplicates = screen_candidates(train, candidates)
    path = forward_path(train, screened, max_features)
    return path["added"].tolist(), path, duplicates


# ----------------------------------------------------------------------------------------------------------------------
# 4. Backtest
# ----------------------------------------------------------------------------------------------------------------------
def predict_month(table: pd.DataFrame, predictors: list[str], month: pd.Timestamp, family: str = "ols") -> float:
    """Fit on every month before `month` and predict it.

    The COVID dummy is in the fit once the window has COVID months but is set to 0 for the prediction,
    because nobody knew in real time that a month would later be labelled a COVID month.
    family="gamma" fits a gamma GLM with log link to the gross ratio 1 + m/100 (always positive).
    """
    train = table.loc[(table.index < month) & table[TARGET].notna()]
    columns = list(predictors) + forced_columns(train)
    design = pd.DataFrame({"const": 1.0}, index=train.index).join(train[columns])
    new_row = pd.DataFrame({"const": 1.0}, index=[month]).join(table.loc[[month], columns])
    if COVID in columns:
        new_row[COVID] = 0.0
    if family == "ols":
        return float(sm.OLS(train[TARGET], design).fit().predict(new_row).iloc[0])
    if family == "gamma":
        model = sm.GLM(1 + train[TARGET] / 100, design, family=sm.families.Gamma(link=sm.families.links.Log())).fit()
        return float(100 * (model.predict(new_row).iloc[0] - 1))
    raise ValueError(f"Unknown family {family!r}")


def nested_backtest(table: pd.DataFrame, candidates: list[str], start: pd.Timestamp = BACKTEST_START, max_features: int = MAX_FEATURES) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Expanding-window backtest with feature selection inside the loop.

    At the first backtest month of each year the whole selection (duplicate screen + forward path) is re-run on earlier
    months only. Each month is then predicted with the top 1, 2, ..., max_features of that year's path, coefficients refit
    every month. So the score for "top k" is what choosing k features this way would have delivered in real time.
    Returns forecasts (rows = months, columns = k) and each year's forward-selection path.
    """
    scored = table.loc[table[TARGET].notna()]
    forecasts, path_by_year = {}, {}
    for month in scored.index[scored.index >= start]:
        if month.year not in path_by_year:
            path_by_year[month.year] = select_ordered(scored.loc[scored.index < month], candidates, max_features)[1]
        ordered = path_by_year[month.year]["added"].tolist()
        forecasts[month] = {k: predict_month(scored, ordered[:k], month) for k in range(1, len(ordered) + 1)}
    return pd.DataFrame(forecasts).T, path_by_year


def fixed_set_backtest(table: pd.DataFrame, predictors: list[str], start: pd.Timestamp = BACKTEST_START) -> pd.Series:
    """Expanding-window backtest of one fixed feature set: coefficients are refit every month, the features never change.

    Use it for sets chosen on economics beforehand. A set picked after looking at the data is not penalised for that
    choice here, so compare such a set with the nested backtest (selection inside the loop), not with this.
    """
    scored = table.loc[table[TARGET].notna()]
    return pd.Series({month: predict_month(scored, predictors, month) for month in scored.index[scored.index >= start]})


def candidate_groups(catalog: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """Catalog driver group of each candidate column (column names are <feature>_L<lag>)."""
    group = catalog.set_index("feature")["group"]
    return pd.Series({column: group[column.rsplit("_L", 1)[0]] for column in candidates})


def benchmark_forecasts(target: pd.Series, months: pd.DatetimeIndex) -> pd.DataFrame:
    """Naive benchmarks that need no model: last month's change, the 3-month average, and the expanding mean since 2007."""
    return pd.DataFrame({
        "last month": target.shift(1),
        "3-month average": target.shift(1).rolling(3).mean(),
        "expanding mean": target.loc["2007-01-01":].expanding().mean().shift(1),
    }).reindex(months)


def score(actual: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """MAE and RMSE in percentage points: all months, outside the COVID window, and Novembers only; plus bias outside COVID."""
    errors = forecasts.sub(actual, axis=0).dropna(how="all")
    outside_covid = (errors.index < COVID_START) | (errors.index > COVID_END)
    november = errors.index.month == 11
    return pd.DataFrame({
        "mae": errors.abs().mean(), "rmse": np.sqrt((errors ** 2).mean()),
        "mae_ex_covid": errors[outside_covid].abs().mean(), "rmse_ex_covid": np.sqrt((errors[outside_covid] ** 2).mean()),
        "bias_ex_covid": errors[outside_covid].mean(),
        "mae_november": errors[november].abs().mean(),
    })


def choose_size(size_scores: pd.DataFrame, tolerance: float = 0.002, metric: str = "mae") -> int:
    """Smallest number of features whose backtest score is within `tolerance` pp of the best. Ties go to the simpler model."""
    return int(size_scores.index[size_scores[metric] <= size_scores[metric].min() + tolerance].min())


# ----------------------------------------------------------------------------------------------------------------------
# 5. Explain and forecast
# ----------------------------------------------------------------------------------------------------------------------
def shapley_r2(frame: pd.DataFrame, predictors: list[str]) -> pd.Series:
    """Exact Shapley decomposition of R² over the predictors (intercept and COVID dummy are in every fit)."""
    y = frame[TARGET].to_numpy()
    base = np.column_stack([np.ones(len(frame))] + [frame[column].to_numpy() for column in forced_columns(frame)])
    columns = [frame[column].to_numpy() for column in predictors]
    k = len(predictors)
    r2 = np.array([_r_squared(y, np.column_stack([base] + [columns[i] for i in range(k) if mask >> i & 1])) for mask in range(2 ** k)])
    weight = [math.factorial(size) * math.factorial(k - size - 1) / math.factorial(k) for size in range(k)]
    return pd.Series({
        name: sum(weight[bin(mask).count("1")] * (r2[mask | (1 << i)] - r2[mask]) for mask in range(2 ** k) if not mask & (1 << i))
        for i, name in enumerate(predictors)
    })


def coefficient_table(frame: pd.DataFrame, predictors: list[str], catalog: pd.DataFrame) -> pd.DataFrame:
    """Full-sample OLS coefficients with p-values, VIF, Shapley share of R² and the catalog group of each predictor."""
    model = fit_ols(frame, predictors + forced_columns(frame))
    design = pd.DataFrame({"const": 1.0}, index=frame.index).join(frame[predictors]).to_numpy()
    shapley = shapley_r2(frame, predictors)
    group = catalog.set_index("feature")["group"]
    table = pd.DataFrame({
        "group": [group[column.rsplit("_L", 1)[0]] for column in predictors],
        "coef": model.params[predictors], "p_value": model.pvalues[predictors],
        "vif": [variance_inflation_factor(design, position + 1) for position in range(len(predictors))],
        "shapley_share_pct": 100 * shapley / shapley.sum(),
    }, index=predictors)
    table.attrs.update(n=int(model.nobs), r2=model.rsquared, adj_r2=model.rsquared_adj, bic=model.bic)
    return table


def chained_yoy(start_level: float, monthly_changes: list[float], base_level: float) -> float:
    """YoY % after chaining monthly % changes onto start_level, relative to the level 12 months before the end month."""
    return 100 * (start_level * float(np.prod([1 + change / 100 for change in monthly_changes])) / base_level - 1)


def interval(values: np.ndarray, coverage: float) -> tuple[float, float]:
    """Central interval of simulated outcomes."""
    tail = (1 - coverage) / 2
    return float(np.quantile(values, tail)), float(np.quantile(values, 1 - tail))


# ----------------------------------------------------------------------------------------------------------------------
# 6. One call per information set
# ----------------------------------------------------------------------------------------------------------------------
def run_information_set(catalog: pd.DataFrame, features: pd.DataFrame, target: pd.Series, info_set: str, sample_start: pd.Timestamp, end_month: pd.Timestamp, n_features: int | None = None, size_rule: str = "backtest", calendar_month: bool = False, entry_threshold: float = 0.05) -> dict:
    """Build the model table for `end_month`, backtest every model size with selection inside the loop,
    pick the size, and select the final features on all available data.

    size_rule "backtest" takes the size with the best out-of-sample error; "lecture" stops the forward selection at the
    lecture entry threshold (first candidate whose F significance is `entry_threshold` or more). n_features overrides both.
    calendar_month=True puts calendar month into every model as a categorical predictor (see build_model_table)."""
    if size_rule not in ("backtest", "lecture"):
        raise ValueError(f"size_rule must be 'backtest' or 'lecture', got {size_rule!r}")
    table, unavailable = build_model_table(catalog, features, target, info_set, sample_start, end_month, calendar_month)
    candidates = [column for column in table.columns if column not in (TARGET, COVID) and not column.startswith(MONTH_PREFIX)]
    forecasts, path_by_year = nested_backtest(table, candidates)
    chosen_by_year = {year: year_path["added"].tolist() for year, year_path in path_by_year.items()}
    actual = table.loc[forecasts.index, TARGET]
    size_scores = score(actual, forecasts)
    size_scores.index.name = "n_features"
    backtest_choice = choose_size(size_scores)
    train = table.loc[table[TARGET].notna()]
    ordered, path, duplicates = select_ordered(train, candidates)
    lecture_choice = lecture_rule_size(path, entry_threshold)
    size = n_features or (lecture_choice if size_rule == "lecture" else backtest_choice)
    path["years_in_top_14"] = [sum(feature in chosen[:14] for chosen in chosen_by_year.values()) for feature in path["added"]]
    return {
        "info_set": info_set, "end_month": end_month, "table": table, "train": train, "candidates": candidates, "unavailable": unavailable,
        "forecasts": forecasts, "actual": actual, "chosen_by_year": chosen_by_year, "path_by_year": path_by_year, "size_scores": size_scores,
        "backtest_choice": backtest_choice, "lecture_choice": lecture_choice, "size_rule": size_rule, "size": size, "ordered": ordered, "path": path, "duplicates": duplicates,
        "final_features": ordered[:size],
    }


def backtest_residuals(result: dict, size: int | None = None) -> np.ndarray:
    """actual - forecast for backtest months outside the COVID window, for the given model size."""
    residuals = (result["actual"] - result["forecasts"][size or result["size"]]).dropna()
    return residuals[(residuals.index < COVID_START) | (residuals.index > COVID_END)].to_numpy()


# ----------------------------------------------------------------------------------------------------------------------
# 7. Evidence for the statistical decisions (metric, selection rule, model size)
# ----------------------------------------------------------------------------------------------------------------------
def lecture_rule_size(path: pd.DataFrame, entry_threshold: float = 0.05) -> int:
    """Week 3 forward-selection stopping rule: number of steps before the first F significance at or above the threshold."""
    passes = (path["p_to_enter"] < entry_threshold).to_numpy()
    return int(len(passes) if passes.all() else passes.argmin())


def in_sample_rule_sizes(path: pd.DataFrame, alpha: float = 0.05) -> dict[str, int]:
    """Model size each in-sample stopping rule would pick from a forward-selection path."""
    passes = (path["p_to_enter"] < alpha).to_numpy()
    return {
        f"forward, stop at p >= {alpha}": int(len(passes) if passes.all() else passes.argmin()),
        "forward, minimum BIC": int(path["bic"].idxmin()),
        "forward, minimum AIC": int(path["aic"].idxmin()),
        "forward, maximum adjusted R2": int(path["adj_r2"].idxmax()),
    }


def backward_to_significance(train: pd.DataFrame, candidates: list[str], alpha: float = 0.05) -> list[str]:
    """Backward elimination with the textbook stopping rule: drop the largest p-value until every one is below alpha."""
    forced = forced_columns(train)
    selected = list(candidates)
    while selected:
        p_values = fit_ols(train, forced + selected).pvalues[selected].fillna(1.0)
        if p_values.max() < alpha:
            break
        selected.remove(p_values.idxmax())
    return selected


def selection_rule_backtest(result: dict, first_adaptive_year: int = 2021) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backtest competing ways of deciding the feature set, each applied in real time (re-run at the start of every year).

    In-sample rules read the size off that year's forward path. "Backward" runs backward elimination on that year's
    training data. "Backtest-chosen size, adaptive" picks the size from the backtest MAE of earlier years only, so it never
    sees the months it is scored on (it needs a few years of history, so it starts in `first_adaptive_year`).
    Returns forecasts (one column per rule) and the number of features each rule used in each year.
    """
    forecasts, scored = result["forecasts"], result["train"]
    rule_forecasts, rule_sizes = {}, {}
    for year, year_path in result["path_by_year"].items():
        months = forecasts.index[forecasts.index.year == year]
        sizes = in_sample_rule_sizes(year_path)
        sizes[f"fixed size {result['size']} (chosen on the whole backtest)"] = result["size"]
        if year >= first_adaptive_year:
            earlier = forecasts.index < pd.Timestamp(year=year, month=1, day=1)
            sizes["backtest-chosen size, adaptive (earlier years only)"] = choose_size(score(result["actual"][earlier], forecasts[earlier]))
        for rule, size in sizes.items():
            rule_sizes.setdefault(rule, {})[year] = size
            # A rule that selects nothing falls back to the intercept-only forecast (the training mean).
            for month in months:
                value = forecasts.at[month, size] if size >= 1 else predict_month(scored, [], month)
                rule_forecasts.setdefault(rule, {})[month] = value
        train = scored.loc[scored.index < months[0]]
        screened, _ = screen_candidates(train, result["candidates"])
        backward_set = backward_to_significance(train, screened)
        rule_sizes.setdefault("backward, drop until all p < 0.05", {})[year] = len(backward_set)
        for month in months:
            rule_forecasts.setdefault("backward, drop until all p < 0.05", {})[month] = predict_month(scored, backward_set, month)
    return pd.DataFrame(rule_forecasts), pd.DataFrame(rule_sizes)


def out_of_sample_r2(actual: pd.Series, forecasts: pd.DataFrame, benchmark: pd.Series) -> pd.Series:
    """1 - SSE(model) / SSE(benchmark) on the same months. Above 0 beats the benchmark; 1 is perfect."""
    months = forecasts.dropna(how="all").index
    benchmark_sse = ((benchmark[months] - actual[months]) ** 2).sum()
    return 1 - forecasts.loc[months].sub(actual[months], axis=0).pow(2).sum() / benchmark_sse


def compare_forecasts(actual: pd.Series, forecast_a: pd.Series, forecast_b: pd.Series) -> dict:
    """Paired t-test on the monthly difference in absolute error (a minus b), on months both forecasts cover.

    A negative mean difference means forecast a is more accurate. The test is an OLS regression of the difference on an
    intercept. `lag1_autocorr` near zero supports treating the months as independent.
    """
    difference = ((forecast_a - actual).abs() - (forecast_b - actual).abs()).dropna()
    fit = sm.OLS(difference, np.ones(len(difference))).fit()
    return {
        "n_months": len(difference), "mean_abs_error_diff_pp": float(difference.mean()), "t_stat": float(fit.tvalues.iloc[0]),
        "p_value": float(fit.pvalues.iloc[0]), "share_of_months_a_better": float((difference < 0).mean()),
        "lag1_autocorr": float(difference.autocorr(1)),
    }


def error_distribution(errors: pd.Series) -> dict:
    """Shape of a set of forecast errors: how heavy the tails are and how much a few months dominate the squared error."""
    from scipy import stats

    errors = errors.dropna()
    squared = (errors ** 2).sort_values(ascending=False)
    return {
        "n": len(errors), "mean": float(errors.mean()), "std": float(errors.std()), "skew": float(stats.skew(errors)),
        "excess_kurtosis": float(stats.kurtosis(errors)), "shapiro_wilks_p": float(stats.shapiro(errors).pvalue),
        "share_of_squared_error_in_worst_5_months_pct": float(100 * squared.iloc[:5].sum() / squared.sum()),
        "share_of_abs_error_in_worst_5_months_pct": float(100 * errors.abs().sort_values(ascending=False).iloc[:5].sum() / errors.abs().sum()),
    }


def collinearity_summary(frame: pd.DataFrame, predictors: list[str]) -> dict:
    """How collinear a set of predictors is: aliased columns, VIFs and the condition number of the standardized design.

    VIF_j = 1 / (1 - R²_j), where R²_j comes from regressing predictor j on the others; above 5 is a common warning level
    and above 10 a serious one. The condition number is the ratio of the largest to the smallest singular value of the
    standardized predictors; above about 30 signals strong collinearity.
    """
    design = np.column_stack([np.ones(len(frame)), frame[predictors].to_numpy()])
    vif = pd.Series([variance_inflation_factor(design, position + 1) for position in range(len(predictors))], index=predictors)
    standardized = ((frame[predictors] - frame[predictors].mean()) / frame[predictors].std()).to_numpy()
    singular_values = np.linalg.svd(standardized, compute_uv=False)
    pair_correlation = frame[predictors].corr().abs().where(np.triu(np.ones((len(predictors),) * 2, dtype=bool), k=1))
    return {
        "n_predictors": len(predictors), "aliased_columns": int(design.shape[1] - np.linalg.matrix_rank(design)),
        "max_vif": float(vif.max()), "median_vif": float(vif.median()), "n_vif_above_5": int((vif > 5).sum()), "n_vif_above_10": int((vif > 10).sum()),
        "condition_number": float(singular_values.max() / singular_values.min()), "max_pair_corr": float(pair_correlation.max().max()),
        "worst_vif_predictor": vif.idxmax(),
    }


# ----------------------------------------------------------------------------------------------------------------------
# 7. Checks that use only tools from the lectures
# ----------------------------------------------------------------------------------------------------------------------
def sweep_aliased(frame: pd.DataFrame, predictors: list[str], tolerance: float = 1e-7) -> list[str]:
    """Week 1: SWEEP the cross-product matrix X'X column by column and return the predictors flagged as aliased.

    A column is aliased (linearly dependent on the columns swept before it) when its pivot has shrunk to less than
    `tolerance` times its original diagonal value. Same rule as SWEEPOperator in the course's Regression.py.
    """
    design = np.column_stack([np.ones(len(frame)), frame[predictors].to_numpy(dtype=float)])
    matrix = design.T @ design
    original_diagonal = np.diag(matrix).copy()
    aliased = []
    for k in range(matrix.shape[0]):
        pivot = matrix[k, k]
        if abs(pivot) < tolerance * abs(original_diagonal[k]):
            aliased.append(k)
            continue
        swept = matrix - np.outer(matrix[:, k], matrix[k, :]) / pivot
        swept[:, k] = matrix[:, k] / abs(pivot)
        swept[k, :] = swept[:, k]
        swept[k, k] = -1.0 / pivot
        matrix = swept
    return [(["Intercept"] + predictors)[k] for k in aliased]


def normality_checks(values: pd.Series) -> dict:
    """Week 2: the four normality measures from the Box-Cox slides, applied to a set of residuals or forecast errors.

    Pearson correlation between observed and normal quantiles (ideal 1), mean absolute distance between them in
    standard-deviation units (ideal 0), Shapiro-Wilks (a small p-value rejects normality) and Anderson-Darling
    (a statistic above the 5% critical value rejects normality).
    """
    from scipy import stats

    values = np.sort(pd.Series(values).dropna().to_numpy(dtype=float))
    spread = values.std(ddof=1)
    normal_quantiles = stats.norm.ppf((np.arange(1, len(values) + 1) - 0.5) / len(values), loc=values.mean(), scale=spread)
    shapiro, anderson = stats.shapiro(values), stats.anderson(values, dist="norm")
    return {
        "n": len(values), "qq_pearson_correlation": float(np.corrcoef(values, normal_quantiles)[0, 1]),
        "qq_mean_absolute_distance": float(np.mean(np.abs(values - normal_quantiles)) / spread),
        "shapiro_wilks_statistic": float(shapiro.statistic), "shapiro_wilks_p": float(shapiro.pvalue),
        "anderson_darling_statistic": float(anderson.statistic), "anderson_darling_5pct_critical": float(anderson.critical_values[2]),
    }


def influence_table(frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    """Week 3: leverage and the four residuals for every training month of an OLS fit.

    leverage = diagonal of the hat matrix X (X'X)^-1 X'; standardized = residual / sqrt(s^2 (1 - h));
    deleted = residual / (1 - h), the error when the month is predicted by a model fitted without it;
    studentized = deleted residual in units of its own standard error (variance estimated without the month).
    """
    model = fit_ols(frame, predictors)
    influence = model.get_influence()
    leverage = influence.hat_matrix_diag
    table = pd.DataFrame({
        "actual": frame[TARGET], "predicted": model.fittedvalues, "leverage": leverage, "residual": model.resid,
        "standardized": influence.resid_studentized_internal, "deleted": model.resid / (1 - leverage), "studentized": influence.resid_studentized_external,
    }, index=frame.index)
    table.attrs["mean_leverage"] = (int(model.df_model) + 1) / int(model.nobs)
    return table


def coefficient_signs(frame: pd.DataFrame, predictors: list[str]) -> pd.DataFrame:
    """Week 3: does each coefficient have the same sign as the predictor's own Pearson correlation with the target?

    A mismatch means the predictor's effect is only visible after holding the other predictors fixed, which is what the
    lecture's mortgage example asks us to explain.
    """
    forced = forced_columns(frame)
    model = fit_ols(frame, forced + predictors)
    table = pd.DataFrame({
        "coef": model.params[predictors], "t_significance": model.pvalues[predictors], "correlation_with_target": frame[predictors].corrwith(frame[TARGET]),
    })
    table["same_sign"] = np.sign(table["coef"]) == np.sign(table["correlation_with_target"])
    return table


# ----------------------------------------------------------------------------------------------------------------------
# 8. Other lecture methods
# ----------------------------------------------------------------------------------------------------------------------
def nested_f_test(frame: pd.DataFrame, base: list[str], extra: list[str]) -> dict:
    """Week 3 F test for nested models: do the `extra` columns add to a model that already has `base`?"""
    smaller, larger = fit_ols(frame, base), fit_ols(frame, base + extra)
    f_statistic, significance, df_difference = larger.compare_f_test(smaller)
    return {"f_statistic": float(f_statistic), "df1": int(df_difference), "df2": int(larger.df_resid), "f_significance": float(significance),
            "r2_without": float(smaller.rsquared), "r2_with": float(larger.rsquared)}


def _glm(frame: pd.DataFrame, response: pd.Series, predictors: list[str], family: str):
    families = {"gamma": sm.families.Gamma(link=sm.families.links.Log()), "logistic": sm.families.Binomial()}
    design = pd.DataFrame({"const": 1.0}, index=frame.index).join(frame[predictors])
    return sm.GLM(response.loc[frame.index], design, family=families[family]).fit()


def glm_forward_selection(frame: pd.DataFrame, response: pd.Series, candidates: list[str], family: str, entry_threshold: float = 0.05, max_steps: int = MAX_FEATURES) -> pd.DataFrame:
    """Week 4 forward selection for a generalized linear model, using the Deviance test in place of the F test.

    Each step fits every remaining candidate, takes the one with the lowest chi-square significance of the drop in
    deviance (scaled by the dispersion estimate; the dispersion is 1 for the logistic model), and stops when that
    significance is at or above the entry threshold. family: "gamma" (log link) or "logistic" (logit link).
    """
    from scipy import stats

    forced = forced_columns(frame)
    selected, steps, current = [], [], _glm(frame, response, forced, family)
    while len(selected) < max_steps:
        best = None
        for column in candidates:
            if column in selected:
                continue
            trial = _glm(frame, response, forced + selected + [column], family)
            significance = float(stats.chi2.sf((current.deviance - trial.deviance) / trial.scale, 1))
            if best is None or significance < best[1]:
                best = (column, significance, trial)
        if best is None or best[1] >= entry_threshold:
            break
        selected.append(best[0])
        current = best[2]
        steps.append({"step": len(selected), "added": best[0], "deviance_significance": best[1], "deviance": current.deviance})
    return pd.DataFrame(steps, columns=["step", "added", "deviance_significance", "deviance"]).set_index("step")


def best_subset_aic(frame: pd.DataFrame, pool: list[str]) -> tuple[list[str], float]:
    """Week 3 best-subset search: fit all 2^k models that can be formed from `pool` and return the one with the lowest AIC.

    AIC = n log(2 pi) + n + n log(SSE / n) + 2p, the linear-model formula from the slides (p counts the regression parameters).
    """
    import itertools

    y = frame[TARGET].to_numpy()
    n = len(y)
    base = [np.ones(n)] + [frame[column].to_numpy() for column in forced_columns(frame)]
    values = {column: frame[column].to_numpy() for column in pool}
    best_set, best_aic = [], np.inf
    for size in range(len(pool) + 1):
        for subset in itertools.combinations(pool, size):
            design = np.column_stack(base + [values[column] for column in subset])
            residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
            aic = n * np.log(2 * np.pi) + n + n * np.log(residual @ residual / n) + 2 * design.shape[1]
            if aic < best_aic:
                best_set, best_aic = list(subset), float(aic)
    return best_set, best_aic


def logistic_event_model(table: pd.DataFrame, predictors: list[str], month: pd.Timestamp, threshold: float) -> dict:
    """Weeks 5-6 binary logistic regression for the event "the monthly change is above `threshold`".

    Fitted on every month before `month`. Returns the coefficient table with odds ratios and 95% confidence intervals,
    the four model-efficacy measures from the slides (McFadden, Cox & Snell, Nagelkerke, Tjur), and the predicted
    event probability for `month` (COVID indicator set to 0, as in the linear forecast).
    """
    train = table.loc[(table.index < month) & table[TARGET].notna()]
    event = (train[TARGET] > threshold).astype(float)
    columns = forced_columns(train) + list(predictors)
    model, null = _glm(train, event, columns, "logistic"), _glm(train, event, [], "logistic")
    n, fitted = len(event), model.fittedvalues
    cox_snell = 1 - np.exp(2 / n * (null.llf - model.llf))
    interval = model.conf_int()
    coefficients = pd.DataFrame({
        "coef": model.params, "std_error": model.bse, "significance": model.pvalues, "odds_ratio": np.exp(model.params),
        "odds_ratio_lower_95": np.exp(interval[0]), "odds_ratio_upper_95": np.exp(interval[1]),
    })
    new_row = pd.DataFrame({"const": 1.0}, index=[month]).join(table.loc[[month], columns])
    if COVID in columns:
        new_row[COVID] = 0.0
    return {
        "coefficients": coefficients, "n": n, "event_rate": float(event.mean()), "probability": float(model.predict(new_row).iloc[0]),
        "efficacy": {
            "McFadden": float(1 - model.llf / null.llf), "Cox & Snell": float(cox_snell),
            "Nagelkerke": float(cox_snell / (1 - np.exp(2 / n * null.llf))), "Tjur": float(fitted[event == 1].mean() - fitted[event == 0].mean()),
        },
    }
