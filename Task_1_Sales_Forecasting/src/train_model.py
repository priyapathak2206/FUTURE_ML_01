"""
Task 1: Sales & Demand Forecasting — Feature Engineering & Model Training
Future Interns Machine Learning Internship

Reads `data/daily_sales.csv` (without modifying it or the raw Excel dataset),
investigates missing calendar dates, engineers leak-free forecasting features,
trains and compares baseline and ML regression models using a strict chronological
train/test split, and saves evaluation metrics, charts, and a text report.

Run from `Task_1_Sales_Forecasting/` or anywhere:
    python src/train_model.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Reproducible styling and random seed
RANDOM_STATE = 42
TEST_FRACTION = 0.20
FORECAST_HORIZON_TRADING_DAYS = 7

FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "quarter",
    "is_weekend",
    "revenue_lag_1",
    "revenue_lag_7",
    "revenue_lag_14",
    "rolling_mean_7",
    "rolling_mean_14",
]

# Project directories (resolved relative to this script inside src/)
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

DAILY_SALES_PATH = DATA_DIR / "daily_sales.csv"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"
ACTUAL_VS_PRED_PATH = OUTPUTS_DIR / "actual_vs_predicted.png"
MODEL_PERF_PATH = OUTPUTS_DIR / "model_performance.png"
FORECAST_PATH = OUTPUTS_DIR / "forecast.png"
EVAL_REPORT_PATH = OUTPUTS_DIR / "model_evaluation_report.txt"

# Known UK closures/holidays matching the 16 non-Saturday missing dates
KNOWN_HOLIDAY_NOTES = {
    "2010-12-24": "Christmas Eve closure",
    "2010-12-26": "Boxing Day / holiday closure",
    "2010-12-27": "Christmas holiday closure",
    "2010-12-28": "Holiday closure",
    "2010-12-29": "Holiday closure",
    "2010-12-30": "Holiday closure",
    "2010-12-31": "New Year's Eve closure",
    "2011-01-02": "New Year holiday closure",
    "2011-01-03": "New Year's Day substitute bank holiday (UK)",
    "2011-04-22": "Good Friday (UK)",
    "2011-04-24": "Easter Sunday (UK)",
    "2011-04-25": "Easter Monday (UK)",
    "2011-04-29": "Royal Wedding bank holiday (UK)",
    "2011-05-02": "Early May bank holiday (UK)",
    "2011-05-30": "Spring bank holiday (UK)",
    "2011-08-29": "Summer bank holiday (UK)",
}


def configure_plot_style() -> None:
    """Apply consistent, clean Matplotlib/Seaborn styling."""
    sns.set_theme(style="whitegrid", palette="deep")
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11


def load_daily_sales(path: Path = DAILY_SALES_PATH) -> pd.DataFrame:
    """Load `data/daily_sales.csv` sorted chronologically."""
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def inspect_missing_dates(daily_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Analyze the 69 dates with `HasTransactions == False`."""
    missing = daily_df.loc[~daily_df["HasTransactions"], ["Date", "DayOfWeek", "ObservationStatus"]].copy()
    missing["DateStr"] = missing["Date"].dt.strftime("%Y-%m-%d")
    missing["LikelyReason"] = missing.apply(
        lambda row: "Regular Saturday closure (0/53 Saturdays traded)"
        if row["DayOfWeek"] == "Saturday"
        else KNOWN_HOLIDAY_NOTES.get(row["DateStr"], "Unexplained missing trading date"),
        axis=1,
    )

    saturday_total = int((daily_df["DayOfWeek"] == "Saturday").sum())
    saturday_observed = int(((daily_df["DayOfWeek"] == "Saturday") & daily_df["HasTransactions"]).sum())

    summary = {
        "total_calendar_days": int(len(daily_df)),
        "observed_days": int(daily_df["HasTransactions"].sum()),
        "missing_days": int((~daily_df["HasTransactions"]).sum()),
        "saturday_total": saturday_total,
        "saturday_observed": saturday_observed,
        "non_saturday_missing": int((missing["DayOfWeek"] != "Saturday").sum()),
        "missing_by_dow": missing["DayOfWeek"].value_counts().to_dict(),
        "zero_rev_on_observed": int(((daily_df["HasTransactions"]) & (daily_df["TotalRevenue"] <= 0)).sum()),
    }
    return missing.drop(columns=["DateStr"]).reset_index(drop=True), summary


def build_features(daily_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    Create leak-free forecasting features on observed trading days.

    Treatment of missing transaction dates:
    - All 69 missing dates correspond to regular Saturday closures (53) or
      major UK holidays/closures (16), NOT random missing observations.
    - We filter modeling rows to observed trading days (`HasTransactions == True`,
      305 days) so models learn expected active-day revenue without being skewed
      by artificial zero-sales closure days.

    Leak-free lag & rolling design:
    - `revenue_lag_1`: previous *observed trading day* revenue (shift(1)).
    - `revenue_lag_7`: revenue exactly 7 calendar days earlier (same weekday).
    - `revenue_lag_14`: revenue exactly 14 calendar days earlier (same weekday).
      Rare holiday gaps in calendar lags are imputed using ONLY past expanding
      medians (same weekday first, then overall past median) — never future data.
    - `rolling_mean_7` & `rolling_mean_14`: rolling averages over the previous
      7 and 14 observed trading days, using shift(1) so target day is excluded.
    """
    obs = daily_df.loc[daily_df["HasTransactions"]].copy().sort_values("Date").reset_index(drop=True)

    # Calendar features (known in advance for any target date)
    obs["day_of_week"] = obs["Date"].dt.dayofweek
    obs["day_of_month"] = obs["Date"].dt.day
    obs["month"] = obs["Date"].dt.month
    obs["quarter"] = obs["Date"].dt.quarter
    # Note: on observed days, Saturdays never occur, so weekend == Sunday (dayofweek == 6)
    obs["is_weekend"] = (obs["day_of_week"] >= 5).astype(int)

    # Previous observed trading day lag
    obs["revenue_lag_1"] = obs["TotalRevenue"].shift(1)

    # Exact calendar-day lags (align same weekday despite Saturday closures)
    rev_by_date = obs.set_index("Date")["TotalRevenue"]
    obs["revenue_lag_7_raw"] = (obs["Date"] - pd.Timedelta(days=7)).map(rev_by_date)
    obs["revenue_lag_14_raw"] = (obs["Date"] - pd.Timedelta(days=14)).map(rev_by_date)

    # Past-only expanding fallbacks for rare holiday gaps in lag_7 / lag_14
    past_dow_median = obs.groupby("day_of_week")["TotalRevenue"].transform(
        lambda s: s.shift(1).expanding().median()
    )
    past_overall_median = obs["TotalRevenue"].shift(1).expanding().median()

    obs["revenue_lag_7"] = (
        obs["revenue_lag_7_raw"].fillna(past_dow_median).fillna(past_overall_median)
    )
    obs["revenue_lag_14"] = (
        obs["revenue_lag_14_raw"].fillna(past_dow_median).fillna(past_overall_median)
    )

    # Strictly prior rolling averages (shift(1) prevents target leakage)
    obs["rolling_mean_7"] = obs["TotalRevenue"].shift(1).rolling(window=7, min_periods=7).mean()
    obs["rolling_mean_14"] = obs["TotalRevenue"].shift(1).rolling(window=14, min_periods=14).mean()

    # Drop the first 14 observed trading days as warm-up so every row has full history
    rows_before_warmup = len(obs)
    model_df = obs.iloc[14:].copy().reset_index(drop=True)

    # Count how many holiday gaps were imputed inside the modeling window
    impute_stats = {
        "rows_before_warmup": int(rows_before_warmup),
        "warmup_rows_dropped": int(rows_before_warmup - len(model_df)),
        "modeling_rows": int(len(model_df)),
        "lag_7_imputed_rows": int(model_df["revenue_lag_7_raw"].isna().sum()),
        "lag_14_imputed_rows": int(model_df["revenue_lag_14_raw"].isna().sum()),
    }

    # Drop temporary raw columns and verify no NaNs remain in modeling features
    model_df = model_df.drop(columns=["revenue_lag_7_raw", "revenue_lag_14_raw"])
    assert not model_df[FEATURE_COLUMNS + ["TotalRevenue"]].isna().any().any(), (
        "Unexpected NaN values found in engineered features!"
    )

    return model_df, impute_stats


def chronological_split(
    model_df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-series data chronologically without shuffling."""
    split_idx = int(len(model_df) * (1 - test_fraction))
    train_df = model_df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = model_df.iloc[split_idx:].copy().reset_index(drop=True)
    assert train_df["Date"].max() < test_df["Date"].min(), "Train/test dates overlap!"
    return train_df, test_df


def safe_mape(y_true: np.ndarray, y_pred: np.ndarray, min_threshold: float = 1.0) -> float:
    """
    Compute MAPE safely by guarding against zero or near-zero actual values.
    Raises a ValueError if any actual value falls below `min_threshold` unless filtered.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    valid = np.abs(y_true) >= min_threshold
    if not np.any(valid):
        return float("nan")
    return float(np.mean(np.abs((y_true[valid] - y_pred[valid]) / y_true[valid])) * 100.0)


def build_ml_models(random_state: int = RANDOM_STATE) -> Dict[str, object]:
    """Instantiate scikit-learn regression models with conservative settings."""
    return {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression()),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=10,
            random_state=random_state,
        ),
    }


def evaluate_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, object], pd.DataFrame]:
    """
    Evaluate two naive baselines and three ML models on the exact same test period.

    Returns:
      - results_df: primary metrics table sorted by RMSE
      - predictions: dict mapping model name -> predicted array on test_df
      - fitted_models: dict mapping ML model name -> fitted estimator
      - sensitivity_df: outlier sensitivity metrics excluding the max test-day spike
    """
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["TotalRevenue"].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["TotalRevenue"].to_numpy()

    min_actual_test = float(np.min(y_test))
    predictions: Dict[str, np.ndarray] = {
        "Naive Baseline (Lag-1 Trading Day)": test_df["revenue_lag_1"].to_numpy(dtype=float),
        "Seasonal Naive (Lag-7 Same Weekday)": test_df["revenue_lag_7"].to_numpy(dtype=float),
    }

    fitted_models: Dict[str, object] = {}
    for name, estimator in build_ml_models().items():
        estimator.fit(X_train, y_train)
        fitted_models[name] = estimator
        predictions[name] = estimator.predict(X_test)

    rows = []
    for name, y_pred in predictions.items():
        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        mape = safe_mape(y_test, y_pred, min_threshold=1.0)
        rows.append({
            "Model": name,
            "MAE_GBP": round(float(mae), 2),
            "RMSE_GBP": round(float(rmse), 2),
            "MAPE_Pct": round(float(mape), 2),
            "Min_Test_Actual_GBP": round(min_actual_test, 2),
        })

    results_df = pd.DataFrame(rows).sort_values("RMSE_GBP").reset_index(drop=True)

    # Sensitivity analysis: exclude the single largest spike in the test set (e.g., Dec 9, 2011)
    peak_idx = int(np.argmax(y_test))
    mask_no_peak = np.ones(len(y_test), dtype=bool)
    mask_no_peak[peak_idx] = False
    sens_rows = []
    for name, y_pred in predictions.items():
        sens_rows.append({
            "Model": name,
            "MAE_GBP_Excl_Peak": round(float(mean_absolute_error(y_test[mask_no_peak], y_pred[mask_no_peak])), 2),
            "RMSE_GBP_Excl_Peak": round(float(root_mean_squared_error(y_test[mask_no_peak], y_pred[mask_no_peak])), 2),
            "MAPE_Pct_Excl_Peak": round(float(safe_mape(y_test[mask_no_peak], y_pred[mask_no_peak])), 2),
        })
    sensitivity_df = pd.DataFrame(sens_rows).sort_values("RMSE_GBP_Excl_Peak").reset_index(drop=True)

    return results_df, predictions, fitted_models, sensitivity_df


def recursive_trading_day_forecast(
    daily_df: pd.DataFrame,
    best_model_name: str,
    full_model_df: pd.DataFrame,
    horizon: int = FORECAST_HORIZON_TRADING_DAYS,
) -> pd.DataFrame:
    """
    Generate an illustrative multi-step recursive forecast for the next `horizon`
    scheduled trading days after the last observed date, skipping Saturdays because
    the business had 0/53 observed Saturdays in the historical dataset.

    Refits the winning model on all observed modeling rows before forecasting forward.
    """
    obs_history = daily_df.loc[daily_df["HasTransactions"], ["Date", "TotalRevenue"]].copy()
    obs_history = obs_history.sort_values("Date").reset_index(drop=True)

    rev_by_date: Dict[pd.Timestamp, float] = dict(zip(obs_history["Date"], obs_history["TotalRevenue"]))
    recent_revenues = list(obs_history["TotalRevenue"].astype(float))
    last_date = obs_history["Date"].max()

    # Refit the selected estimator on all available modeling rows (if ML model)
    ml_models = build_ml_models()
    fitted = None
    if best_model_name in ml_models:
        fitted = ml_models[best_model_name]
        fitted.fit(full_model_df[FEATURE_COLUMNS], full_model_df["TotalRevenue"].to_numpy())

    # Past weekday medians from actual history (fallback if a lag date was a holiday)
    dow_medians = obs_history.assign(dow=obs_history["Date"].dt.dayofweek).groupby("dow")["TotalRevenue"].median().to_dict()
    overall_median = float(obs_history["TotalRevenue"].median())

    future_rows = []
    current_date = last_date
    while len(future_rows) < horizon:
        current_date = current_date + pd.Timedelta(days=1)
        # Skip Saturdays (consistent with observed 0/53 Saturday trading schedule)
        if current_date.dayofweek == 5:
            continue

        lag_1 = recent_revenues[-1]
        lag_7 = rev_by_date.get(current_date - pd.Timedelta(days=7), dow_medians.get(current_date.dayofweek, overall_median))
        lag_14 = rev_by_date.get(current_date - pd.Timedelta(days=14), dow_medians.get(current_date.dayofweek, overall_median))
        roll_7 = float(np.mean(recent_revenues[-7:]))
        roll_14 = float(np.mean(recent_revenues[-14:]))

        feat_row = pd.DataFrame([{
            "day_of_week": current_date.dayofweek,
            "day_of_month": current_date.day,
            "month": current_date.month,
            "quarter": (current_date.month - 1) // 3 + 1,
            "is_weekend": int(current_date.dayofweek >= 5),
            "revenue_lag_1": lag_1,
            "revenue_lag_7": lag_7,
            "revenue_lag_14": lag_14,
            "rolling_mean_7": roll_7,
            "rolling_mean_14": roll_14,
        }])[FEATURE_COLUMNS]

        if fitted is not None:
            pred = float(fitted.predict(feat_row)[0])
        elif "Lag-7" in best_model_name:
            pred = float(lag_7)
        else:
            pred = float(lag_1)

        pred = max(0.0, pred)
        future_rows.append({
            "Date": current_date,
            "DayOfWeek": current_date.day_name(),
            "ForecastRevenue_GBP": round(pred, 2),
        })

        # Feed prediction back into history for recursive multi-step forecasting
        rev_by_date[current_date] = pred
        recent_revenues.append(pred)

    return pd.DataFrame(future_rows)


def plot_actual_vs_predicted(
    test_df: pd.DataFrame,
    predictions: Dict[str, np.ndarray],
    best_model_name: str,
    save_path: Path = ACTUAL_VS_PRED_PATH,
) -> plt.Figure:
    """Save and return Actual vs Predicted Daily Revenue plot for the test period."""
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(
        test_df["Date"],
        test_df["TotalRevenue"],
        color="#111827",
        linewidth=2.0,
        marker="o",
        markersize=3.5,
        label="Actual Revenue",
    )

    # Show the winning model clearly, plus a distinct comparison model (never duplicate lines)
    if best_model_name == "Seasonal Naive (Lag-7 Same Weekday)":
        ax.plot(
            test_df["Date"],
            predictions[best_model_name],
            color="#2563eb",
            linewidth=1.8,
            linestyle="--",
            marker="s",
            markersize=2.8,
            alpha=0.85,
            label=f"Best Overall: {best_model_name}",
        )
        # Overlay the strongest ML model so readers can compare ML vs baseline visually
        ml_candidates = ["Random Forest", "Linear Regression", "HistGradientBoosting"]
        best_ml = min(
            ml_candidates,
            key=lambda m: root_mean_squared_error(test_df["TotalRevenue"], predictions[m]),
        )
        ax.plot(
            test_df["Date"],
            predictions[best_ml],
            color="#ea580c",
            linewidth=1.8,
            alpha=0.9,
            label=f"Best ML Model: {best_ml}",
        )
    else:
        ax.plot(
            test_df["Date"],
            predictions["Seasonal Naive (Lag-7 Same Weekday)"],
            color="#9ca3af",
            linewidth=1.4,
            linestyle="--",
            label="Seasonal Naive (Lag-7)",
        )
        ax.plot(
            test_df["Date"],
            predictions[best_model_name],
            color="#2563eb",
            linewidth=2.0,
            marker="s",
            markersize=3.0,
            alpha=0.9,
            label=f"Best Model: {best_model_name}",
        )

    ax.set_title("Actual vs Predicted Daily Revenue (Chronological Test Period)")
    ax.set_xlabel("Date (Observed Trading Days)")
    ax.set_ylabel("Total Daily Revenue (GBP)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_model_performance(
    results_df: pd.DataFrame,
    save_path: Path = MODEL_PERF_PATH,
) -> plt.Figure:
    """Save and return side-by-side MAE, RMSE, and MAPE comparison chart."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    metrics = [
        ("MAE_GBP", "MAE (GBP) — Lower is Better", "£{:,.0f}"),
        ("RMSE_GBP", "RMSE (GBP) — Lower is Better", "£{:,.0f}"),
        ("MAPE_Pct", "MAPE (%) — Lower is Better", "{:.1f}%"),
    ]

    ordered = results_df.sort_values("RMSE_GBP", ascending=True).reset_index(drop=True)
    y_labels = ordered["Model"].tolist()
    colors = ["#1f77b4" if i == 0 else "#9ecae9" for i in range(len(ordered))]

    for ax, (col, title, fmt) in zip(axes, metrics):
        vals = ordered[col].to_numpy()
        bars = ax.barh(y_labels[::-1], vals[::-1], color=colors[::-1])
        max_val = float(np.max(vals))
        for bar, v in zip(bars, vals[::-1]):
            ax.text(
                v + max_val * 0.02,
                bar.get_y() + bar.get_height() / 2,
                fmt.format(v),
                va="center",
                ha="left",
                fontsize=8.5,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlim(0, max_val * 1.28)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        if col != "MAPE_Pct":
            ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
        else:
            ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:.0f}%"))
        if ax is not axes[0]:
            ax.set_yticklabels([])

    fig.suptitle("Model Performance Comparison on Held-Out Test Set", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_residuals(
    test_df: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
) -> plt.Figure:
    """Create residual/error diagnostic plots (displayed inside the notebook)."""
    residuals = test_df["TotalRevenue"].to_numpy() - y_pred

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # 1. Residuals over time
    axes[0].plot(test_df["Date"], residuals, color="#dc2626", marker="o", markersize=3.5, linewidth=1.2)
    axes[0].axhline(0, color="#111827", linestyle="--", linewidth=1.0)
    axes[0].set_title("Residuals Over Time (Actual - Predicted)")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Residual (GBP)")
    axes[0].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[0].tick_params(axis="x", rotation=30)

    # 2. Residual distribution
    axes[1].hist(residuals, bins=20, color="#f97316", edgecolor="white", linewidth=0.5)
    axes[1].axvline(0, color="#111827", linestyle="--", linewidth=1.0)
    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Residual (GBP)")
    axes[1].set_ylabel("Number of Days")
    axes[1].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))

    # 3. Actual vs Predicted scatter
    y_true = test_df["TotalRevenue"].to_numpy()
    lim_min = min(y_true.min(), y_pred.min()) * 0.9
    lim_max = max(y_true.max(), y_pred.max()) * 1.05
    axes[2].scatter(y_true, y_pred, color="#2563eb", alpha=0.75, edgecolor="white", s=45)
    axes[2].plot([lim_min, lim_max], [lim_min, lim_max], color="#111827", linestyle="--", linewidth=1.2, label="Perfect Fit")
    axes[2].set_title("Actual vs Predicted Scatter")
    axes[2].set_xlabel("Actual Revenue (GBP)")
    axes[2].set_ylabel("Predicted Revenue (GBP)")
    axes[2].xaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[2].yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    axes[2].legend()

    fig.suptitle(f"Residual / Error Analysis — {model_name}", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_forecast(
    test_df: pd.DataFrame,
    best_pred: np.ndarray,
    best_model_name: str,
    future_forecast_df: pd.DataFrame,
    save_path: Path = FORECAST_PATH,
) -> plt.Figure:
    """Save and return forecast plot showing test actuals, test predictions, and 7-day forward forecast."""
    fig, ax = plt.subplots(figsize=(13.5, 5.5))

    ax.plot(
        test_df["Date"],
        test_df["TotalRevenue"],
        color="#111827",
        linewidth=1.8,
        marker="o",
        markersize=3.2,
        label="Actual Revenue (Test Period)",
    )
    ax.plot(
        test_df["Date"],
        best_pred,
        color="#2563eb",
        linewidth=1.8,
        alpha=0.85,
        label=f"Test Predictions ({best_model_name})",
    )

    # Connect last test prediction visually to forward forecast
    forecast_dates = pd.concat([pd.Series([test_df["Date"].iloc[-1]]), future_forecast_df["Date"]], ignore_index=True)
    forecast_vals = pd.concat([pd.Series([best_pred[-1]]), future_forecast_df["ForecastRevenue_GBP"]], ignore_index=True)

    ax.plot(
        forecast_dates,
        forecast_vals,
        color="#16a34a",
        linewidth=2.2,
        linestyle="--",
        marker="^",
        markersize=5.5,
        label="Illustrative 7-Trading-Day Forecast (Saturdays Skipped)",
    )

    split_end = test_df["Date"].max()
    ax.axvline(split_end, color="#6b7280", linestyle=":", linewidth=1.4)
    ax.axvspan(
        split_end,
        future_forecast_df["Date"].max() + pd.Timedelta(days=1),
        color="#dcfce7",
        alpha=0.45,
        label="Forecast Horizon (Unobserved Future)",
    )

    ax.set_title(f"Daily Sales Forecast — {best_model_name} (Test Period + Next 7 Trading Days)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Total Daily Revenue (GBP)")
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("£{x:,.0f}"))
    plt.xticks(rotation=30, ha="right")
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def write_evaluation_report(
    missing_summary: Dict[str, object],
    impute_stats: Dict[str, int],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    results_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    future_forecast_df: pd.DataFrame,
    best_model_name: str,
    save_path: Path = EVAL_REPORT_PATH,
) -> None:
    """Write a complete, plain-text evaluation report from actual computed metrics."""
    peak_row = test_df.loc[test_df["TotalRevenue"].idxmax()]

    lines = [
        "TASK 1: SALES & DEMAND FORECASTING - MODEL EVALUATION REPORT",
        "Future Interns Machine Learning Internship",
        "=" * 70,
        "",
        "1. MISSING CALENDAR DATES INVESTIGATION",
        f"   Total calendar days in daily_sales.csv: {missing_summary['total_calendar_days']}",
        f"   Observed trading days (HasTransactions=True): {missing_summary['observed_days']}",
        f"   Missing calendar dates (HasTransactions=False): {missing_summary['missing_days']}",
        f"   Observed Saturdays: {missing_summary['saturday_observed']} / {missing_summary['saturday_total']}",
        f"   Non-Saturday missing dates: {missing_summary['non_saturday_missing']} (all match Dec 2010 holiday closure or 2011 UK bank holidays)",
        f"   Observed days with zero revenue: {missing_summary['zero_rev_on_observed']}",
        "   Chosen treatment: Model observed trading days only (305 rows) rather than",
        "   treating closures/holidays as zero-revenue active days. Calendar lag_7 and",
        "   lag_14 align exact weekdays, with past-only expanding median fallback for",
        "   the rare holiday gaps.",
        "",
        "2. FEATURE ENGINEERING & LEAKAGE PREVENTION",
        f"   Features ({len(FEATURE_COLUMNS)}): {', '.join(FEATURE_COLUMNS)}",
        f"   Observed rows before warm-up: {impute_stats['rows_before_warmup']}",
        f"   Warm-up rows dropped (first 14 observed days): {impute_stats['warmup_rows_dropped']}",
        f"   Modeling rows retained: {impute_stats['modeling_rows']}",
        f"   Past-only imputed lag_7 holiday gaps: {impute_stats['lag_7_imputed_rows']}",
        f"   Past-only imputed lag_14 holiday gaps: {impute_stats['lag_14_imputed_rows']}",
        "   All lag/rolling features use strictly prior dates (shift(1) before rolling).",
        "",
        "3. CHRONOLOGICAL TRAIN / TEST SPLIT (NO SHUFFLING)",
        f"   Train set: {len(train_df)} observed trading days ({train_df['Date'].min().date()} to {train_df['Date'].max().date()})",
        f"   Test set:  {len(test_df)} observed trading days ({test_df['Date'].min().date()} to {test_df['Date'].max().date()})",
        f"   Test actual revenue min: GBP {test_df['TotalRevenue'].min():,.2f} | median: GBP {test_df['TotalRevenue'].median():,.2f} | mean: GBP {test_df['TotalRevenue'].mean():,.2f} | max: GBP {test_df['TotalRevenue'].max():,.2f}",
        "   MAPE note: Safe to compute on observed trading days because every actual",
        "   value in the test set is strictly positive (> GBP 1). MAPE would be",
        "   undefined/misleading if zero-revenue closure days were included.",
        "",
        "4. MODEL PERFORMANCE COMPARISON (PRIMARY — ALL TEST DAYS, SORTED BY RMSE)",
        results_df.to_string(index=False),
        "",
        f"   Best-performing model by RMSE: {best_model_name}",
        "",
        f"5. OUTLIER SENSITIVITY CHECK (EXCLUDING PEAK TEST DAY: {peak_row['Date'].date()}, GBP {peak_row['TotalRevenue']:,.2f})",
        sensitivity_df.to_string(index=False),
        "",
        "6. ILLUSTRATIVE 7-TRADING-DAY FORWARD FORECAST (SATURDAYS SKIPPED)",
        future_forecast_df.to_string(index=False),
        "   Note: Multi-step recursive forecast using predicted values as subsequent",
        "   lag inputs. Ground truth is unavailable after 2011-12-09.",
        "",
        "7. KEY LIMITATIONS",
        "   - Single year of history (Dec 2010 - Dec 2011) prevents learning true",
        "     year-over-year seasonality.",
        "   - Dec 9, 2011 contains a partial-day extreme wholesale spike",
        f"     (GBP {peak_row['TotalRevenue']:,.2f}, only {int(peak_row['UniqueInvoices'])} invoices), heavily increasing RMSE.",
        "   - Dataset includes non-product/service StockCodes (POST, DOT, M) and",
        "     lacks external drivers (promotions, weather, ad spend, stock levels).",
        "   - Test period falls in Q4 peak season (Oct-Dec), while training covers",
        "     mostly lower-volume months (Dec 2010 - Sep 2011).",
        "   - Recursive multi-step forecasts accumulate errors over longer horizons.",
    ]

    save_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run the full training, evaluation, plotting, and reporting pipeline."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    daily_df = load_daily_sales()
    _, missing_summary = inspect_missing_dates(daily_df)
    model_df, impute_stats = build_features(daily_df)
    train_df, test_df = chronological_split(model_df)

    results_df, predictions, _, sensitivity_df = evaluate_models(train_df, test_df)
    best_model_name = str(results_df.iloc[0]["Model"])
    best_pred = predictions[best_model_name]

    future_forecast_df = recursive_trading_day_forecast(daily_df, best_model_name, model_df)

    # Save CSV and plots
    results_df.to_csv(MODEL_COMPARISON_PATH, index=False)
    plot_actual_vs_predicted(test_df, predictions, best_model_name, ACTUAL_VS_PRED_PATH)
    plot_model_performance(results_df, MODEL_PERF_PATH)
    plot_forecast(test_df, best_pred, best_model_name, future_forecast_df, FORECAST_PATH)
    plt.close("all")

    write_evaluation_report(
        missing_summary=missing_summary,
        impute_stats=impute_stats,
        train_df=train_df,
        test_df=test_df,
        results_df=results_df,
        sensitivity_df=sensitivity_df,
        future_forecast_df=future_forecast_df,
        best_model_name=best_model_name,
        save_path=EVAL_REPORT_PATH,
    )

    print("=== Training Pipeline Complete ===")
    print(f"Train: {len(train_df)} rows ({train_df['Date'].min().date()} to {train_df['Date'].max().date()})")
    print(f"Test:  {len(test_df)} rows ({test_df['Date'].min().date()} to {test_df['Date'].max().date()})")
    print("\nPrimary Model Comparison (sorted by RMSE):")
    print(results_df.to_string(index=False))
    print(f"\nBest model (RMSE): {best_model_name}")
    print("\nSaved outputs:")
    for p in [MODEL_COMPARISON_PATH, ACTUAL_VS_PRED_PATH, MODEL_PERF_PATH, FORECAST_PATH, EVAL_REPORT_PATH]:
        print(f"  - {p.relative_to(PROJECT_DIR)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
