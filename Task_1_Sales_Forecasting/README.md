# Task 1: Sales & Demand Forecasting

**Status:** Complete — Data Cleaning, Feature Engineering, Modeling & Evaluation Done

## Project Objective

This project is part of the **Future Interns Machine Learning Internship**. The objective of this stage is to inspect, understand, clean, aggregate, and visualize the **Online Retail** transactional dataset to prepare a reliable daily sales time series for future forecasting models.

## Dataset Description & Source

- **Dataset:** Online Retail (`data/Online Retail.xlsx`, preserved unchanged)
- **Source:** [UCI Machine Learning Repository — Online Retail Dataset](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Coverage:** Transactional records from **2010-12-01 08:26:00** to **2011-12-09 12:50:00** (note: December 2011 is a partial month)
- **Raw Size:** `541,909` rows × `8` columns (`23,715,344` bytes)

## Dataset Columns

| Column | Description | Raw Missing Count | Raw Missing (%) |
| :--- | :--- | ---: | ---: |
| `InvoiceNo` | 6-digit invoice identifier; values starting with `C` indicate cancellations | 0 | 0.00% |
| `StockCode` | Product (item) code | 0 | 0.00% |
| `Description` | Product description | 1,454 | 0.27% |
| `Quantity` | Number of units per transaction line | 0 | 0.00% |
| `InvoiceDate` | Date and time when the transaction was generated | 0 | 0.00% |
| `UnitPrice` | Price per unit (GBP) | 0 | 0.00% |
| `CustomerID` | Unique customer identifier | 135,080 | 24.93% |
| `Country` | Country name where each customer resides | 0 | 0.00% |

## Data Inspection Findings

- **Unique values (raw):** `25,900` unique `InvoiceNo`, `4,070` unique `StockCode`, `4,223` unique `Description` (excl. NaN), `4,372` unique `CustomerID` (excl. NaN), and `38` countries.
- **Exact duplicate rows:** `5,268` duplicate rows excluding first occurrence (`10,147` total rows involved when `keep=False`).
- **Cancelled invoices (`InvoiceNo` starts with `C`):** `9,288` rows (none had `Quantity > 0`).
- **Quantity anomalies:** `10,624` rows with `Quantity < 0` (`1,336` not marked as cancelled) and `0` rows with `Quantity == 0`.
- **UnitPrice anomalies:** `2` rows with `UnitPrice < 0` and `2,515` rows with `UnitPrice == 0` (`2,517` total rows with `UnitPrice <= 0`).
- **Sub-penny prices:** `4` valid cleaned rows had `UnitPrice < 0.01`, so `Revenue` is kept at full floating-point precision rather than prematurely rounded at the row level.
- **Date parsing:** `0` invalid/unparseable `InvoiceDate` values.
- **Missing calendar dates:** Out of `374` calendar days (`2010-12-01` to `2011-12-09`), `305` days had recorded transactions and `69` calendar dates had no recorded transactions (`53` Saturdays, `6` Mondays, `4` Fridays, `3` Sundays, `1` Tuesday, `1` Wednesday, `1` Thursday — including the Dec 24, 2010 – Jan 3, 2011 holiday period).
- **Informational note:** Alphabetic `StockCode` entries such as `POST` (`1,126` rows), `DOT` (`706` rows), and `M` (`316` rows) remain in the cleaned dataset as valid positive transaction lines and can be evaluated separately during future modeling.

## Cleaning Steps & Audit Trail

All cleaning was executed on a copy of the loaded DataFrame; `data/Online Retail.xlsx` remains unchanged.

| Step | Rows Remaining | Rows Removed |
| :--- | ---: | ---: |
| Original raw dataset | 541,909 | 0 |
| Remove exact duplicate rows | 536,641 | 5,268 |
| Exclude cancelled invoices (`InvoiceNo` starting with `C`) | 527,390 | 9,251 |
| Exclude rows with `Quantity <= 0` | 526,054 | 1,336 |
| Exclude rows with `UnitPrice <= 0` | 524,878 | 1,176 |

Additional cleaning rules:
- Stripped whitespace on `InvoiceNo`, `StockCode`, `Description`, and `Country`.
- Filled missing/blank `Description` values with `"Unknown"` (`1,454` missing after deduplication; `0` remained in the final cleaned subset after removing non-positive price/quantity rows).
- Converted `InvoiceDate` explicitly to `datetime64` (`0` `NaT` values).
- **Retained** `132,186` cleaned rows (`25.18%`) with missing `CustomerID`, because customer IDs are not needed for aggregate daily sales forecasting.
- **Total removed:** `17,031` rows (`3.14%`); **total retained:** `524,878` rows (`96.86%`).
- **Post-cleaning totals:** GBP `10,642,110.80` total revenue, `5,572,420` units sold, `19,960` unique invoices across `38` countries, with `0` duplicates, `0` cancelled invoices, `0` non-positive quantities/prices/revenues, and `0` invalid dates.

### Top 5 Countries by Cleaned Revenue

| Country | Revenue (GBP) | Share |
| :--- | ---: | ---: |
| United Kingdom | £9,001,744.09 | 84.59% |
| Netherlands | £285,446.34 | 2.68% |
| EIRE | £283,140.52 | 2.66% |
| Germany | £228,678.40 | 2.15% |
| France | £209,625.37 | 1.97% |

### Observed Daily Sales Summary (`305` Observed Trading Days)

- **Daily Revenue (GBP):** Min `£3,439.67` | Median `£29,526.29` | Mean `£34,892.17` | Max `£200,900.98`
- **Daily Quantity (units):** Min `2,036` | Median `16,135.00` | Mean `18,270.23` | Max `93,949`

## Features Created

### In `data/cleaned_transactions.csv` (`524,878` rows × `10` columns)
- `Revenue` — transaction line revenue (`Quantity * UnitPrice`, full precision)
- `Date` — normalized calendar date extracted from `InvoiceDate`

### In `data/daily_sales.csv` (`374` rows × `9` columns)
- `Date` — continuous daily calendar index (`2010-12-01` to `2011-12-09`)
- `TotalRevenue` — total daily revenue in GBP (`0.0` on non-observed dates, flagged below)
- `TotalQuantity` — total daily units sold (`0` on non-observed dates, flagged below)
- `UniqueInvoices` — count of distinct invoices per day (`0` on non-observed dates, flagged below)
- `HasTransactions` — boolean flag distinguishing observed trading days (`True`) from missing calendar dates (`False`)
- `ObservationStatus` — `"Observed"` vs. `"No Recorded Transactions (Missing Date)"`
- `Year` — calendar year
- `Month` — calendar month (1–12)
- `DayOfWeek` — weekday name

## Forecasting Methodology & Missing-Date Treatment

### Investigating the 69 Missing Calendar Dates
Rather than blindly assuming missing transaction dates equal zero revenue, every date with `HasTransactions == False` in `data/daily_sales.csv` was checked:
- **53 Saturdays:** `0` out of `53` Saturdays had transactions across the entire dataset (regular non-trading day).
- **16 non-Saturday dates:** all align with the **Christmas / New Year closure** (`2010-12-24` to `2011-01-03`) and **2011 UK public holidays** (Good Friday `2011-04-22`, Easter Sunday `2011-04-24`, Easter Monday `2011-04-25`, Royal Wedding bank holiday `2011-04-29`, Early May bank holiday `2011-05-02`, Spring bank holiday `2011-05-30`, and Summer bank holiday `2011-08-29`).
- **Observed days with zero revenue:** `0`.

**Chosen treatment:** Train and evaluate models on **observed trading days only** (`305` rows) so models forecast active-day revenue without being biased by non-trading closures. Non-trading days are excluded from the regression target and from MAPE so metrics are not distorted by zero-revenue closures.

### Feature Engineering (Leak-Free)
After dropping the first `14` observed trading days as warm-up, `291` modeling rows remain (`2010-12-17` to `2011-12-09`) with `10` features (`0` NaNs):

| Feature | Type | Description |
| :--- | :--- | :--- |
| `day_of_week` | Calendar | Day of week (`0` = Monday … `6` = Sunday) |
| `day_of_month` | Calendar | Day of the month (`1`–`31`) |
| `month` | Calendar | Calendar month (`1`–`12`) |
| `quarter` | Calendar | Calendar quarter (`1`–`4`) |
| `is_weekend` | Calendar | Binary indicator (`1` for Sunday, since Saturdays never traded) |
| `revenue_lag_1` | Lag | Previous **observed trading day** revenue (`shift(1)`) |
| `revenue_lag_7` | Lag | Revenue **7 calendar days earlier** (same weekday last week; Pearson `r = 0.551`) |
| `revenue_lag_14` | Lag | Revenue **14 calendar days earlier** (same weekday two weeks ago; Pearson `r = 0.459`) |
| `rolling_mean_7` | Rolling | Mean revenue of the previous 7 observed trading days (`shift(1).rolling(7).mean()`) |
| `rolling_mean_14` | Rolling | Mean revenue of the previous 14 observed trading days (`shift(1).rolling(14).mean()`) |

- **Leakage prevention:** Every lag and rolling calculation uses strictly past values (`shift(1)` before rolling). Rare holiday gaps in `revenue_lag_7` (`11` rows) and `revenue_lag_14` (`16` rows) — all inside the training period, `0` in the test period — were filled using a strictly **past-only expanding median** (same weekday first, overall past median fallback).

### Chronological Train / Test Split
No random shuffling was used:
- **Training set:** `232` observed trading days (`2010-12-17` to `2011-10-02`, 80%)
- **Test set:** `59` observed trading days (`2011-10-03` to `2011-12-09`, 20%)
- **Test actual revenue:** Min `£12,156.57` | Median `£53,692.50` | Mean `£55,616.77` | Max `£200,900.98` (on `2011-12-09`)
- **MAPE validity:** Safe to compute on this test set because every actual value is strictly positive (`>= £12,156.57`). MAPE would be undefined or distorted if zero-revenue closure days were included.

## Model Results & Evaluation Metrics

All five models were evaluated fairly on the exact same held-out chronological test period (`59` observed trading days, sorted by RMSE):

| Model | MAE (GBP) | RMSE (GBP) | MAPE (%) | Min Test Actual (GBP) |
| :--- | ---: | ---: | ---: | ---: |
| **Seasonal Naive (Lag-7 Same Weekday)** | **£16,474.34** | **£26,382.27** | **29.87%** | £12,156.57 |
| Random Forest | £18,936.82 | £28,412.29 | 30.86% | £12,156.57 |
| Naive Baseline (Lag-1 Trading Day) | £22,009.64 | £30,368.30 | 50.09% | £12,156.57 |
| Linear Regression | £20,681.27 | £30,476.12 | 33.02% | £12,156.57 |
| HistGradientBoosting | £20,766.07 | £30,505.05 | 34.24% | £12,156.57 |

**Best-performing model (by MAE, RMSE, and MAPE):** **Seasonal Naive (Lag-7 Same Weekday)**  
**Best-performing ML model:** **Random Forest** (`RMSE £28,412.29`, `MAE £18,936.82`, `MAPE 30.86%`)

### Outlier Sensitivity Check (Excluding Peak Day `2011-12-09`, `£200,900.98`)

| Model | MAE Excl. Peak (GBP) | RMSE Excl. Peak (GBP) | MAPE Excl. Peak (%) |
| :--- | ---: | ---: | ---: |
| **Seasonal Naive (Lag-7 Same Weekday)** | **£14,285.54** | **£18,797.86** | **29.15%** |
| Random Forest | £16,696.22 | £20,951.35 | 30.11% |
| Linear Regression | £18,299.19 | £22,578.68 | 32.22% |
| HistGradientBoosting | £18,502.06 | £23,406.10 | 33.52% |
| Naive Baseline (Lag-1 Trading Day) | £20,345.51 | £26,380.04 | 49.94% |

Excluding the single extreme wholesale spike on `2011-12-09` drops RMSE by roughly `£7,500` across the top models, while the overall ranking remains unchanged.

### Illustrative 7-Trading-Day Forward Forecast (Saturdays Skipped)

Generated with the winning model (`Seasonal Naive (Lag-7 Same Weekday)`) after `2011-12-09` (no ground truth available beyond that date):

| Date | Day of Week | Forecast Revenue (GBP) |
| :--- | :--- | ---: |
| 2011-12-11 | Sunday | £24,477.47 |
| 2011-12-12 | Monday | £88,620.84 |
| 2011-12-13 | Tuesday | £56,558.83 |
| 2011-12-14 | Wednesday | £75,315.55 |
| 2011-12-15 | Thursday | £82,371.55 |
| 2011-12-16 | Friday | £200,900.98 |
| 2011-12-18 | Sunday | £24,477.47 |

> Note: Because Seasonal Naive copies the value from 7 calendar days earlier, Friday `2011-12-16` directly echoes the one-off `£200,900.98` spike from Friday `2011-12-09`.

## Business Insights & Key Limitations

### Business Insights (Grounded in Verified Data)
- **Clear operating schedule & weekly seasonality:** The business did not trade on Saturdays (`0/53`) and closed for major UK public holidays. **Sunday** revenue averages `£16,135.82` (median `£12,357.52`), far below **Tuesday** (`£41,840.39`) and **Thursday** (`£41,496.09`) — making exact same-weekday alignment (`lag_7`, `r = 0.551`) substantially stronger than trading-row shifts (`r = 0.224`).
- **Strong Q4 seasonal surge:** Observed daily mean revenue in the Q4 test set (`£55,616.77`, Oct–Dec 2011) is far above the full-year observed average (`£34,892.17`), peaking at `£1.50M` in November 2011 alone.
- **High geographic concentration:** The **United Kingdom** generates `84.59%` of cleaned revenue, meaning UK holidays and domestic demand drive overall volatility.
- **Baseline benchmarking matters:** When only ~1 year of data exists and the test period shifts sharply upward (Q4 peak), a simple seasonal naive baseline that adapts week-to-week outperforms tree-based ML models constrained by training-set revenue ranges.

### Limitations
- Only ~1 year of data (`Dec 2010` – `Dec 2011`), so year-over-year holiday seasonality cannot be learned.
- Strong Q4 distribution shift between training (`Dec 2010` – `Sep 2011`) and test (`Oct` – `Dec 2011`); tree models cannot extrapolate above training-range peaks.
- Partial-day extreme wholesale spike on `2011-12-09` (`£200,900.98`, `44` invoices, ending at `12:50:00`) inflates RMSE and echoes into naive lag-7 forecasts.
- Non-product/service `StockCode` entries (`POST`, `DOT`, `M`, etc.) remain in daily totals, and no external features (promotions, ad spend, inventory, weather) are available.
- Recursive multi-step forecasts accumulate error over longer horizons.

## Output Files

| File | Description |
| :--- | :--- |
| [notebooks/01_data_inspection_and_cleaning.ipynb](./notebooks/01_data_inspection_and_cleaning.ipynb) | Executed notebook: inspection, cleaning, daily aggregation, and 5 EDA plots |
| [notebooks/02_feature_engineering_and_model_training.ipynb](./notebooks/02_feature_engineering_and_model_training.ipynb) | Executed notebook: missing-date study, feature engineering, modeling, residuals, and forecast |
| [src/train_model.py](./src/train_model.py) | Standalone, reproducible Python pipeline for feature engineering, training, evaluation, and plotting |
| [data/cleaned_transactions.csv](./data/cleaned_transactions.csv) | Cleaned transaction-level dataset (`524,878` rows × `10` columns) |
| [data/daily_sales.csv](./data/daily_sales.csv) | Daily aggregated sales dataset (`374` calendar days × `9` columns) |
| [outputs/data_quality_report.txt](./outputs/data_quality_report.txt) | Plain-text data quality and cleaning audit report |
| [outputs/daily_revenue_trend.png](./outputs/daily_revenue_trend.png) | Daily revenue trend with 7-day rolling average |
| [outputs/monthly_revenue.png](./outputs/monthly_revenue.png) | Monthly revenue summary (marking partial Dec 2011) |
| [outputs/top_countries.png](./outputs/top_countries.png) | Top 10 countries by total revenue and percentage share |
| [outputs/model_comparison.csv](./outputs/model_comparison.csv) | Primary test-set metrics table (`MAE`, `RMSE`, `MAPE`) across all 5 models |
| [outputs/actual_vs_predicted.png](./outputs/actual_vs_predicted.png) | Actual vs predicted daily revenue (Seasonal Naive vs Random Forest) |
| [outputs/model_performance.png](./outputs/model_performance.png) | Side-by-side MAE, RMSE, and MAPE model comparison chart |
| [outputs/forecast.png](./outputs/forecast.png) | Test predictions and illustrative 7-trading-day forward forecast |
| [outputs/model_evaluation_report.txt](./outputs/model_evaluation_report.txt) | Plain-text modeling, sensitivity, forecast, and limitations report |

> Additional plots rendered directly inside the notebooks: **Daily Quantity Trend**, **Revenue Distribution**, and **Residual / Error Analysis**.

## Technologies Used

- Python 3.12
- Jupyter Notebook (`nbformat`, `nbclient`, `ipykernel`)
- Pandas
- NumPy
- Scikit-learn (`1.9.0`)
- Matplotlib
- Seaborn
- OpenPyXL

## Possible Future Improvements

- Collect 2+ years of historical sales data to capture true year-over-year holiday seasonality.
- Separate wholesale bulk orders from regular retail orders and exclude non-product fee codes (`POST`, `DOT`, `M`) to test forecasting stability.
- Add target differencing or log-transformation so tree and linear models handle Q4 growth/level shifts better.
