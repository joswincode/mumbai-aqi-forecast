# Historical Data-Based AQI Prediction & Forecasting System

**Urban Air Quality Intelligence & Multi-Horizon Forecasting Platform for Mumbai (2015–2026)**  
*Prepared for the Avishkar Research Competition*

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Live%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Gradient%20Boosting-189AB4)](https://xgboost.readthedocs.io/)

---

## Overview

This project investigates the predictability of Mumbai's daily Air Quality Index (AQI) strictly from its historical record (2015–2026) and deploys an interactive multi-horizon forecasting dashboard (+1 to +7 days ahead).

Many student air-quality forecasting projects suffer from random train/test shuffling (data leakage), outdated datasets, and missing baselines. This study addresses those gaps with a **leak-free chronological pipeline**, **change-based ($\Delta\text{AQI}$) target modeling** to handle post-2023 distribution shift, **strong persistence benchmarking**, and **block-bootstrap statistical significance testing**.

---

## Key Research Findings

* **Strong Seasonality & Distribution Shift:** Mumbai's AQI follows a sharp annual cycle—cleanest during the monsoon (August mean: `53`) and worst in winter (January mean: `164`). Mean AQI also declined noticeably after 2023 (Train mean: `107.4` vs. Test mean: `88.0`).
* **Why $\Delta\text{AQI}$ Beats Level Prediction:** Because of the post-2023 level shift, raw-level Linear Regression underperforms the naive Persistence baseline across every horizon. Training models to predict the change $\Delta\text{AQI} = \text{AQI}(t+h) - \text{AQI}(t)$ eliminates level bias and consistently improves accuracy.
* **High Autocorrelation Ceiling at +1 Day:** Daily AQI exhibits strong lag-1 autocorrelation ($r = 0.889$), making the next-day Persistence baseline (`tomorrow = today`) very difficult to beat with univariate history alone. At +1 day, the Ensemble achieves **10.84 MAE**, **$R^2 = 0.854$**, and **83.0% CPCB category accuracy**.
* **Statistically Significant Multi-Day Gains:** Under 7-day block-bootstrap testing (2,000 resamples) on the untouched 2024–2026 test set, regularized **Ridge Regression ($\alpha = 1000$)** achieves statistically significant MAE reductions over Persistence at **+2 days (4.1%)**, **+5 days (8.5%)**, and **+7 days (8.1%)**.

---

## Dataset & Preprocessing

* **Source:** Official Mumbai Daily Air Quality Dataset (CPCB Indian AQI scale).
* **Span:** `2015-08-20` to `2026-11-28` (`3,946` daily records across `4,119` calendar days).
* **Data Quality & Cleaning:**
  * Re-indexed to a strict daily calendar frequency (`freq="D"`).
  * Interpolated only short gaps ($\le 3$ days) using time-based interpolation; longer gaps remain empty and no back-filling is applied to prevent future leakage.
  * Malformed/inconsistent `main_pollutant` strings (`133` unique combinations) and undocumented `completeness` columns were excluded.
  * One extreme anomaly (`AQI = 500` on `2017-01-24`, attributed to $\text{O}_3$) was retained for transparency and documented as a limitation.
* **Chronological Split (Never Shuffled):**
  * **Train (70%):** `2015-08-27` to `2023-08-22` (`2,783` rows)
  * **Validation (10%):** `2023-08-23` to `2024-09-22` (`397` rows — used solely to tune Ridge $\alpha$)
  * **Test (20%):** `2024-09-23` to `2026-11-27` (`796` rows — untouched final evaluation)

---

## Feature Engineering

All features use only information available on the forecast origin date $t$ (plus known calendar attributes of the target date $t+h$):

| Feature Group | Features | Purpose |
| :--- | :--- | :--- |
| **Lags** | `aqi_today`, `lag1`, `lag2`, `lag6` | Short-term memory & weekly anchor |
| **Rolling Stats** | `avg3`, `avg7`, `std7` | Local trend & 7-day volatility |
| **Momentum** | `diff1`, `diff7` | 1-day and 7-day rate of change |
| **Seasonality** | `sin_doy`, `cos_doy`, `dow` | Cyclical annual monsoon/winter cycle & weekday pattern |

---

## Model Benchmark Results (Test Period: 2024–2026)

### Test MAE by Forecast Horizon (Lower is Better)

| Model | +1d | +2d | +3d | +5d | +7d |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ridge ($\Delta\text{AQI}$)** | 10.908 | **14.724** | **16.354** | **17.796** | **18.462** |
| **Ensemble ($\Delta\text{AQI}$)** | **10.841** | 14.986 | 16.800 | 18.316 | 18.911 |
| **XGBoost ($\Delta\text{AQI}$)** | 10.930 | 15.238 | 17.200 | 18.790 | 19.494 |
| **GradBoost ($\Delta\text{AQI}$)** | 10.926 | 15.274 | 17.212 | 18.937 | 19.477 |
| **RandomForest ($\Delta\text{AQI}$)** | 10.984 | 15.406 | 17.431 | 18.780 | 19.394 |
| **Persistence (Baseline)** | 10.956 | 15.353 | 17.231 | 19.445 | 20.086 |
| **LinearReg (Raw Level)** | 11.691 | 16.039 | 17.758 | 19.604 | 20.568 |

### Block-Bootstrap Significance (Ridge vs. Persistence)

| Horizon | MAE Gain (AQI pts) | % Improvement | 95% Block-Bootstrap CI | Statistical Verdict |
| :---: | :---: | :---: | :---: | :--- |
| **+1d** | +0.05 | 0.4% | `[-0.28, 0.38]` | Not significant |
| **+2d** | +0.63 | 4.1% | `[0.02, 1.31]` | **Statistically significant** |
| **+3d** | +0.88 | 5.1% | `[-0.05, 1.80]` | Marginal (borderline) |
| **+5d** | +1.65 | 8.5% | `[0.43, 2.89]` | **Statistically significant** |
| **+7d** | +1.62 | 8.1% | `[0.18, 2.83]` | **Statistically significant** |

---

## Interactive Dashboard Features

The Streamlit frontend (`app.py`) provides four interactive views:

1. **Live 7-Day Forecast:** Color-coded CPCB KPI cards, live next-day AQI gauge, 30-day historical trend + 7-day forecast chart with toggleable CPCB severity zones, health advisories, and CSV export.
2. **Model Benchmarks:** Interactive multi-horizon comparison across MAE, RMSE, MASE, and $R^2$ with automatic best-model highlighting.
3. **Test-Set Explorer:** Dynamic actual-vs-predicted time series, CPCB category accuracy, scatter plot, and residual distribution diagnostics for any model and horizon.
4. **Historical Seasonality:** Long-term monthly seasonality, yearly distribution shift, and Year $\times$ Month mean AQI heatmap.

---

## Repository Structure

```text
mumbai-aqi-forecast/
├── app.py                                   # Interactive Streamlit dashboard
├── requirements.txt                         # Python dependencies
├── aqi_artifacts.joblib                     # Pre-trained model outputs & evaluation metrics
├── mumbai-daily-aqi.csv                     # Historical Mumbai daily AQI dataset (2015–2026)
├── Mumbai_AQI_Forecasting_Avishkar.ipynb    # Full EDA, modeling & statistical testing notebook
├── .streamlit/
│   └── config.toml                          # Dark theme configuration
└── README.md                                # Project documentation
```

---

## Getting Started (Run Locally)

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/mumbai-aqi-forecast.git
cd mumbai-aqi-forecast
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the dashboard
```bash
streamlit run app.py
```
The dashboard will open automatically at `http://localhost:8501`.

---

## Limitations & Future Work

* **Univariate Ceiling:** Historical AQI alone cannot anticipate sudden meteorological events (wind shifts, sea breezes, unseasonal rainfall, or thermal inversions).
* **City-Wide Average:** Forecasts represent Mumbai's 24-hour city-wide CPCB average rather than hyper-local single-station hourly spikes.
* **Next Steps (Phase 2):** Integrate daily meteorological features (wind speed, rainfall, humidity, temperature via IMD/Open-Meteo APIs), festival/firecracker event flags, and station-level spatial modeling.

---

## Team & Acknowledgments

* **Competition:** Avishkar Research Competition
* **Contributors:** Joswin Eugine Dsouza, Pratiksha Patil, Vedant Haram
* **License:** Open for academic and research use.
