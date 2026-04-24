# Dengue & Malaria Outbreak Forecasting with Conformal Prediction

A machine learning pipeline for forecasting Dengue and Malaria case counts across Indian states and districts, with statistically guaranteed uncertainty quantification via **Conformal Prediction**.

---

## 📋 Overview

This project builds a weekly disease outbreak forecasting system that:

- Predicts case counts for **Dengue** and **Malaria** at the district level across India
- Merges epidemiological outbreak data with daily rainfall observations
- Trains **XGBoost** and **Random Forest** regressors with rich temporal features
- Wraps point predictions with **90% conformal prediction intervals** that have finite-sample coverage guarantees — no parametric assumptions required
- Audits coverage at the per-district and per-disease level using **Mondrian (stratified) conformal prediction**

---

## 📁 Repository Structure

```
data/
├── Final_data.csv                   # Outbreak records (disease, district, state, cases, week)
├── daily-rainfall-at-state-level.csv  # Daily rainfall observations by state
├── temp/                            # Temporary / intermediate files
├── LICENSE                          # License file
├── README.md                        # This file
└── app.ipynb                        # Main analysis notebook
```

---

## 🗂️ Data Sources

### `Final_data.csv`
Weekly outbreak records for Indian districts containing:
- `Disease` — raw disease label (multiple Dengue/Malaria variants)
- `state_ut`, `district` — geographic identifiers
- `year`, `mon`, `week_of_outbreak` — temporal identifiers
- `Cases`, `Deaths` — reported case and death counts
- `preci`, `LAI`, `Temp`, `Latitude`, `Longitude` — environmental covariates

### `daily-rainfall-at-state-level.csv`
Daily rainfall measurements at the Indian state level, including:
- `date` — observation date
- `state_name` — state name
- `actual` — actual rainfall (mm)
- `deviation` — deviation from normal
- `rfs` — rainfall status indicator

---

## 🔬 Methodology

### 1. Data Preprocessing
- **Outbreak data**: Corrupt `Cases` values are coerced and dropped; 14+ disease label variants are harmonised into two canonical classes (`Dengue`, `Malaria`); case counts are `log1p`-transformed to stabilise right-skewed variance.
- **Rainfall data**: Daily records are aggregated to **weekly state-level** totals/means; missing values are imputed using state-level medians.
- **Merge**: Datasets are joined on `(state, year, week_num)` with state-name harmonisation to handle administrative boundary changes (e.g., the 2020 merger of Dadra & Nagar Haveli with Daman & Diu).
- **Post-merge imputation**: Environmental columns are imputed in priority order — district median → state median → global median.

### 2. Feature Engineering
24 features are constructed across four categories:

| Category | Features |
|---|---|
| **Autoregressive lags** | `cases_lag1` through `cases_lag4` (log scale, shifted within district–disease groups) |
| **Rolling statistics** | 4-week trailing mean and std of log-cases; 4-week trailing mean rainfall |
| **Cyclical seasonal encoding** | `sin_week`, `cos_week`, `sin_month`, `cos_month` — week and month encoded on the unit circle to avoid discontinuities |
| **Environmental / geographic** | `preci`, `LAI`, `Temp`, `Latitude`, `Longitude`, `rain_weekly_mm`, `rain_deviation`, `rain_rfs` |
| **Categorical** | `state_enc`, `district_enc` (label-encoded), `is_malaria` (binary disease flag) |

### 3. Temporal Train / Calibration / Test Split
A strict temporal split — no shuffling — is used to prevent data leakage:

| Split | Years | Purpose |
|---|---|---|
| Train | 2009 – 2018 | Model fitting |
| Calibration | 2019 – 2020 | Conformal score computation |
| Test | 2021 – 2022 | Final held-out evaluation |

### 4. Models
Two regressors are trained and evaluated; the lower-MAE model is selected for conformal wrapping:

- **XGBoost** — 600 estimators, depth 6, learning rate 0.05, L1/L2 regularisation
- **Random Forest** — 400 estimators, depth 12, minimum 3 samples per leaf

Both models target `log(1 + cases)` and metrics are reported on both the log scale and the original case-count scale.

### 5. Conformal Prediction
**Split (inductive) conformal regression** is applied for distribution-free uncertainty quantification:

1. Compute non-conformity scores `s_i = |y_i − ŷ_i|` on the calibration set
2. Derive the conformal quantile with finite-sample correction:
   `q̂ = Quantile(s₁...sₙ, level = ⌈(1−α)(n+1)⌉ / n)`
3. For any test point, the prediction interval is `[ŷ − q̂,  ŷ + q̂]`
4. This guarantees `P(y* ∈ interval) ≥ 1 − α` under exchangeability

**Mondrian (stratified) conformal prediction** is also applied, computing a separate `q̂` per disease (`Dengue`, `Malaria`) to achieve conditional — rather than marginal — coverage per disease class.

---

## 📊 Outputs

| File | Description |
|---|---|
| `evaluation_plots.png` | 2×2 figure: Predicted vs Actual scatter, conformal intervals on 80 test samples, non-conformity score distribution, coverage vs interval-width trade-off across α levels |
| `feature_importance.png` | Top 20 XGBoost features ranked by gain |
| `district_coverage_audit.csv` | Per-district, per-disease empirical coverage and mean interval width — useful for identifying distribution shift |
| `predictions_with_conformal_intervals.csv` | Full test-set predictions with 90% conformal lower/upper bounds and a `within_interval` flag |

---

## 🚀 Getting Started

### Prerequisites
```bash
pip install xgboost scikit-learn pandas numpy matplotlib seaborn
```

### Running the Notebook
1. Place `Final_data.csv` and `daily-rainfall-at-state-level.csv` in the `DATA_DIR` path configured at the top of `app.ipynb` (default: `/kaggle/input/dengue-malaria-india/`).
2. Open and run `app.ipynb` end-to-end. Cells are ordered sequentially and each section is self-contained.

> **Kaggle users**: The notebook is configured to read from `/kaggle/input/dengue-malaria-india/` out of the box.

---

## ⚙️ Configuration

Key constants at the top of `app.ipynb`:

| Constant | Default | Description |
|---|---|---|
| `RANDOM_STATE` | `42` | Seed for reproducibility |
| `COVERAGE` | `0.90` | Target conformal coverage (1 − α) |
| `ALPHA` | `0.10` | Miscoverage level |

---

## 📈 Key Results (example)

- **Best model**: XGBoost (selected by test MAE)
- **Nominal coverage**: 90%
- **Empirical marginal coverage**: ≥ 90% on the 2021–2022 test set
- **Mondrian coverage**: Separate per-disease guarantees for Dengue and Malaria
- A coverage sensitivity sweep across α ∈ [0.05, 0.50] is included to visualise the coverage–interval-width trade-off

---

## 📝 License

See the `LICENSE` file for terms.
