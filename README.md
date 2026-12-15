
# Group 9: Inflation vs. Paychecks - U.S. Labor Market Data Story

An interactive Plotly Dash app that asks whether U.S. paychecks kept up with prices from 2015 to 2025, and how pay differs across industries, places and occupations. Built on official U.S. Bureau of Labor Statistics (BLS) data for DSE6000.

### Access the live project:
#### [Group 9: Inflation vs. Paychecks live app](https://inflation-paychecks-681705042449.us-central1.run.app/)

**Team:**  Jacob White, Malak Amireh, Justin Krause

---

## Research questions

1. Have private-sector paychecks kept pace with overall inflation, and with essentials like shelter, food and energy, since 2019?
2. When did real (inflation-adjusted) wages fall, and how does that line up with labor-market tightness (quits, openings, layoffs)?
3. Did the 2021–2023 inflation surge raise all price categories evenly?
4. Does the headline "typical worker" wage overstate what the typical *place* pays? (weighted vs. unweighted wages)
5. Which occupations and metro areas offer the most room for pay to outrun inflation?

---

## Data sources

All data come from the BLS and are downloaded by `fetch_bls_data.py`.

| File (in `data/`) | BLS program | Coverage |
|---|---|---|
| `bls_timeseries.csv` | CPI-U, CES, CPS, JOLTS (BLS Public Data API) | 12 monthly national series, Jan 2015 – Dec 2025 |
| `bls_qcew_county.csv` | QCEW | County employment and wages for 5 private-sector industries + all-industry total, 2024 annual averages |
| `bls_oews_msa.csv` | OEWS | Occupational wages by metropolitan and nonmetropolitan area, May 2024 |
| `bls_oews_national.csv` | OEWS | National occupational wages and percentiles, May 2024 |

---

## Repository structure

```
DSE6000-Final-Project/
├── fetch_bls_data.py          # 1. Downloads raw BLS data into data/
├── clean.py                   # 2. Cleaning + feature engineering (Task 2) and weighted vs. unweighted wages (Task 3)
├── verify_qcew_totals.py      # 3. Checks our Task 3 numbers against official BLS U.S. totals
├── train_model.py             # 4. Trains and compares regression + classification models (Task 5)
├── charts.py                  # All chart functions (shared by the notebook and the app)
├── predict.py                 # Loads trained models; prediction + model-evaluation charts
├── charts_preview.ipynb       # Optional: preview every chart in a notebook
├── app.py                     # 5. The Dash app
├── assets/                    # CSS + county GeoJSON (served by Dash)
├── data/                      # Raw CSVs (created by step 1; not deployed)
├── processed/                 # Clean Parquet files + cleaning_log.csv (created by step 2)
├── models/                    # Trained models + model_report.json (created by step 4)
├── requirements.txt           # Packages the deployed app needs
├── Procfile                   # Tells Cloud Run how to start the app (gunicorn)
├── .python-version            # Python version for Cloud Run (3.13)
└── .gcloudignore              # Files NOT uploaded to Cloud Run
```

---

## Setup

Requires **Python 3.10 or newer** (developed on 3.12; deployed on 3.13).

### 1. Clone the repository

```bash
git clone https://github.com/<whitestjake>/DSE6000-Final-Project.git
cd DSE6000-Final-Project
```

### 2. Create and activate a virtual environment

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install packages

```bash
pip install -r requirements.txt
pip install requests openpyxl                 # needed to download the data
pip install plotly nbformat ipykernel         # optional: only for charts_preview.ipynb
```

> Do not regenerate `requirements.txt` with `pip freeze`. It is kept minimal on purpose: a frozen list pulls in Windows-only packages (e.g. `pywinpty`) that fail to install on Cloud Run's Linux servers.

### 4. Get a BLS API key (recommended)

The data script works without a key, but a free key raises the BLS limits from 25 to 500 queries per day and allows longer date ranges per request.

1. Register at **https://data.bls.gov/registrationEngine/**
2. Activate the key using the link BLS emails to you.
3. Set it as an environment variable in the **same terminal** you will run the scripts from:

**Windows (PowerShell), current terminal only**
```powershell
$env:BLS_API_KEY="your-key-here"
```

**Windows (PowerShell), permanent** (then close and reopen VS Code / the terminal)
```powershell
setx BLS_API_KEY "your-key-here"
```

**macOS / Linux**
```bash
export BLS_API_KEY="your-key-here"
```

Check it is set:
```powershell
python -c "import os; print('Key found' if os.getenv('BLS_API_KEY') else 'No key')"
```

Never commit your key to the repository.

---

## Run order

Run every command from the project root (the folder containing `app.py`).

| Step | Command | What it does | Output |
|---|---|---|---|
| 1 | `python fetch_bls_data.py` | Downloads the four BLS datasets (a few minutes) | `data/*.csv` |
| 2 | `python clean.py` | Cleans data, engineers features, computes Task 3 | `processed/*.parquet`, `processed/cleaning_log.csv` |
| 3 | `python verify_qcew_totals.py` | Compares Task 3 results to official BLS U.S. totals (needs internet) | `processed/qcew_us000_check.csv` |
| 4 | `python train_model.py` | Trains, cross-validates and compares 2 regression + 2 classification models | `models/` |
| 5 | `python app.py` | Starts the dashboard at http://127.0.0.1:8050 | — |

Optional: open `charts_preview.ipynb` in VS Code or Jupyter and **Run All** to see every chart outside the app.

If you change the data (step 1 or 2), rerun the later steps and restart the app; the app caches data in memory.

---

## Data cleaning & preparation (Task 2)

`fetch_bls_data.py` already drops `M13` annual averages, converts OEWS suppression symbols (`*`, `#`, `**`) to missing values, and removes QCEW rows marked `N` (suppressed). `clean.py` then performs the steps below. Every step is also written, with row counts, to `processed/cleaning_log.csv` and shown on the app's **Data & Methods** tab.

### Data acquisition fix
**OEWS metro file read only one of two spreadsheets.** The BLS metro zip (`oesm24ma.zip`) contains two files: metropolitan areas (MSA) and nonmetropolitan areas ("balance of state"). The original script read only the first file, which was the nonmetro one, so no real metro areas were loaded. We changed `fetch_oews_zip()` to read and combine every data spreadsheet in the zip.

### Time series (`bls_timeseries.csv`: 1,584 rows = 12 series × 132 months)

1. **Dates and duplicates.** Converted `date` to `datetime64` and sorted each series chronologically; checked for duplicate metric–month rows (none found).
2. **Missing values: October 2025.** Six values are missing for **2025-10-01**: all five CPI series and the unemployment rate. The BLS footnote reads *"Data unavailable due to the 2025 lapse in appropriations."* We **kept them as missing** instead of forward-filling or interpolating, because filling would invent data. All percentage changes use `pct_change(..., fill_method=None)`, so the gap is never filled silently. As a result, November 2025's month-over-month change is also missing, because its prior month is missing. Charts label the gap ("n/a" cells, gray bands).
3. **Reshaping (long → wide).** Pivoted from one row per metric-month to one row per month with one column per metric, reindexed to a complete monthly calendar.
4. **Feature engineering.**
   - `Real_Wage = Avg_Hourly_Earnings_Private × (CPI Jan-2019 / CPI month)`, in January 2019 dollars (missing wherever CPI is missing)
   - `quits_to_layoffs = JOLTS_Quits_k / JOLTS_Layoffs_Discharges_k` (above 1 = workers quitting faster than being laid off)
5. **Mixed units.** The raw `value` column mixes dollars, percentages, thousands of workers and index points, so it is never plotted on a shared axis. We added `index_2019` (Jan 2019 = 100), `yoy_pct` (12-month % change) and `mom_pct` (1-month % change). Charts either re-index to the start of the selected window or use separate y-axes (small multiples).
6. **Calendar features.** Added numeric `year` and `month` (1–12, so heatmaps sort Jan→Dec rather than alphabetically) and period labels: 2015–2019 pre-pandemic, 2020 shock, 2021–2023 inflation surge, 2024–2025 cooling.

### QCEW county wages (`bls_qcew_county.csv`)

7. **FIPS codes as text.** Loaded `area_fips` as a string and zero-padded to 5 characters so `"01001"` never becomes `1001`; this is required to join with the county map.
8. **Non-county rows.** Dropped statewide and "unknown county" rows whose FIPS ends in `000` or `999`, using the end-anchored regex `(?:000|999)$`: **233 rows removed (15,896 → 15,663)**.
9. **Territories.** Derived `state_fips` (first 2 digits) and `state_abbr`. Puerto Rico (72) and the Virgin Islands (78) are kept but flagged (`is_50_states_dc = False`) and excluded from maps and from the Task 3 national summary, to match BLS U.S. totals.
10. **Zero / non-positive values.** Removed rows with zero, negative or missing employment, establishments or wages before computing ratios or log scales (none found in this extract).
11. **Labels and features.** Readable `industry_display` names (underscores removed); `workers_per_estab = annual_avg_emplvl / annual_avg_estabs`; counties above the 99th percentile of workplace size or weekly wage within their industry are **flagged, not dropped** (small-area outliers such as a county with one large facility).

### OEWS occupational wages (`bls_oews_national.csv`, `bls_oews_msa.csv`)

12. **SOC hierarchy (`o_group`) filtering.** The tables mix `total`, `major`, `minor`, `broad` and `detailed` rows. We kept **only `detailed`** rows (831 of 1,403 national rows) so aggregate rows are never ranked alongside, or double counted with, individual jobs. The `major` rows are used only to name each 2-digit SOC family (e.g. `15` → Computer and Mathematical).
13. **OEWS suppression and top-coding.**
    - Jobs without a standard 2,080-hour year (e.g. teachers, pilots) have missing hourly wages, so **all comparisons use annual columns**, and these jobs are flagged (`hourly_wage_missing`).
    - Very high-paid jobs (e.g. surgeons) hit the BLS top-coding ceiling and have a missing 90th percentile. These are flagged (`a_pct90_topcoded`) and **excluded from spread metrics rather than imputed**.
    - Many metro rows lack `tot_emp` or `loc_quotient`; these are excluded only from the charts that need those columns.
14. **Feature engineering.** `spread_ratio = a_pct90 / a_pct10`, `dollar_gap = a_pct90 − a_pct10`, `pay_skew = (a_mean − a_median) / a_median`; `", All Other"` title suffixes rewritten as `" (Other)"`.
15. **Metro cleaning.**
    - Nonmetropolitan areas flagged (`is_nonmetro`).
    - Long names shortened ("San Jose-Sunnyvale-Santa Clara, CA" → "San Jose, CA").
    - An employment floor (`tot_emp ≥ 500` by default, adjustable in the app) keeps tiny metros from producing extreme location quotients.
16. **Metro Pay Premium.** Joined metro rows to national detailed rows on `occ_code`: `premium = 100 × (a_median_msa − a_median_nat) / a_median_nat`.

---

## Task 3: Typical county vs. typical worker

After removing `Total_All_Industries`, non-county rows and territories, we compared each industry's **unweighted county median** weekly wage (every county counts once) with its **employment-weighted average** (every worker counts once: total payroll ÷ (52 × total employment)).

| Industry | County median ($/wk) | Worker-weighted avg ($/wk) | Gap |
|---|---|---|---|
| Information (Tech & Media) | 1,238 | 3,394 | +174% |
| Accommodation & Food Services | 412 | 574 | +39% |
| Manufacturing | 1,212 | 1,631 | +35% |
| Retail Trade | 642 | 799 | +25% |
| Healthcare & Social Assistance | 1,033 | 1,250 | +21% |

Information shows the largest gap because its jobs are concentrated in a few very high-paying counties (tech hubs), which dominate the weighted average.

**Check against official BLS totals** (`verify_qcew_totals.py`): our weighted averages are within about 2% of the published U.S. (`US000`) figures for every industry. The small differences come from counties BLS suppressed for confidentiality: they are missing from the county file but included in the national total. Coverage ranges from about 87% of U.S. employment (Information) to about 99% (Retail).

---

## Dashboard

| Tab | Charts |
|---|---|
| Paychecks vs. Prices | Summary cards; indexed multi-series line chart; real-wage diverging bar chart; slopegraph |
| Labor Market | Grouped bar chart (JOLTS); small multiples (faceted lines); calendar heatmap |
| Industries & Places | County choropleth map; violin + box plot with weighted-average markers; 50-state scatter vs. y = x (Task 3); histogram with marginal box plots |
| Occupations | Range (dumbbell) plot; metro bubble scatter |
| Predict | Live prediction inputs; model comparison tables; actual-vs-predicted plot; ROC curves; confusion matrix; feature importance |
| Data & Methods | Task 3 tables; check against BLS totals; full cleaning log |

Every chart is connected to Dash controls (dropdowns, sliders, checklists or radio buttons), uses a colorblind-safe (Okabe-Ito) palette, and carries a BLS source caption.

---

## Predictive modeling (Task 5)

Both models use the cleaned QCEW county data (one row per county × industry) and the same four inputs: **industry, state, county employment (log) and workers per establishment (log)**. Wage-derived columns (`total_annual_wages`, `avg_annual_pay`) are excluded to prevent target leakage. Data is split 80/20 (stratified); the winner is chosen by **5-fold cross-validation on the training set**, and the test set is used only for final reporting.

**Regression: predict a county's average weekly wage**

| Model | CV RMSE (log $) | Test RMSE ($/wk) | Test MAE ($/wk) | Test R² |
|---|---|---|---|---|
| Ridge regression | 0.227 | 333 | 160 | 0.595 |
| **Gradient boosting (winner)** | **0.215** | **309** | **149** | **0.653** |

**Classification: does the county pay above its industry's median?**

| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic regression | 0.818 | 75.7% | 0.750 | 0.835 |
| **Random forest (winner)** | **0.836** | **77.4%** | **0.764** | **0.853** |

Industry is the strongest predictor of wage level; county employment is the main driver of whether a county beats its industry median. The **Predict** tab runs both winning models live.

---

## Caveats

- **Average hourly earnings** (CES) is a pre-tax average across private-sector payroll workers. It excludes benefits, irregular bonuses, government workers and the self-employed, and it can rise when low-wage workers lose jobs (as in 2020), a composition effect rather than raises.
- **CPI-U** reflects a typical urban basket; individual inflation varies (e.g. renters vs. homeowners).
- **Suppressed data:** some counties and occupation–area combinations are withheld by BLS for confidentiality, so maps and distributions have gaps.

---

## Deployment (Google Cloud Run)

From the project root, with the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install) installed and signed in:

```powershell
gcloud config set project YOUR_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com
gcloud run deploy inflation-paychecks --source . --region us-central1 --allow-unauthenticated --memory 1Gi
```

Notes:
- `.gcloudignore` keeps the virtual environment and raw `data/` out of the upload; check what will be uploaded with `gcloud meta list-files-for-upload`.
- `.python-version` pins Python **3.13** (the Cloud Run builder offers 3.13+).
- `scikit-learn` in `requirements.txt` is pinned to the version used to train the models, since saved models should be loaded with the same version.
- Redeploy with the same command after any change; the URL stays the same.

---

*Source: U.S. Bureau of Labor Statistics. QCEW 2024, OEWS May 2024; CPI, CES, CPS and JOLTS monthly series 2015–2025.*