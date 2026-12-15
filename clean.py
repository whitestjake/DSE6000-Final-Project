
"""
clean.py - Task 2 (audit, clean & prepare) and Task 3 (weighted vs. unweighted wages)
for the BLS "Inflation vs. Paychecks" Dash project.

Reads the raw CSVs that fetch_bls_data.py writes to data/ and saves analysis-ready
Parquet files to processed/, plus processed/cleaning_log.csv, a step-by-step record
of every cleaning decision (row counts included) that the Dash app can show on a
"Data Preparation" tab.

Run from the project folder:   python clean.py
Requires:                      pip install pandas pyarrow
"""

from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data")
OUT = Path("processed")

BASELINE_DATE = pd.Timestamp("2019-01-01")  # shared pre-pandemic baseline (index = 100)
MIN_MSA_EMP = 500                           # employment floor for MSA scatter plots

LOG: list[dict] = []


def log_step(dataset: str, step: str, detail: str,
             rows_before: int | None = None, rows_after: int | None = None) -> None:
    """Record one cleaning decision so it can be shown in the app and the write-up."""
    LOG.append({
        "step_no": len(LOG) + 1,
        "dataset": dataset,
        "step": step,
        "detail": detail,
        "rows_before": rows_before,
        "rows_after": rows_after,
    })
    counts = f" [{rows_before:,} -> {rows_after:,} rows]" if rows_before is not None else ""
    print(f"  {len(LOG):>2}. ({dataset}) {step}{counts}")


# ------------------------------------------------------------------------------
# Lookups
# ------------------------------------------------------------------------------
METRIC_UNITS = {
    "CPI_All_Items": "Index (1982-84 = 100)",
    "CPI_Core_Ex_Food_Energy": "Index (1982-84 = 100)",
    "CPI_Food": "Index (1982-84 = 100)",
    "CPI_Shelter": "Index (1982-84 = 100)",
    "CPI_Energy": "Index (1982-84 = 100)",
    "Total_Nonfarm_Payrolls_k": "Thousands of jobs",
    "Avg_Hourly_Earnings_Private": "Dollars per hour",
    "Unemployment_Rate_Pct": "Percent",
    "JOLTS_Job_Openings_k": "Thousands",
    "JOLTS_Hires_k": "Thousands",
    "JOLTS_Quits_k": "Thousands",
    "JOLTS_Layoffs_Discharges_k": "Thousands",
    "Real_Wage": "Dollars per hour (Jan 2019 dollars)",
    "quits_to_layoffs": "Ratio",
}

METRIC_LABELS = {
    "CPI_All_Items": "CPI: All Items",
    "CPI_Core_Ex_Food_Energy": "CPI: Core (ex. Food & Energy)",
    "CPI_Food": "CPI: Food",
    "CPI_Shelter": "CPI: Shelter",
    "CPI_Energy": "CPI: Energy",
    "Total_Nonfarm_Payrolls_k": "Total Nonfarm Payrolls",
    "Avg_Hourly_Earnings_Private": "Avg Hourly Earnings (Private)",
    "Unemployment_Rate_Pct": "Unemployment Rate",
    "JOLTS_Job_Openings_k": "Job Openings",
    "JOLTS_Hires_k": "Hires",
    "JOLTS_Quits_k": "Quits",
    "JOLTS_Layoffs_Discharges_k": "Layoffs & Discharges",
    "Real_Wage": "Real Hourly Earnings",
    "quits_to_layoffs": "Quits-to-Layoffs Ratio",
}

INDUSTRY_DISPLAY = {
    "Total_All_Industries": "All Industries (Total)",
    "Manufacturing": "Manufacturing",
    "Retail_Trade": "Retail Trade",
    "Information_Tech_Media": "Information (Tech & Media)",
    "Healthcare_Social_Assistance": "Healthcare & Social Assistance",
    "Accommodation_Food_Services": "Accommodation & Food Services",
}

STATE_FIPS = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA", "08": "CO", "09": "CT",
    "10": "DE", "11": "DC", "12": "FL", "13": "GA", "15": "HI", "16": "ID", "17": "IL",
    "18": "IN", "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME", "24": "MD",
    "25": "MA", "26": "MI", "27": "MN", "28": "MS", "29": "MO", "30": "MT", "31": "NE",
    "32": "NV", "33": "NH", "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI", "45": "SC", "46": "SD",
    "47": "TN", "48": "TX", "49": "UT", "50": "VT", "51": "VA", "53": "WA", "54": "WV",
    "55": "WI", "56": "WY", "72": "PR", "78": "VI",
}


def regime(year: int) -> str:
    """Economic period labels used for regime comparisons (Task 1 hint)."""
    if year <= 2019:
        return "2015-2019 Pre-pandemic"
    if year == 2020:
        return "2020 Pandemic shock"
    if year <= 2023:
        return "2021-2023 Inflation surge"
    return "2024-2025 Cooling"


# ------------------------------------------------------------------------------
# 1. Time series (CPI, CES, unemployment, JOLTS)
# ------------------------------------------------------------------------------
def clean_timeseries() -> None:
    ds = "timeseries"
    ts = pd.read_csv(RAW / "bls_timeseries.csv", parse_dates=["date"])

    # Step: dates & duplicates
    n0 = len(ts)
    ts = (ts.drop_duplicates(subset=["metric", "date"])
            .sort_values(["metric", "date"])
            .reset_index(drop=True))
    log_step(ds, "Parsed dates and removed duplicate metric-month rows",
             "Converted 'date' to datetime64 and sorted chronologically per metric "
             "(M13 annual averages were already dropped by fetch_bls_data.py).",
             n0, len(ts))

    # Step: missing values (2025 lapse in appropriations)
    missing = ts[ts["value"].isna()]
    gap_dates = sorted(missing["date"].dt.strftime("%Y-%m").unique())
    footnote = (missing["footnotes"].dropna().str.rstrip(".").iloc[0]
                if missing["footnotes"].notna().any() else "no footnote")
    log_step(ds, "Kept missing values as NaN (no forward-fill or interpolation)",
             f"{len(missing)} values missing on {', '.join(gap_dates) or 'no dates'} for "
             f"{', '.join(sorted(missing['metric'].unique()))}. BLS footnote: '{footnote}'. "
             "Filling would invent data, so these stay NaN, % changes use fill_method=None, "
             "and charts annotate the gap.")

    # Step: reshape long -> wide on a complete monthly calendar
    wide = ts.pivot(index="date", columns="metric", values="value").sort_index()
    full_index = pd.date_range(wide.index.min(), wide.index.max(), freq="MS", name="date")
    absent_months = full_index.difference(wide.index)
    wide = wide.reindex(full_index)
    log_step(ds, "Reshaped long-to-wide (one row per month, one column per metric)",
             f"{wide.shape[0]} months x {wide.shape[1]} metrics; reindexed to a complete "
             f"monthly calendar ({len(absent_months)} months were entirely absent).")

    # Step: feature engineering
    if BASELINE_DATE not in wide.index or pd.isna(wide.loc[BASELINE_DATE, "CPI_All_Items"]):
        raise ValueError(f"Baseline month {BASELINE_DATE:%Y-%m} has no CPI_All_Items value.")
    base_cpi = wide.loc[BASELINE_DATE, "CPI_All_Items"]
    wide["Real_Wage"] = wide["Avg_Hourly_Earnings_Private"] * base_cpi / wide["CPI_All_Items"]
    wide["quits_to_layoffs"] = wide["JOLTS_Quits_k"] / wide["JOLTS_Layoffs_Discharges_k"]
    log_step(ds, "Engineered Real_Wage and quits_to_layoffs",
             f"Real_Wage = Avg_Hourly_Earnings_Private x (CPI Jan-2019 / CPI month), in Jan-2019 "
             f"dollars (base CPI = {base_cpi:.3f}); it is NaN wherever CPI is missing. "
             "quits_to_layoffs = JOLTS_Quits_k / JOLTS_Layoffs_Discharges_k (>1 = tight market).")

    # Step: rescale mixed units (index to baseline, YoY %, MoM %)
    metrics = list(wide.columns)
    indexed = wide[metrics].div(wide.loc[BASELINE_DATE, metrics]) * 100
    yoy = wide[metrics].pct_change(12, fill_method=None) * 100
    mom = wide[metrics].pct_change(1, fill_method=None) * 100
    log_step(ds, "Rescaled mixed units for plotting",
             "The raw 'value' column mixes dollars, %, thousands and index points, so we added "
             "index_2019 (Jan 2019 = 100), yoy_pct (12-month % change) and mom_pct "
             "(1-month % change), all with fill_method=None so gaps are never silently filled. "
             "Note: Nov-2025 MoM is also NaN because its prior month is missing.")

    # Long output (good for px.line(color='metric') and faceting)
    def melt(frame: pd.DataFrame, name: str) -> pd.DataFrame:
        return frame.reset_index().melt(id_vars="date", var_name="metric", value_name=name)

    long = (melt(wide[metrics], "value")
            .merge(melt(indexed, "index_2019"), on=["date", "metric"])
            .merge(melt(yoy, "yoy_pct"), on=["date", "metric"])
            .merge(melt(mom, "mom_pct"), on=["date", "metric"]))
    long["year"] = long["date"].dt.year
    long["month"] = long["date"].dt.month  # numeric 1..12 so heatmaps sort correctly
    long["regime"] = long["year"].map(regime)
    long["unit"] = long["metric"].map(METRIC_UNITS)
    long["label"] = long["metric"].map(METRIC_LABELS).fillna(long["metric"].str.replace("_", " "))
    long["is_data_gap"] = long["value"].isna()
    long = long.sort_values(["metric", "date"]).reset_index(drop=True)

    # Wide output (good for scatter plots, modeling, slopegraphs)
    wide_out = wide.copy()
    for m in metrics:
        wide_out[f"{m}_yoy_pct"] = yoy[m]
        wide_out[f"{m}_mom_pct"] = mom[m]
    wide_out = wide_out.reset_index()
    wide_out.insert(1, "year", wide_out["date"].dt.year)
    wide_out.insert(2, "month", wide_out["date"].dt.month)
    wide_out.insert(3, "regime", wide_out["year"].map(regime))
    wide_out.insert(4, "has_data_gap", wide[metrics].isna().any(axis=1).to_numpy())

    long.to_parquet(OUT / "timeseries_long.parquet", index=False)
    wide_out.to_parquet(OUT / "timeseries_wide.parquet", index=False)


# ------------------------------------------------------------------------------
# 2. QCEW county wages + Task 3 (weighted vs. unweighted)
# ------------------------------------------------------------------------------
def wage_gap_summary(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Typical county (unweighted median) vs. typical worker (employment-weighted average)."""
    out = (df.groupby(keys, observed=True)
             .agg(n_counties=("area_fips", "nunique"),
                  total_employment=("annual_avg_emplvl", "sum"),
                  total_annual_wages=("total_annual_wages", "sum"),
                  unweighted_median_wkly=("annual_avg_wkly_wage", "median"),
                  unweighted_mean_wkly=("annual_avg_wkly_wage", "mean"))
             .reset_index())
    out["weighted_avg_wkly"] = out["total_annual_wages"] / (52 * out["total_employment"])
    out["gap_dollars"] = out["weighted_avg_wkly"] - out["unweighted_median_wkly"]
    out["gap_pct"] = 100 * out["gap_dollars"] / out["unweighted_median_wkly"]
    return out


def clean_qcew() -> None:
    ds = "qcew_county"
    q = pd.read_csv(RAW / "bls_qcew_county.csv",
                    dtype={"area_fips": str, "industry_code": str}, low_memory=False)

    # Step: FIPS as zero-padded strings
    q["area_fips"] = q["area_fips"].astype(str).str.strip().str.zfill(5)
    log_step(ds, "Loaded area_fips as 5-character strings",
             "Read area_fips as str and zero-padded to 5 characters so '01001' never becomes 1001; "
             "required for joining to the county GeoJSON.")

    # Step: drop non-county rows
    n0 = len(q)
    non_county = q["area_fips"].str.contains(r"(?:000|999)$", regex=True)
    q = q[~non_county].copy()
    log_step(ds, "Dropped statewide / unknown-county rows (FIPS ending in 000 or 999)",
             f"Removed {int(non_county.sum())} rows using the end-anchored regex (?:000|999)$.",
             n0, len(q))

    # Step: state codes & territory flag
    q["state_fips"] = q["area_fips"].str[:2]
    q["state_abbr"] = q["state_fips"].map(STATE_FIPS)
    q["is_50_states_dc"] = q["state_fips"] <= "56"
    n_terr = int((~q["is_50_states_dc"]).sum())
    log_step(ds, "Flagged territories (Puerto Rico 72, Virgin Islands 78)",
             f"Added state_fips/state_abbr from the first 2 FIPS digits. {n_terr} territory rows are "
             "kept but flagged (is_50_states_dc = False) and excluded from maps and from the "
             "national Task 3 summary, which mirrors BLS U.S. totals (50 states + DC).")

    # Step: guard against zero / non-positive values
    n0 = len(q)
    num_cols = ["annual_avg_estabs", "annual_avg_emplvl", "total_annual_wages", "annual_avg_wkly_wage"]
    for c in num_cols:
        q[c] = pd.to_numeric(q[c], errors="coerce")
    q = q[(q[num_cols] > 0).all(axis=1)].copy()
    log_step(ds, "Removed rows with zero, negative or missing employment / wages",
             "Guards ratios (workers_per_estab) and log scales against division by zero.",
             n0, len(q))

    # Step: labels & features
    q["industry_display"] = q["industry_label"].map(INDUSTRY_DISPLAY).fillna(
        q["industry_label"].str.replace("_", " "))
    q["workers_per_estab"] = q["annual_avg_emplvl"] / q["annual_avg_estabs"]
    for col in ["workers_per_estab", "annual_avg_wkly_wage"]:
        p99 = q.groupby("industry_label")[col].transform(lambda s: s.quantile(0.99))
        q[f"{col}_top1pct"] = q[col] > p99
    log_step(ds, "Cleaned industry labels, engineered workers_per_estab, flagged outliers",
             "industry_display replaces underscores with readable names; workers_per_estab = "
             "annual_avg_emplvl / annual_avg_estabs; counties above the 99th percentile of "
             "workers_per_estab or weekly wage within their industry are flagged (not dropped) "
             "so charts can annotate them.")

    q.to_parquet(OUT / "qcew_county_clean.parquet", index=False)

    # ---- Task 3: typical county vs. typical worker ----
    sectors = q[(q["industry_label"] != "Total_All_Industries") & q["is_50_states_dc"]]
    national = wage_gap_summary(sectors, ["industry_label", "industry_display"])
    national = national.sort_values("gap_pct", ascending=False)
    by_state = wage_gap_summary(sectors, ["state_abbr", "industry_label", "industry_display"])
    log_step("task3", "Computed unweighted county median vs. employment-weighted average",
             "Excludes Total_All_Industries, non-county rows and territories. weighted_avg_wkly = "
             "sum(total_annual_wages) / (52 x sum(annual_avg_emplvl)). Also computed per state "
             "for the 50-state scatter vs. the y = x line.")

    national.to_parquet(OUT / "qcew_industry_wage_gap.parquet", index=False)
    by_state.to_parquet(OUT / "qcew_state_industry_wage_gap.parquet", index=False)

    print("\n  Task 3 - typical county vs. typical worker (weekly wage):")
    show = national[["industry_display", "n_counties", "unweighted_median_wkly",
                     "weighted_avg_wkly", "gap_dollars", "gap_pct"]].round(1)
    print(show.to_string(index=False))
    print()


# ------------------------------------------------------------------------------
# 3. OEWS occupational wages (national + metro)
# ------------------------------------------------------------------------------
def short_area_name(title: str) -> str:
    """'San Jose-Sunnyvale-Santa Clara, CA' -> 'San Jose, CA'."""
    if not isinstance(title, str):
        return title
    if "nonmetropolitan area" in title.lower():
        return title.replace(" nonmetropolitan area", " (nonmetro)")
    if "," not in title:
        return title
    place, states = title.rsplit(",", 1)
    return f"{place.split('-')[0].strip()}, {states.strip().split('-')[0]}"


def add_wage_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hourly_wage_missing"] = df["h_median"].isna() & df["a_median"].notna()
    df["a_pct90_topcoded"] = df["a_pct90"].isna() & df["a_pct75"].notna()
    valid_p10 = df["a_pct10"] > 0
    df["spread_ratio"] = np.where(valid_p10, df["a_pct90"] / df["a_pct10"], np.nan)
    df["dollar_gap"] = df["a_pct90"] - df["a_pct10"]
    df["pay_skew"] = (df["a_mean"] - df["a_median"]) / df["a_median"]
    df["soc_major"] = df["occ_code"].str[:2]
    df["occ_title_clean"] = df["occ_title"].str.replace(r",\s*All Other$", " (Other)", regex=True)
    return df


def clean_oews() -> None:
    ds = "oews"
    dtypes = {"area": str, "occ_code": str, "prim_state": str}
    nat = pd.read_csv(RAW / "bls_oews_national.csv", dtype=dtypes, low_memory=False)
    msa = pd.read_csv(RAW / "bls_oews_msa.csv", dtype=dtypes, low_memory=False)
    for frame in (nat, msa):
        for c in ["tot_emp", "loc_quotient", "h_median", "a_mean", "a_pct10", "a_pct25",
                  "a_median", "a_pct75", "a_pct90"]:
            if c in frame.columns:
                frame[c] = pd.to_numeric(frame[c], errors="coerce")

    # SOC family names from the 'major' rows (e.g. '15' -> 'Computer and Mathematical')
    majors = nat[nat["o_group"] == "major"]
    soc_family = dict(zip(majors["occ_code"].str[:2],
                          majors["occ_title"].str.replace(r"\s+Occupations$", "", regex=True)))

    # Step: one SOC level only
    n_nat, n_msa = len(nat), len(msa)
    nat = nat[nat["o_group"] == "detailed"].copy()
    msa = msa[msa["o_group"] == "detailed"].copy()
    log_step(ds, "Filtered both OEWS tables to o_group == 'detailed'",
             f"Prevents total/major/minor/broad aggregate rows from being ranked alongside or "
             f"double-counted with individual jobs. National {n_nat:,} -> {len(nat):,}; "
             f"MSA {n_msa:,} -> {len(msa):,} rows.")

    # Step: suppression & top-coding
    nat = add_wage_features(nat)
    msa = add_wage_features(msa)
    for frame in (nat, msa):
        frame["soc_family"] = frame["soc_major"].map(soc_family)
    log_step(ds, "Handled suppressed hourly wages and top-coded annual wages",
             f"National: {int(nat['hourly_wage_missing'].sum())} detailed jobs have annual but no hourly "
             f"wages (non-2,080-hour schedules, e.g. teachers), so all comparisons use annual columns; "
             f"{int(nat['a_pct90_topcoded'].sum())} jobs have a top-coded (NaN) 90th percentile and are "
             "flagged and left out of spread metrics rather than imputed.")

    # Step: features & labels
    log_step(ds, "Engineered spread_ratio, dollar_gap, pay_skew; cleaned titles",
             "spread_ratio = a_pct90 / a_pct10; dollar_gap = a_pct90 - a_pct10; "
             "pay_skew = (a_mean - a_median) / a_median; soc_family from the 2-digit SOC prefix; "
             "', All Other' suffixes rewritten as ' (Other)'.")

    # Step: MSA-specific cleaning
    msa["is_nonmetro"] = msa["area_title"].str.contains("nonmetropolitan", case=False, na=False)
    msa["area_short"] = msa["area_title"].map(short_area_name)
    msa["meets_emp_floor"] = msa["tot_emp"] >= MIN_MSA_EMP
    n_emp_missing = int(msa["tot_emp"].isna().sum())
    n_lq_missing = int(msa["loc_quotient"].isna().sum())
    log_step(ds, "Flagged nonmetro areas, shortened MSA names, applied employment floor",
             f"{int(msa['is_nonmetro'].sum()):,} rows are nonmetropolitan areas (flagged). "
             f"Long names shortened (e.g. 'San Jose-Sunnyvale-Santa Clara, CA' -> 'San Jose, CA'). "
             f"meets_emp_floor = tot_emp >= {MIN_MSA_EMP} to stop tiny MSAs spiking loc_quotient; "
             f"{n_emp_missing:,} rows lack tot_emp and {n_lq_missing:,} lack loc_quotient.")

    # Step: Metro Pay Premium (join MSA to national on occ_code)
    nat_median = nat[["occ_code", "a_median"]].rename(columns={"a_median": "a_median_nat"})
    msa = msa.merge(nat_median, on="occ_code", how="left")
    msa["metro_pay_premium_pct"] = 100 * (msa["a_median"] - msa["a_median_nat"]) / msa["a_median_nat"]
    log_step(ds, "Computed Metro Pay Premium (%)",
             "Joined MSA rows to national detailed rows on occ_code; premium = "
             "100 x (a_median_msa - a_median_nat) / a_median_nat.")

    nat.to_parquet(OUT / "oews_national_detailed.parquet", index=False)
    msa.to_parquet(OUT / "oews_msa_detailed.parquet", index=False)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    print("Cleaning time series...")
    clean_timeseries()
    print("Cleaning QCEW county data...")
    clean_qcew()
    print("Cleaning OEWS occupational data...")
    clean_oews()
    pd.DataFrame(LOG).to_csv(OUT / "cleaning_log.csv", index=False)
    print(f"\nDone. {len(LOG)} documented steps -> {OUT / 'cleaning_log.csv'}")
    for f in sorted(OUT.glob("*")):
        print(f"  {f.name:<40} {f.stat().st_size / 1024:,.0f} KB")


if __name__ == "__main__":
    main()

