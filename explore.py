
import pandas as pd

ts = pd.read_csv("data/bls_timeseries.csv", parse_dates=["date"])
qcew = pd.read_csv("data/bls_qcew_county.csv", dtype={"area_fips": str})
msa = pd.read_csv("data/bls_oews_msa.csv", dtype={"area": str}, low_memory=False)
nat = pd.read_csv("data/bls_oews_national.csv", low_memory=False)

for name, df in [("timeseries", ts), ("qcew", qcew), ("oews_msa", msa), ("oews_nat", nat)]:
    print(f"\n=== {name}: {df.shape[0]:,} rows x {df.shape[1]} cols ===")
    print(df.head(3).to_string())

print("\n--- Time series: missing values by metric ---")
print(ts[ts["value"].isna()][["metric", "date", "footnotes"]].to_string())

print("\n--- QCEW: industries and rows per industry ---")
print(qcew["industry_label"].value_counts())

print("\n--- QCEW: non-county FIPS (ending 000/999) still present? ---")
print(qcew["area_fips"].str.contains(r"(000|999)$").sum())

print("\n--- OEWS national: o_group levels ---")
print(nat["o_group"].value_counts())

print("\n--- OEWS national: missing wage values ---")
print(nat[["h_median", "a_median", "a_pct10", "a_pct90", "a_mean"]].isna().sum())

