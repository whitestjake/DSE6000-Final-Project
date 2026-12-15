
"""
verify_qcew_totals.py - Task 3 check against official BLS national totals.

Downloads the pre-computed U.S. rows (area_fips == 'US000') from the same QCEW
endpoints fetch_bls_data.py uses, and compares them with the employment-weighted
weekly wage we get by summing our cleaned county rows (50 states + DC).

Run AFTER clean.py:   python verify_qcew_totals.py
Output:               processed/qcew_us000_check.csv

Why the numbers differ slightly: counties with suppressed data (disclosure_code 'N')
were dropped from bls_qcew_county.csv, but BLS still counts them in US000.
employment_coverage_pct shows how much of U.S. employment our county rows capture.
"""

import io
from pathlib import Path

import pandas as pd

from fetch_bls_data import HEADERS, QCEW_INDUSTRIES, BLSFeedError, create_session

YEAR = 2024
OUT = Path("processed")


def fetch_us000(session, code: str) -> pd.Series:
    url = f"https://data.bls.gov/cew/data/api/{YEAR}/a/industry/{code}.csv"
    resp = session.get(url, headers=HEADERS, timeout=60)
    if resp.status_code != 200 or "html" in resp.headers.get("Content-Type", "").lower():
        raise BLSFeedError(f"HTTP {resp.status_code} fetching {url}")
    df = pd.read_csv(io.StringIO(resp.text), dtype={"area_fips": str}, low_memory=False)
    # Total, all ownerships = agglvl 10 / own 0; private sector by NAICS sector = agglvl 14 / own 5
    agglvl, own = (10, 0) if code == "10" else (14, 5)
    row = df[(df["area_fips"] == "US000") & (df["agglvl_code"] == agglvl) & (df["own_code"] == own)]
    if row.empty:
        raise BLSFeedError(f"No US000 row (agglvl {agglvl}, own {own}) in {url}")
    return row.iloc[0]


def main() -> None:
    counties = pd.read_parquet(OUT / "qcew_county_clean.parquet")
    counties = counties[counties["is_50_states_dc"]]

    rows = []
    with create_session() as session:
        for code, label in QCEW_INDUSTRIES.items():
            print(f"  Fetching US000 for {label}...")
            us = fetch_us000(session, code)
            sub = counties[counties["industry_label"] == label]
            our_emp = sub["annual_avg_emplvl"].sum()
            our_wkly = sub["total_annual_wages"].sum() / (52 * our_emp)
            bls_emp = float(us["annual_avg_emplvl"])
            bls_wkly = float(us["annual_avg_wkly_wage"])
            rows.append({
                "industry_label": label,
                "our_weighted_avg_wkly": round(our_wkly, 2),
                "bls_us000_avg_wkly": bls_wkly,
                "diff_dollars": round(our_wkly - bls_wkly, 2),
                "diff_pct": round(100 * (our_wkly - bls_wkly) / bls_wkly, 2),
                "our_employment": int(our_emp),
                "bls_employment": int(bls_emp),
                "employment_coverage_pct": round(100 * our_emp / bls_emp, 2),
            })

    check = pd.DataFrame(rows)
    check.to_csv(OUT / "qcew_us000_check.csv", index=False)
    print("\n" + check.to_string(index=False))


if __name__ == "__main__":
    main()
