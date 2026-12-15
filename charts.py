
"""
charts.py - every chart for the "Inflation vs. Paychecks" Dash story, in one place.

Each function returns a Plotly figure. The notebook (charts_preview.ipynb) calls them
with default arguments; the Dash app will call the same functions with values from
dropdowns and sliders, so the chart code is written once and reused.

Reads the Parquet files written by clean.py (processed/).
"""

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PROCESSED = Path("processed")
GEOJSON_PATH = Path("assets") / "geojson-counties-fips.json"
GEOJSON_URL = "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json"

SOURCE = "Source: U.S. Bureau of Labor Statistics"
GAP_DATE = pd.Timestamp("2025-10-01")

# Okabe-Ito palette: distinguishable with the common forms of color blindness
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#000000", "#F0E442"]
POSITIVE, NEGATIVE, NEUTRAL = "#0072B2", "#D55E00", "#999999"

REGIMES = [  # (start, end, short label) for shaded backgrounds
    ("2015-01-01", "2019-12-31", "Pre-pandemic"),
    ("2020-01-01", "2020-12-31", "2020"),
    ("2021-01-01", "2023-12-31", "Inflation surge"),
    ("2024-01-01", "2025-12-31", "Cooling"),
]

PRICE_METRICS = ["Avg_Hourly_Earnings_Private", "CPI_All_Items", "CPI_Shelter", "CPI_Food", "CPI_Energy"]
JOLTS_METRICS = ["JOLTS_Job_Openings_k", "JOLTS_Hires_k", "JOLTS_Quits_k", "JOLTS_Layoffs_Discharges_k"]
CPI_METRICS = ["CPI_All_Items", "CPI_Core_Ex_Food_Energy", "CPI_Food", "CPI_Shelter", "CPI_Energy"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


# ------------------------------------------------------------------------------
# Data loading & shared styling
# ------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


def load(name: str) -> pd.DataFrame:
    """Return a copy so chart functions can never modify the cached data."""
    return _load(name).copy()


@lru_cache(maxsize=1)
def county_geojson() -> dict:
    """U.S. county shapes keyed by 5-digit FIPS. Downloaded once, then read from assets/."""
    if not GEOJSON_PATH.exists():
        GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(GEOJSON_URL, GEOJSON_PATH)
    with open(GEOJSON_PATH, encoding="latin-1") as f:
        return json.load(f)


def finish(fig: go.Figure, title: str, subtitle: str | None = None,
           height: int = 520, note: str | None = None) -> go.Figure:
    """Apply the shared look: title + subtitle, white template, source caption at the bottom."""
    text = f"<b>{title}</b>"
    if subtitle:
        text += f"<br><span style='font-size:13px;color:#555'>{subtitle}</span>"
    caption = SOURCE + (f". {note}" if note else "")
    fig.update_layout(
        template="plotly_white",
        title=dict(text=text, x=0.01, xanchor="left", y=0.97, yanchor="top"),
        font=dict(family="Arial, sans-serif", size=13),
        height=height,
        margin=dict(t=100, b=95, l=80, r=40),
        hoverlabel=dict(font_size=12),
    )
    fig.add_annotation(text=caption, xref="paper", yref="paper", x=0, y=0,
                       xanchor="left", yanchor="top", yshift=-60, showarrow=False,
                       font=dict(size=11, color="#666"), align="left")
    return fig


def _short(text: str, n: int = 45) -> str:
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


def _add_gap_marker(fig: go.Figure, label: str = "Oct 2025: no data (shutdown)") -> None:
    fig.add_vrect(x0=GAP_DATE - pd.Timedelta(days=15), x1=GAP_DATE + pd.Timedelta(days=15),
                  fillcolor=NEUTRAL, opacity=0.25, line_width=0)
    fig.add_annotation(x=GAP_DATE, y=1, yref="paper", text=label, showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=10, color="#555"))


# ------------------------------------------------------------------------------
# 1. Indexed multi-series line chart
# ------------------------------------------------------------------------------
def indexed_wages_vs_prices(metrics=PRICE_METRICS, start="2019-01-01", end=None) -> go.Figure:
    """Q: Have private-sector wages kept pace with inflation in shelter, food and energy?"""
    start = pd.Timestamp(start)
    d = load("timeseries_long")
    d = d[d["metric"].isin(metrics) & (d["date"] >= start)]
    if end:
        d = d[d["date"] <= pd.Timestamp(end)]

    # Re-index every series to 100 at the first month of the selected window
    base = d.dropna(subset=["value"]).sort_values("date").groupby("metric")["value"].first()
    d["rebased"] = 100 * d["value"] / d["metric"].map(base)

    fig = px.line(d, x="date", y="rebased", color="label",
                  color_discrete_sequence=OKABE_ITO,
                  labels={"date": "", "rebased": f"Index ({start:%b %Y} = 100)", "label": ""})
    fig.update_traces(hovertemplate="%{x|%b %Y}: %{y:.1f}")
    fig.for_each_trace(lambda t: t.update(line_width=4) if "Earnings" in t.name else t.update(line_width=2))
    fig.add_hline(y=100, line_dash="dot", line_color=NEUTRAL)
    if d["date"].min() <= GAP_DATE <= d["date"].max():
        _add_gap_marker(fig)
    fig.update_layout(hovermode="x unified")
    return finish(fig, "Are paychecks keeping up with prices?",
                  f"Average hourly earnings vs. consumer prices, indexed to {start:%B %Y} = 100 "
                  "(above 100 = grew since then)")


# ------------------------------------------------------------------------------
# 2. Grouped bar chart
# ------------------------------------------------------------------------------
def jolts_annual_bars(years=None) -> go.Figure:
    """Q: How did hires, quits and layoffs compare year by year?"""
    w = load("timeseries_wide")
    cols = ["JOLTS_Hires_k", "JOLTS_Quits_k", "JOLTS_Layoffs_Discharges_k"]
    annual = w.groupby("year")[cols].mean().reset_index()
    if years:
        annual = annual[annual["year"].between(*years)]
    annual = annual.melt(id_vars="year", var_name="metric", value_name="thousands")
    annual["metric"] = annual["metric"].map(
        {"JOLTS_Hires_k": "Hires", "JOLTS_Quits_k": "Quits", "JOLTS_Layoffs_Discharges_k": "Layoffs & discharges"})
    annual["millions"] = annual["thousands"] / 1000

    fig = px.bar(annual, x="year", y="millions", color="metric", barmode="group",
                 color_discrete_sequence=[OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[3]],
                 labels={"year": "", "millions": "Average per month (millions)", "metric": ""})
    fig.update_traces(hovertemplate="%{x}: %{y:.2f}M per month")
    fig.update_xaxes(dtick=1)
    return finish(fig, "The Great Resignation in one chart",
                  "Monthly average of JOLTS hires, quits and layoffs by year, total nonfarm")


# ------------------------------------------------------------------------------
# 3. Violin + box with weighted-average marker (also covers Task 3)
# ------------------------------------------------------------------------------
def county_wage_violin(industries=None, states=None, log_x=True) -> go.Figure:
    """Q: How unequal are county weekly wages within each industry? (typical county vs. typical worker)"""
    q = load("qcew_county_clean")
    q = q[(q["industry_label"] != "Total_All_Industries") & q["is_50_states_dc"]]
    if industries:
        q = q[q["industry_label"].isin(industries)]
    if states:
        q = q[q["state_abbr"].isin(states)]

    order = q.groupby("industry_display")["annual_avg_wkly_wage"].median().sort_values().index
    fig = go.Figure()
    for i, ind in enumerate(order):
        sub = q[q["industry_display"] == ind]
        color = OKABE_ITO[i % len(OKABE_ITO)]
        fig.add_trace(go.Violin(
            x=sub["annual_avg_wkly_wage"], y=[ind] * len(sub), name=ind, orientation="h",
            box_visible=True, meanline_visible=False, points="outliers", line_color=color,
            fillcolor=color, opacity=0.55, marker=dict(size=3), showlegend=False,
            hoveron="violins+points", hovertemplate="$%{x:,.0f}/week<extra>" + ind + "</extra>"))
        weighted = sub["total_annual_wages"].sum() / (52 * sub["annual_avg_emplvl"].sum())
        fig.add_trace(go.Scatter(
            x=[weighted], y=[ind], mode="markers", name="Employment-weighted average",
            marker=dict(symbol="diamond", size=13, color="black", line=dict(color="white", width=1.5)),
            showlegend=(i == 0),
            hovertemplate=f"Typical worker: ${weighted:,.0f}/week<extra></extra>"))

    fig.update_xaxes(title="Average weekly wage per county ($" + (", log scale)" if log_x else ")"),
                     type="log" if log_x else "linear", tickprefix="$", tickformat=",.0f")
    if log_x:
        fig.update_xaxes(tickvals=[200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000])
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.02, yanchor="bottom"),
                      violingap=0.25)
    return finish(fig, "The typical county vs. the typical worker",
                  "Each violin = all counties' average weekly wage (box = median and quartiles); "
                  "◆ = employment-weighted average", height=560, note="QCEW 2024, private sector")


# ------------------------------------------------------------------------------
# 4. Range (dumbbell) plot
# ------------------------------------------------------------------------------
def occupation_pay_range(soc_family=None, top_n=20, sort_by="dollar_gap") -> go.Figure:
    """Q: Which occupations have the widest gap between entry-level (10th pct) and senior (90th pct) pay?"""
    n = load("oews_national_detailed").dropna(subset=["a_pct10", "a_median", "a_pct90"])
    if soc_family:
        n = n[n["soc_family"] == soc_family]
    n = n.nlargest(top_n, sort_by).sort_values(sort_by)
    n["label"] = n["occ_title_clean"].map(_short)
    dupes = n["label"].duplicated(keep=False)  # keep labels unique after shortening
    n.loc[dupes, "label"] = n.loc[dupes, "label"] + " (" + n.loc[dupes, "occ_code"] + ")"

    seg_x, seg_y = [], []
    for _, r in n.iterrows():
        seg_x += [r["a_pct10"], r["a_pct90"], None]
        seg_y += [r["label"], r["label"], None]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=seg_x, y=seg_y, mode="lines", line=dict(color="#bbbbbb", width=3),
                             hoverinfo="skip", showlegend=False))
    for col, name, color in [("a_pct10", "10th percentile (entry)", OKABE_ITO[1]),
                             ("a_median", "Median", "#000000"),
                             ("a_pct90", "90th percentile (senior)", OKABE_ITO[0])]:
        fig.add_trace(go.Scatter(
            x=n[col], y=n["label"], mode="markers", name=name,
            marker=dict(size=10, color=color, symbol="line-ns-open" if col == "a_median" else "circle",
                        line=dict(width=2.5 if col == "a_median" else 0, color=color)),
            customdata=n[["occ_title"]],
            hovertemplate="%{customdata[0]}<br>" + name + ": $%{x:,.0f}<extra></extra>"))
    fig.update_xaxes(title="Annual wage ($)", tickprefix="$", tickformat=",.0f")
    fig.update_layout(legend=dict(orientation="h", x=1, xanchor="right", y=1.0, yanchor="bottom"))
    scope = soc_family or "all occupations"
    return finish(fig, "Where does pay grow most from entry level to senior?",
                  f"Top {len(n)} detailed occupations by {sort_by.replace('_', ' ')} ({scope}); "
                  "jobs with top-coded pay are excluded",
                  height=max(480, 28 * len(n) + 220), note="OEWS May 2024, national")


# ------------------------------------------------------------------------------
# 5. Scatter / bubble plot
# ------------------------------------------------------------------------------
def msa_concentration_bubble(occ_code="15-1252", min_emp=500, include_nonmetro=False) -> go.Figure:
    """Q: Do metros where an occupation is concentrated (high loc_quotient) pay it more?"""
    m = load("oews_msa_detailed")
    m = m[(m["occ_code"] == occ_code) & (m["tot_emp"] >= min_emp)].dropna(
        subset=["loc_quotient", "a_median", "tot_emp"])
    if not include_nonmetro:
        m = m[~m["is_nonmetro"]]
    title_occ = m["occ_title"].iloc[0] if len(m) else occ_code
    r = np.corrcoef(m["loc_quotient"], m["a_median"])[0, 1] if len(m) > 2 else np.nan

    fig = px.scatter(m, x="loc_quotient", y="a_median", size="tot_emp", size_max=40,
                     hover_name="area_title", color_discrete_sequence=[OKABE_ITO[0]],
                     custom_data=["tot_emp", "metro_pay_premium_pct"],
                     labels={"loc_quotient": "Location quotient (1.0 = U.S. average concentration)",
                             "a_median": "Median annual wage ($)"})
    fig.update_traces(marker=dict(opacity=0.6, line=dict(width=0.5, color="white")),
                      hovertemplate="LQ %{x:.2f} · Median $%{y:,.0f}<br>"
                                    "Employment %{customdata[0]:,.0f} · "
                                    "Premium vs. U.S. %{customdata[1]:+.0f}%<extra></extra>")
    fig.add_vline(x=1, line_dash="dot", line_color=NEUTRAL)
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    return finish(fig, f"{title_occ}: does concentration pay?",
                  f"Each bubble = a metro area (size = employment; metros with < {min_emp:,} "
                  f"in this job excluded). "
                  + (f"Correlation r = {r:.2f}" if not np.isnan(r) else "Too few metros for a correlation"),
                  note="OEWS May 2024")


# ------------------------------------------------------------------------------
# 6. Calendar heatmap
# ------------------------------------------------------------------------------
def calendar_heatmap(metric="CPI_All_Items", value="mom_pct") -> go.Figure:
    """Q: How do seasonality and shocks show up across months and years?"""
    d = load("timeseries_long")
    d = d[d["metric"] == metric]
    grid = d.pivot(index="year", columns="month", values=value).reindex(columns=range(1, 13))
    label = d["label"].iloc[0]
    is_pct = value in ("mom_pct", "yoy_pct")
    value_name = {"mom_pct": "Change from prior month (%)", "yoy_pct": "Change from a year earlier (%)",
                  "value": d["unit"].iloc[0]}[value]

    fig = go.Figure(go.Heatmap(
        z=grid.to_numpy().tolist(), x=MONTH_NAMES, y=[str(y) for y in grid.index],
        colorscale="RdBu_r" if is_pct else "Viridis", zmid=0 if is_pct else None,
        colorbar=dict(title=dict(text=value_name, side="right")),
        xgap=2, ygap=2, hoverongaps=False,
        hovertemplate="%{x} %{y}: %{z:.2f}<extra></extra>"))
    # Label missing cells inside the data range (e.g. the Oct 2025 shutdown gap) with "n/a"
    gaps_x, gaps_y = [], []
    for row, col in zip(*np.where(grid.isna().to_numpy())):
        year = int(grid.index[row])
        if year >= 2025 and pd.Timestamp(year=year, month=col + 1, day=1) <= d["date"].max():
            gaps_x.append(MONTH_NAMES[col])
            gaps_y.append(str(year))
    if gaps_x:
        fig.add_trace(go.Scatter(x=gaps_x, y=gaps_y, mode="text", text=["n/a"] * len(gaps_x),
                                 textfont=dict(size=11, color="#333"), hoverinfo="skip",
                                 showlegend=False))
    fig.update_layout(plot_bgcolor="#dddddd")
    fig.update_yaxes(autorange="reversed", title="", type="category")
    fig.update_xaxes(title="", side="top", showgrid=False, type="category")
    gap_note = ("Gray 'n/a' = no data (Oct 2025 shutdown; Nov 2025 has no prior month to compare)"
                if value == "mom_pct" else "Gray 'n/a' = no data (Oct 2025 shutdown)")
    return finish(fig, f"{label}: {value_name.split(' (')[0].lower()} by month",
                  gap_note, height=560)


# ------------------------------------------------------------------------------
# 7. Choropleth map
# ------------------------------------------------------------------------------
def county_wage_map(industry="Information_Tech_Media") -> go.Figure:
    """Q: Where are high- and low-wage counties clustered for an industry?"""
    geo = county_geojson()
    names = {f["id"]: f["properties"].get("NAME", "") for f in geo["features"]}
    q = load("qcew_county_clean")
    q = q[(q["industry_label"] == industry) & q["is_50_states_dc"]]
    q["county"] = q["area_fips"].map(names).fillna("") + " County, " + q["state_abbr"]
    lo, hi = q["annual_avg_wkly_wage"].quantile([0.02, 0.98])

    fig = px.choropleth(q, geojson=geo, locations="area_fips", color="annual_avg_wkly_wage",
                        scope="usa", color_continuous_scale="Viridis", range_color=(lo, hi),
                        hover_name="county",
                        custom_data=["annual_avg_wkly_wage", "annual_avg_emplvl"],
                        labels={"annual_avg_wkly_wage": "Weekly wage ($)"})
    fig.update_traces(marker_line_width=0.1, marker_line_color="white",
                      hovertemplate="%{hovertext}<br>$%{customdata[0]:,.0f}/week · "
                                    "%{customdata[1]:,.0f} workers<extra></extra>")
    fig.update_geos(showland=True, landcolor="#e5e5e5", showlakes=False, bgcolor="rgba(0,0,0,0)")
    fig.update_layout(coloraxis_colorbar=dict(tickprefix="$", tickformat=",.0f", title="Weekly<br>wage"),
                      margin=dict(l=10, r=10))
    label = q["industry_display"].iloc[0] if len(q) else industry
    return finish(fig, f"Where {label} pays the most",
                  "Average weekly wage by county; gray = suppressed or no establishments. "
                  "Color scale clipped at the 2nd-98th percentile so outliers don't wash it out",
                  height=600, note="QCEW 2024")


# ------------------------------------------------------------------------------
# 8. Histogram with marginal box plot
# ------------------------------------------------------------------------------
def state_wage_histogram(industry="Total_All_Industries", states=("CA", "TX", "NY", "OH")) -> go.Figure:
    """Q: How do county wage distributions compare across selected states?"""
    q = load("qcew_county_clean")
    q = q[(q["industry_label"] == industry) & q["state_abbr"].isin(states)]
    fig = px.histogram(q, x="annual_avg_wkly_wage", color="state_abbr", marginal="box",
                       barmode="overlay", opacity=0.6, nbins=40, histnorm="percent",
                       category_orders={"state_abbr": list(states)},
                       color_discrete_sequence=OKABE_ITO,
                       hover_data={"area_fips": True},
                       labels={"annual_avg_wkly_wage": "Average weekly wage per county ($)",
                               "state_abbr": "State"})
    fig.update_yaxes(title="% of the state's counties", row=1, col=1)
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    label = q["industry_display"].iloc[0] if len(q) else industry
    return finish(fig, "How county paychecks differ from state to state",
                  f"{label}: distribution of county average weekly wages "
                  "(percent of counties, so states with many counties are comparable)", note="QCEW 2024")


# ------------------------------------------------------------------------------
# 9. Small multiples (faceted lines, independent y-axes)
# ------------------------------------------------------------------------------
def jolts_small_multiples(start="2018-01-01") -> go.Figure:
    """Q: How did openings, hires, quits and layoffs evolve around 2020-2025?"""
    d = load("timeseries_long")
    d = d[d["metric"].isin(JOLTS_METRICS) & (d["date"] >= pd.Timestamp(start))]
    d["millions"] = d["value"] / 1000
    fig = px.line(d, x="date", y="millions", facet_col="label", facet_col_wrap=2,
                  category_orders={"label": ["Job Openings", "Hires", "Quits", "Layoffs & Discharges"]},
                  color="label", color_discrete_sequence=OKABE_ITO,
                  labels={"date": "", "millions": "Millions", "label": ""})
    fig.update_yaxes(matches=None, showticklabels=True)
    fig.for_each_annotation(lambda a: a.update(text=f"<b>{a.text.split('=')[-1]}</b>"))
    fig.update_traces(hovertemplate="%{x|%b %Y}: %{y:.2f}M", showlegend=False)
    fig.add_vrect(x0="2020-03-01", x1="2020-05-01", fillcolor=NEUTRAL, opacity=0.25,
                  line_width=0, row="all", col="all")
    return finish(fig, "Labor market churn, 2018 onward",
                  "Monthly JOLTS totals (millions), each panel on its own scale; gray band = spring 2020 lockdowns",
                  height=600)


# ------------------------------------------------------------------------------
# 10. Own chart: diverging bars of real wage growth
# ------------------------------------------------------------------------------
def real_wage_growth_bars(start="2016-01-01") -> go.Figure:
    """Q: When did paychecks lose ground to inflation?"""
    w = load("timeseries_wide")
    w = w[w["date"] >= pd.Timestamp(start)]
    colors = np.where(w["Real_Wage_yoy_pct"] >= 0, POSITIVE, NEGATIVE)

    fig = go.Figure(go.Bar(x=w["date"], y=w["Real_Wage_yoy_pct"], marker_color=colors,
                           customdata=w[["Avg_Hourly_Earnings_Private_yoy_pct", "CPI_All_Items_yoy_pct"]],
                           hovertemplate="%{x|%b %Y}<br>Real wage: %{y:+.1f}%<br>"
                                         "Nominal wage: %{customdata[0]:+.1f}%<br>"
                                         "Prices (CPI): %{customdata[1]:+.1f}%<extra></extra>",
                           showlegend=False))
    for i, (x0, x1, label) in enumerate(REGIMES):
        if pd.Timestamp(x1) < pd.Timestamp(start):
            continue
        x0 = max(pd.Timestamp(x0), pd.Timestamp(start))
        fig.add_vrect(x0=x0, x1=x1, fillcolor="#f2f2f2" if i % 2 == 0 else "white",
                      opacity=1, layer="below", line_width=0)
        fig.add_annotation(x=x0 + (pd.Timestamp(x1) - x0) / 2, y=1, yref="paper", text=label,
                           showarrow=False, yanchor="bottom", font=dict(size=11, color="#555"))
    fig.add_hline(y=0, line_color="#333", line_width=1)
    fig.update_yaxes(title="Real wage growth, year over year (%)", ticksuffix="%")
    fig.update_layout(bargap=0.1, margin=dict(t=120))
    return finish(fig, "When did paychecks lose to inflation?",
                  "Blue = wages grew faster than prices; orange = prices grew faster. "
                  "Gap in Oct 2025 = no CPI data (shutdown)")


# ------------------------------------------------------------------------------
# 11. Slopegraph
# ------------------------------------------------------------------------------
def price_slopegraph(year_a=2019, year_b=2024,
                     metrics=CPI_METRICS + ["Avg_Hourly_Earnings_Private"]) -> go.Figure:
    """Q: How much did each price category (and wages) shift between two benchmark years?"""
    d = load("timeseries_long")
    d = d[d["metric"].isin(metrics) & d["year"].isin([year_a, year_b])]
    annual = d.groupby(["label", "year"])["value"].mean().unstack("year")
    annual = (100 * annual.div(annual[year_a], axis=0)).sort_values(year_b, ascending=False)

    fig = go.Figure()
    for i, (label, row) in enumerate(annual.iterrows()):
        change = row[year_b] - 100
        is_wage = "Earnings" in label
        fig.add_trace(go.Scatter(
            x=[str(year_a), str(year_b)], y=[row[year_a], row[year_b]], mode="lines+markers",
            name=f"{label} ({change:+.0f}%)",
            line=dict(color="#000000" if is_wage else OKABE_ITO[i % 7], width=4 if is_wage else 2,
                      dash="solid"),
            marker=dict(size=9),
            hovertemplate=f"{label}<br>%{{x}}: %{{y:.1f}}<extra></extra>"))
    fig.update_yaxes(title=f"Annual average ({year_a} = 100)")
    fig.update_xaxes(title="", type="category")
    fig.update_layout(legend=dict(title="Change"))
    return finish(fig, f"What got more expensive, {year_a} to {year_b}?",
                  f"Annual averages indexed to {year_a} = 100; black line = average hourly earnings",
                  height=540)


# ------------------------------------------------------------------------------
# 12. Task 3: 50-state scatter, unweighted median vs. weighted average
# ------------------------------------------------------------------------------
def task3_state_scatter(industry="Information_Tech_Media", label_top=6) -> go.Figure:
    """Q: In which states is the 'typical worker' paid far more than the 'typical county'?"""
    s = load("qcew_state_industry_wage_gap")
    s = s[s["industry_label"] == industry]
    top = s.nlargest(label_top, "gap_pct")["state_abbr"]
    s["text"] = np.where(s["state_abbr"].isin(top), s["state_abbr"], "")

    fig = px.scatter(s, x="unweighted_median_wkly", y="weighted_avg_wkly", text="text",
                     hover_name="state_abbr", color_discrete_sequence=[OKABE_ITO[0]],
                     custom_data=["n_counties", "gap_pct"],
                     labels={"unweighted_median_wkly": "Typical county: median weekly wage ($)",
                             "weighted_avg_wkly": "Typical worker: weighted average weekly wage ($)"})
    fig.update_traces(textposition="top center", marker=dict(size=10, opacity=0.75),
                      hovertemplate="County median $%{x:,.0f} · Worker average $%{y:,.0f}<br>"
                                    "%{customdata[0]} counties · gap %{customdata[1]:+.0f}%<extra></extra>")
    lo = min(s["unweighted_median_wkly"].min(), s["weighted_avg_wkly"].min()) * 0.95
    hi = max(s["unweighted_median_wkly"].max(), s["weighted_avg_wkly"].max()) * 1.1
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="y = x (no gap)",
                             line=dict(dash="dash", color=NEUTRAL), hoverinfo="skip"))
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", range=[lo, hi])
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", range=[lo, hi])
    fig.update_layout(legend=dict(x=0.01, y=0.99, bgcolor="rgba(255,255,255,0.8)"))
    label = s["industry_display"].iloc[0] if len(s) else industry
    return finish(fig, f"{label}: typical county vs. typical worker, by state",
                  f"Points above the dashed line = workers concentrated in higher-paying counties; "
                  f"labels = {label_top} largest gaps", height=600, note="QCEW 2024")


ALL_CHARTS = {
    "Indexed multi-series line": indexed_wages_vs_prices,
    "Grouped bar": jolts_annual_bars,
    "Violin + box": county_wage_violin,
    "Range (dumbbell) plot": occupation_pay_range,
    "Bubble scatter": msa_concentration_bubble,
    "Calendar heatmap": calendar_heatmap,
    "Choropleth map": county_wage_map,
    "Histogram + marginal box": state_wage_histogram,
    "Small multiples": jolts_small_multiples,
    "Diverging bar (own chart)": real_wage_growth_bars,
    "Slopegraph": price_slopegraph,
    "Scatter vs. y = x (Task 3)": task3_state_scatter,
}
