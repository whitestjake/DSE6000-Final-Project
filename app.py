"""
app.py - "Inflation vs. Paychecks" Plotly Dash story (DSE6000 final project).

Every chart comes from charts.py; this file only builds the layout, the controls
(dropdowns, sliders, checklists) and the callbacks that connect them.

Run locally:   python app.py   ->  http://127.0.0.1:8050
Deployed:      gunicorn app:server   (see Procfile)

Requires the processed/ folder from clean.py (and processed/qcew_us000_check.csv
from verify_qcew_totals.py for the Data & Methods tab).
"""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, Input, Output, dcc, html

import charts
import predict

# ==============================================================================
# Written insights: edit these as a team (rubric: "Written Insights & Narrative")
# ==============================================================================
INSIGHTS = {
    "indexed": "TODO: Which price categories outran paychecks since 2019, and when did wages catch up (if ever)? "
               "Try moving the slider to start in 2021 to see the inflation surge on its own.",
    "real_wage": "TODO: When were real wages falling (orange)? Note the 2020 spike: low-wage jobs disappeared "
                 "first, which raised the average (a composition effect, not raises).",
    "slope": "TODO: Which categories rose the most between the two years, and how does the black wage line compare?",
    "jolts_bars": "TODO: How did quits behave in 2021-2022 compared with layoffs? What does that say about worker "
                  "bargaining power?",
    "jolts_multiples": "TODO: Describe the shape of each series around 2020 and how quickly each returned to normal.",
    "heatmap": "TODO: Where do shocks show up (2020 for unemployment, 2021-2022 for prices)? Any seasonal pattern?",
    "map": "TODO: Where are the high-wage counties for this industry clustered? Urban hubs? Energy regions?",
    "violin": "TODO: Which industry's weighted average (diamond) sits furthest right of its county distribution, "
              "and why? (Task 3: typical county vs. typical worker.)",
    "histogram": "TODO: How do the selected states' county wage distributions differ (center, spread, long tails)?",
    "task3": "TODO: Which states have the biggest gap between typical worker and typical county, and what does that "
             "reveal about where jobs in this industry are concentrated?",
    "range": "TODO: Which occupations have the most upside from entry level to senior level, and which are flat?",
    "bubble": "TODO: Do metros where this job is concentrated pay more? Is the relationship strong (see r)?",
    "model": "TODO: Which inputs matter most? How well can scale and location alone predict pay, and what "
             "might the models be missing (cost of living, specific employers, occupation mix)?",
}

INTRO = (
    "Prices jumped in 2021-2023. Did paychecks keep up? This dashboard follows U.S. wages, prices and job "
    "turnover from 2015 to 2025 using Bureau of Labor Statistics data, then looks at how pay differs across "
    "industries, places and occupations."
)

RESEARCH_QUESTIONS = [
    "Have private-sector paychecks kept pace with overall inflation, and with essentials like shelter, food "
    "and energy, since 2019?",
    "When did real (inflation-adjusted) wages fall, and how does that line up with labor-market tightness?",
    "Did the 2021-2023 inflation surge raise all price categories evenly?",
    "Does the headline 'typical worker' wage overstate what the typical place pays?",
    "Which occupations and metro areas offer the most room for pay to outrun inflation?",
]

TEAM = "Group 9: Jacob White, Malak Amireh and Justin Krause"

# ==============================================================================
# Data for control options
# ==============================================================================
TS = charts.load("timeseries_long")
QCEW = charts.load("qcew_county_clean")
NAT = charts.load("oews_national_detailed")
MSA = charts.load("oews_msa_detailed")

YEARS = sorted(int(y) for y in TS["year"].unique())
Y_MIN, Y_MAX = YEARS[0], YEARS[-1]
YEAR_OPTIONS = [{"label": str(y), "value": y} for y in YEARS]

_metrics = TS[["metric", "label"]].drop_duplicates().sort_values("label")
METRIC_OPTIONS = [{"label": lab, "value": m} for m, lab in _metrics.itertuples(index=False)]
LINE_METRIC_OPTIONS = [o for o in METRIC_OPTIONS
                       if o["value"].startswith("CPI") or o["value"] in ("Avg_Hourly_Earnings_Private", "Real_Wage")]

_inds = QCEW[["industry_label", "industry_display"]].drop_duplicates().sort_values("industry_display")
INDUSTRY_OPTIONS = [{"label": d, "value": lab} for lab, d in _inds.itertuples(index=False)]
SECTOR_OPTIONS = [o for o in INDUSTRY_OPTIONS if o["value"] != "Total_All_Industries"]
SECTOR_VALUES = [o["value"] for o in SECTOR_OPTIONS]
DEFAULT_SECTOR = ("Information_Tech_Media" if "Information_Tech_Media" in SECTOR_VALUES else SECTOR_VALUES[0])
STATE_OPTIONS = sorted(QCEW.loc[QCEW["is_50_states_dc"], "state_abbr"].dropna().unique())

SOC_OPTIONS = [{"label": "All occupations", "value": "ALL"}] + [
    {"label": f, "value": f} for f in sorted(NAT["soc_family"].dropna().unique())]

# Occupations found in enough metros (with >= 500 workers) to make a meaningful bubble chart
_occ = (MSA[MSA["tot_emp"] >= 500].groupby(["occ_code", "occ_title"]).size()
        .reset_index(name="n_metros").sort_values("occ_title"))
_occ = _occ[_occ["n_metros"] >= 20] if (_occ["n_metros"] >= 20).any() else _occ
OCC_OPTIONS = [{"label": f"{t} ({n} metros)", "value": c} for c, t, n in _occ.itertuples(index=False)]
DEFAULT_OCC = "15-1252" if "15-1252" in set(_occ["occ_code"]) else _occ["occ_code"].iloc[0]

GRAPH_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


# ==============================================================================
# Layout helpers
# ==============================================================================
def empty_fig(message: str) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref="paper", yref="paper",
                       showarrow=False, font=dict(size=16, color="#666"))
    fig.update_layout(template="plotly_white", height=300,
                      xaxis=dict(visible=False), yaxis=dict(visible=False))
    return fig


def control(label: str, component) -> html.Div:
    return html.Div([html.Label(label, className="control-label"), component], className="control")


def chart_block(graph_id: str, controls: list, insight_key: str) -> html.Div:
    return html.Div(className="card", children=[
        html.Div(controls, className="controls") if controls else None,
        dcc.Loading(dcc.Graph(id=graph_id, config=GRAPH_CONFIG), type="circle"),
        html.P([html.B("Insight: "), INSIGHTS[insight_key]], className="insight"),
    ])


def year_dropdown(id_: str, value: int) -> dcc.Dropdown:
    return dcc.Dropdown(id=id_, options=YEAR_OPTIONS, value=value, clearable=False, className="dd-small")


def html_table(df: pd.DataFrame) -> html.Table:
    return html.Table(className="data-table", children=[
        html.Thead(html.Tr([html.Th(c) for c in df.columns])),
        html.Tbody([html.Tr([html.Td(v) for v in row]) for row in df.astype(str).itertuples(index=False)]),
    ])


def kpi_cards() -> html.Div:
    w = charts.load("timeseries_wide")
    base = w[w["date"] == pd.Timestamp("2019-01-01")].iloc[0]
    latest = w.dropna(subset=["CPI_All_Items", "Avg_Hourly_Earnings_Private"]).iloc[-1]
    month = f"{latest['date']:%b %Y}"

    def pct(col: str) -> float:
        return 100 * (latest[col] / base[col] - 1)

    jolts = w.dropna(subset=["quits_to_layoffs"]).iloc[-1]
    cards = [
        ("Paychecks", f"{pct('Avg_Hourly_Earnings_Private'):+.1f}%", f"avg hourly earnings, Jan 2019 → {month}"),
        ("Prices", f"{pct('CPI_All_Items'):+.1f}%", f"CPI all items, Jan 2019 → {month}"),
        ("Real wage", f"{pct('Real_Wage'):+.1f}%", "purchasing power of an hour's pay"),
        ("Quits per layoff", f"{jolts['quits_to_layoffs']:.2f}", f"JOLTS, {jolts['date']:%b %Y} (>1 = workers have leverage)"),
    ]
    return html.Div(className="kpi-row", children=[
        html.Div(className="kpi", children=[html.Div(t, className="kpi-title"),
                                             html.Div(v, className="kpi-value"),
                                             html.Div(s, className="kpi-sub")])
        for t, v, s in cards])


def data_tab() -> html.Div:
    log = pd.read_csv(charts.PROCESSED / "cleaning_log.csv")[["step_no", "dataset", "step", "detail"]]
    gap = charts.load("qcew_industry_wage_gap")[
        ["industry_display", "n_counties", "unweighted_median_wkly", "weighted_avg_wkly", "gap_dollars", "gap_pct"]]
    gap = gap.rename(columns={"industry_display": "Industry", "n_counties": "Counties",
                              "unweighted_median_wkly": "County median ($/wk)",
                              "weighted_avg_wkly": "Worker-weighted avg ($/wk)",
                              "gap_dollars": "Gap ($)", "gap_pct": "Gap (%)"}).round(1)
    children = [
        html.H3("Typical county vs. typical worker (Task 3)"),
        html.P("Unweighted = every county counts once. Weighted = total payroll ÷ (52 × total employment), "
               "so every worker counts once. 50 states + DC, private sector, QCEW 2024."),
        html_table(gap),
    ]
    check_path = charts.PROCESSED / "qcew_us000_check.csv"
    if check_path.exists():
        children += [
            html.H3("Check against official BLS U.S. totals"),
            html.P("Our county-summed weighted averages compared with BLS's published U.S. (US000) rows. "
                   "Small differences come from counties BLS suppressed for confidentiality: they are missing "
                   "from the county file but included in the national total."),
            html_table(pd.read_csv(check_path)),
        ]
    children += [html.H3("Data preparation steps (Task 2)"), html_table(log)]
    return html.Div(children, className="card prose")


# ==============================================================================
# App & layout
# ==============================================================================
app = Dash(__name__, title="Inflation vs. Paychecks")
server = app.server  # used by gunicorn on Cloud Run

tab_prices = html.Div([
    kpi_cards(),
    chart_block("g-indexed", [
        control("Series", dcc.Checklist(id="c-indexed-metrics", options=LINE_METRIC_OPTIONS,
                                        value=charts.PRICE_METRICS, inline=True)),
        control("Years (re-indexed to the first month shown)",
                dcc.RangeSlider(id="c-indexed-years", min=Y_MIN, max=Y_MAX, step=1, value=[2019, Y_MAX],
                                marks={y: str(y) for y in YEARS})),
    ], "indexed"),
    chart_block("g-real-wage", [control("Start year", year_dropdown("c-real-start", 2016))], "real_wage"),
    chart_block("g-slope", [control("From", year_dropdown("c-slope-a", 2019)),
                            control("To", year_dropdown("c-slope-b", 2024))], "slope"),
])

tab_labor = html.Div([
    chart_block("g-jolts-bars", [
        control("Years", dcc.RangeSlider(id="c-jolts-years", min=Y_MIN, max=Y_MAX, step=1,
                                         value=[Y_MIN, Y_MAX], marks={y: str(y) for y in YEARS}))],
        "jolts_bars"),
    chart_block("g-jolts-multiples", [control("Start year", year_dropdown("c-multiples-start", 2018))],
                "jolts_multiples"),
    chart_block("g-heatmap", [
        control("Series", dcc.Dropdown(id="c-heat-metric", options=METRIC_OPTIONS, value="CPI_All_Items",
                                       clearable=False)),
        control("Show", dcc.RadioItems(id="c-heat-value", inline=True, value="mom_pct", options=[
            {"label": "Change from prior month", "value": "mom_pct"},
            {"label": "Change from a year earlier", "value": "yoy_pct"},
            {"label": "Level", "value": "value"}])),
    ], "heatmap"),
])

tab_geo = html.Div([
    chart_block("g-map", [control("Industry", dcc.Dropdown(id="c-map-industry", options=INDUSTRY_OPTIONS,
                                                           value=DEFAULT_SECTOR, clearable=False))], "map"),
    chart_block("g-violin", [
        control("Industries", dcc.Checklist(id="c-violin-industries", options=SECTOR_OPTIONS,
                                            value=SECTOR_VALUES, inline=True)),
        control("States (blank = all)", dcc.Dropdown(id="c-violin-states", options=STATE_OPTIONS, multi=True)),
        control("Scale", dcc.RadioItems(id="c-violin-scale", inline=True, value="log",
                                        options=[{"label": "Log", "value": "log"},
                                                 {"label": "Linear", "value": "linear"}])),
    ], "violin"),
    chart_block("g-task3", [control("Industry", dcc.Dropdown(id="c-task3-industry", options=SECTOR_OPTIONS,
                                                             value=DEFAULT_SECTOR, clearable=False))], "task3"),
    chart_block("g-histogram", [
        control("Industry", dcc.Dropdown(id="c-hist-industry", options=INDUSTRY_OPTIONS,
                                         value="Total_All_Industries", clearable=False)),
        control("States (up to 6)", dcc.Dropdown(id="c-hist-states", options=STATE_OPTIONS,
                                                 value=["CA", "TX", "NY", "OH"], multi=True)),
    ], "histogram"),
])

tab_occupations = html.Div([
    chart_block("g-range", [
        control("Occupation family", dcc.Dropdown(id="c-range-soc", options=SOC_OPTIONS, value="ALL",
                                                  clearable=False)),
        control("How many", dcc.Slider(id="c-range-n", min=10, max=30, step=5, value=20)),
        control("Rank by", dcc.RadioItems(id="c-range-sort", inline=True, value="dollar_gap", options=[
            {"label": "Dollar gap (90th - 10th)", "value": "dollar_gap"},
            {"label": "Spread ratio (90th ÷ 10th)", "value": "spread_ratio"}])),
    ], "range"),
    chart_block("g-bubble", [
        control("Occupation", dcc.Dropdown(id="c-bubble-occ", options=OCC_OPTIONS, value=DEFAULT_OCC,
                                           clearable=False)),
        control("Minimum employment in the metro", dcc.Slider(
            id="c-bubble-floor", min=0, max=2500, step=None, value=500,
            marks={v: f"{v:,}" for v in [0, 250, 500, 1000, 2500]})),
        control("", dcc.Checklist(id="c-bubble-nonmetro", options=[
            {"label": "Include nonmetropolitan areas", "value": "yes"}], value=[])),
    ], "bubble"),
])

def predict_tab() -> html.Div:
    if not predict.available():
        return html.Div(className="card prose", children=[
            html.H3("Predict (Task 5)"),
            html.P("No trained models found. Run  python train_model.py  and restart the app."),
        ])
    rep = predict.report()
    reg, clf = rep["regression"], rep["classification"]
    return html.Div([
        html.Div(className="card prose", children=[
            html.H3("Can workplace size, scale and location predict a county's paycheck?"),
            html.P("Two models trained on 2024 QCEW county data (one row per county and industry). Pick an "
                   "industry and state and describe the county's workforce: the regression model predicts "
                   "the average weekly wage, and the classification model estimates the chance that the "
                   "county pays above the typical county in that industry."),
            html.P(f"Inputs used by both models: {', '.join(rep['features'])}. Wage-derived columns "
                   "(total wages, average annual pay) are deliberately excluded to avoid target leakage.",
                   className="muted"),
        ]),
        html.Div(className="card", children=[
            html.Div(className="controls", children=[
                control("Industry", dcc.Dropdown(id="p-industry", options=SECTOR_OPTIONS,
                                                 value=DEFAULT_SECTOR, clearable=False)),
                control("State", dcc.Dropdown(id="p-state", options=STATE_OPTIONS, value="MI",
                                              clearable=False)),
                control("Workers in this industry in the county",
                        dcc.Input(id="p-employment", type="number", min=1, step=1, value=1000,
                                  debounce=True, className="num-input")),
                control("Establishments (business locations)",
                        dcc.Input(id="p-estabs", type="number", min=1, step=1, value=50,
                                  debounce=True, className="num-input")),
            ]),
            html.Div(id="p-output"),
        ]),
        html.Div(className="card prose", children=[
            html.H3("Regression: predicting the weekly wage"),
            html_table(predict.metrics_table("regression")),
            html.P([html.B("Why this model: "), reg["why"]]),
            dcc.Graph(figure=predict.actual_vs_predicted_fig(), config=GRAPH_CONFIG),
        ]),
        html.Div(className="card prose", children=[
            html.H3("Classification: above or below the industry's median county?"),
            html.P(f"Classes are balanced ({clf['class_balance']:.0%} above median), so accuracy is a fair "
                   "summary; ROC-AUC measures ranking quality across all thresholds.", className="muted"),
            html_table(predict.metrics_table("classification")),
            html.P([html.B("Why this model: "), clf["why"]]),
            html.Div(className="two-col", children=[
                dcc.Graph(figure=predict.roc_fig(), config=GRAPH_CONFIG),
                dcc.Graph(figure=predict.confusion_fig(), config=GRAPH_CONFIG),
            ]),
        ]),
        html.Div(className="card", children=[
            dcc.Graph(figure=predict.importance_fig(), config=GRAPH_CONFIG),
            html.P([html.B("Insight: "), INSIGHTS["model"]], className="insight"),
        ]),
    ])


tab_predict = predict_tab()

app.layout = html.Div(className="page", children=[
    html.Header(className="header", children=[
        html.H1("Inflation vs. Paychecks"),
        html.P(INTRO, className="lead"),
        html.Details([html.Summary("Research questions"),
                      html.Ol([html.Li(q) for q in RESEARCH_QUESTIONS])]),
        html.P(TEAM, className="team"),
    ]),
    dcc.Tabs(className="tabs", children=[
        dcc.Tab(label="Paychecks vs. Prices", children=tab_prices),
        dcc.Tab(label="Labor Market", children=tab_labor),
        dcc.Tab(label="Industries & Places", children=tab_geo),
        dcc.Tab(label="Occupations", children=tab_occupations),
        dcc.Tab(label="Predict", children=tab_predict),
        dcc.Tab(label="Data & Methods", children=data_tab()),
    ]),
    html.Footer("Source: U.S. Bureau of Labor Statistics (CPI, CES, LAUS/CPS, JOLTS, QCEW 2024, OEWS May 2024).",
                className="footer"),
])


# ==============================================================================
# Callbacks
# ==============================================================================
@app.callback(Output("g-indexed", "figure"),
              Input("c-indexed-metrics", "value"), Input("c-indexed-years", "value"))
def update_indexed(metrics, years):
    if not metrics:
        return empty_fig("Pick at least one series.")
    return charts.indexed_wages_vs_prices(metrics, start=f"{years[0]}-01-01", end=f"{years[1]}-12-01")


@app.callback(Output("g-real-wage", "figure"), Input("c-real-start", "value"))
def update_real_wage(start_year):
    return charts.real_wage_growth_bars(start=f"{max(start_year, Y_MIN + 1)}-01-01")


@app.callback(Output("g-slope", "figure"), Input("c-slope-a", "value"), Input("c-slope-b", "value"))
def update_slope(year_a, year_b):
    if year_a >= year_b:
        return empty_fig("Pick a 'From' year earlier than the 'To' year.")
    return charts.price_slopegraph(year_a, year_b)


@app.callback(Output("g-jolts-bars", "figure"), Input("c-jolts-years", "value"))
def update_jolts_bars(years):
    return charts.jolts_annual_bars(years=tuple(years))


@app.callback(Output("g-jolts-multiples", "figure"), Input("c-multiples-start", "value"))
def update_multiples(start_year):
    return charts.jolts_small_multiples(start=f"{start_year}-01-01")


@app.callback(Output("g-heatmap", "figure"), Input("c-heat-metric", "value"), Input("c-heat-value", "value"))
def update_heatmap(metric, value):
    return charts.calendar_heatmap(metric, value)


@app.callback(Output("g-map", "figure"), Input("c-map-industry", "value"))
def update_map(industry):
    return charts.county_wage_map(industry)


@app.callback(Output("g-violin", "figure"),
              Input("c-violin-industries", "value"), Input("c-violin-states", "value"),
              Input("c-violin-scale", "value"))
def update_violin(industries, states, scale):
    if not industries:
        return empty_fig("Pick at least one industry.")
    return charts.county_wage_violin(industries=industries, states=states or None, log_x=(scale == "log"))


@app.callback(Output("g-task3", "figure"), Input("c-task3-industry", "value"))
def update_task3(industry):
    return charts.task3_state_scatter(industry)


@app.callback(Output("g-histogram", "figure"),
              Input("c-hist-industry", "value"), Input("c-hist-states", "value"))
def update_histogram(industry, states):
    if not states:
        return empty_fig("Pick at least one state.")
    if len(states) > 6:
        return empty_fig("Pick 6 states or fewer so the distributions stay readable.")
    return charts.state_wage_histogram(industry, tuple(states))


@app.callback(Output("g-range", "figure"),
              Input("c-range-soc", "value"), Input("c-range-n", "value"), Input("c-range-sort", "value"))
def update_range(soc, top_n, sort_by):
    return charts.occupation_pay_range(soc_family=None if soc == "ALL" else soc, top_n=top_n, sort_by=sort_by)


@app.callback(Output("g-bubble", "figure"),
              Input("c-bubble-occ", "value"), Input("c-bubble-floor", "value"),
              Input("c-bubble-nonmetro", "value"))
def update_bubble(occ_code, floor, nonmetro):
    fig = charts.msa_concentration_bubble(occ_code, min_emp=floor, include_nonmetro=bool(nonmetro))
    return fig if fig.data and len(fig.data[0].x) else empty_fig("No metro areas meet this employment floor.")


def _result_card(title: str, value: str, sub: str) -> html.Div:
    return html.Div(className="kpi", children=[html.Div(title, className="kpi-title"),
                                               html.Div(value, className="kpi-value"),
                                               html.Div(sub, className="kpi-sub")])


@app.callback(Output("p-output", "children"),
              Input("p-industry", "value"), Input("p-state", "value"),
              Input("p-employment", "value"), Input("p-estabs", "value"))
def update_prediction(industry, state, employment, establishments):
    if not predict.available():
        return None
    if not employment or not establishments or employment < 1 or establishments < 1:
        return html.P("Enter at least 1 worker and 1 establishment.", className="muted")
    if establishments > employment:
        return html.P("Establishments can't exceed workers (every location has at least one worker).",
                      className="muted")

    p = predict.predict(industry, state, employment, establishments)
    actual = QCEW[(QCEW["industry_label"] == industry) & (QCEW["state_abbr"] == state)]
    state_note = (f"Actual counties in {state} for this industry: median ${actual['annual_avg_wkly_wage'].median():,.0f}"
                  f"/week across {len(actual)} counties." if len(actual) else
                  f"No {state} counties for this industry in the data (all suppressed), so this is an extrapolation.")
    vs_median = p["weekly_wage"] - p["industry_median"]
    likely = "Likely above" if p["prob_above_median"] >= 0.5 else "Likely at or below"

    return html.Div([
        html.Div(className="kpi-row", children=[
            _result_card("Predicted weekly wage (regression)", f"${p['weekly_wage']:,.0f}",
                         f"≈ ${p['annual_wage']:,.0f} per year · {predict.report()['regression']['winner']}"),
            _result_card("Chance of beating the industry median (classification)",
                         f"{p['prob_above_median']:.0%}",
                         f"{likely} the typical county · {predict.report()['classification']['winner']}"),
            _result_card("Typical county in this industry", f"${p['industry_median']:,.0f}",
                         f"national county median; prediction is {'+' if vs_median >= 0 else '-'}"
                         f"${abs(vs_median):,.0f}/week"),
        ]),
        html.P(f"Workers per establishment: {p['workers_per_estab']:,.1f}. {state_note}", className="muted"),
    ])


if __name__ == "__main__":
    app.run(debug=True)
