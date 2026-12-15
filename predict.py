"""
predict.py - loads the Task 5 models trained by train_model.py and provides
(1) live predictions for the Dash "Predict" tab and (2) the model-evaluation charts.
"""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from charts import NEUTRAL, OKABE_ITO, finish

MODELS = Path(__file__).resolve().parent / "models"
FILES = ["model_report.json", "wage_regressor.joblib", "above_median_classifier.joblib",
         "regression_test_predictions.csv"]


def available() -> bool:
    return all((MODELS / f).exists() for f in FILES)


@lru_cache(maxsize=1)
def report() -> dict:
    with open(MODELS / "model_report.json") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def regressor():
    return joblib.load(MODELS / "wage_regressor.joblib")


@lru_cache(maxsize=1)
def classifier():
    return joblib.load(MODELS / "above_median_classifier.joblib")


def predict(industry: str, state: str, employment: float, establishments: float) -> dict:
    """Run both winning models on one set of inputs."""
    row = pd.DataFrame([{
        "industry_label": industry,
        "state_abbr": state,
        "log_employment": np.log(employment),
        "log_workers_per_estab": np.log(employment / establishments),
    }])
    weekly = float(np.exp(regressor().predict(row)[0]))
    prob = float(classifier().predict_proba(row)[0, 1])
    return {
        "weekly_wage": weekly,
        "annual_wage": weekly * 52,
        "prob_above_median": prob,
        "industry_median": report()["industry_median_wkly"][industry],
        "workers_per_estab": employment / establishments,
    }


# ------------------------------------------------------------------------------
# Evaluation tables & charts
# ------------------------------------------------------------------------------
def metrics_table(task: str) -> pd.DataFrame:
    r = report()[task]
    rows = []
    for name, m in r["models"].items():
        label = f"{name} ✔" if name == r["winner"] else name
        if task == "regression":
            rows.append({"Model": label,
                         "CV RMSE (log $)": f"{m['cv_rmse_log']:.3f} ± {m['cv_rmse_log_std']:.3f}",
                         "Test RMSE ($/wk)": f"${m['test_rmse']:,.0f}",
                         "Test MAE ($/wk)": f"${m['test_mae']:,.0f}",
                         "Test R²": f"{m['test_r2']:.3f}"})
        else:
            rows.append({"Model": label,
                         "CV ROC-AUC": f"{m['cv_roc_auc']:.3f} ± {m['cv_roc_auc_std']:.3f}",
                         "Test accuracy": f"{m['test_accuracy']:.1%}",
                         "Test F1": f"{m['test_f1']:.3f}",
                         "Test ROC-AUC": f"{m['test_roc_auc']:.3f}"})
    return pd.DataFrame(rows)


def actual_vs_predicted_fig() -> go.Figure:
    d = pd.read_csv(MODELS / "regression_test_predictions.csv")
    industries = sorted(d["industry_label"].unique())
    fig = go.Figure()
    for i, ind in enumerate(industries):
        sub = d[d["industry_label"] == ind]
        fig.add_trace(go.Scatter(
            x=sub["actual_wkly"], y=sub["predicted_wkly"], mode="markers", name=ind.replace("_", " "),
            marker=dict(size=6, opacity=0.55, color=OKABE_ITO[i % len(OKABE_ITO)]),
            customdata=sub[["state_abbr"]],
            hovertemplate="%{customdata[0]} · actual $%{x:,.0f} · predicted $%{y:,.0f}<extra></extra>"))
    lo = float(min(d["actual_wkly"].min(), d["predicted_wkly"].min()))
    hi = float(max(d["actual_wkly"].max(), d["predicted_wkly"].max()))
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect prediction",
                             line=dict(dash="dash", color=NEUTRAL), hoverinfo="skip"))
    fig.update_xaxes(title="Actual weekly wage ($, log scale)", type="log", tickprefix="$", tickformat=",.0f")
    fig.update_yaxes(title="Predicted weekly wage ($, log scale)", type="log", tickprefix="$", tickformat=",.0f")
    ticks = [200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 10000]
    fig.update_xaxes(tickvals=ticks)
    fig.update_yaxes(tickvals=ticks)
    r = report()["regression"]
    return finish(fig, f"Regression: actual vs. predicted ({r['winner']})",
                  f"Held-out test counties (n = {r['n_test']:,}); points on the dashed line = perfect predictions",
                  height=560, note="QCEW 2024")


def roc_fig() -> go.Figure:
    r = report()["classification"]
    fig = go.Figure()
    for i, (name, curve) in enumerate(r["roc_curves"].items()):
        auc = r["models"][name]["test_roc_auc"]
        fig.add_trace(go.Scatter(x=curve["fpr"], y=curve["tpr"], mode="lines",
                                 name=f"{name} (AUC {auc:.3f})",
                                 line=dict(color=OKABE_ITO[i], width=4 if name == r["winner"] else 2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess (AUC 0.5)",
                             line=dict(dash="dot", color=NEUTRAL)))
    fig.update_xaxes(title="False positive rate", range=[0, 1])
    fig.update_yaxes(title="True positive rate", range=[0, 1])
    fig.update_layout(legend=dict(x=0.98, y=0.02, xanchor="right", yanchor="bottom",
                                  bgcolor="rgba(255,255,255,0.85)"))
    return finish(fig, "Classification: ROC curves on the test set",
                  "Further toward the top-left = better at telling above-median counties from below-median ones",
                  height=520)


def confusion_fig() -> go.Figure:
    r = report()["classification"]
    cm = np.array(r["models"][r["winner"]]["confusion_matrix"])
    labels = ["At or below median", "Above median"]
    pct = cm / cm.sum()
    text = [[f"{cm[i, j]:,}<br>({pct[i, j]:.0%})" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=cm.tolist(), x=labels, y=labels, text=text, texttemplate="%{text}",
                               textfont=dict(size=15), colorscale="Blues", showscale=False,
                               hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z:,} counties<extra></extra>"))
    fig.update_xaxes(title="Predicted", type="category", side="bottom")
    fig.update_yaxes(title="Actual", type="category", autorange="reversed")
    return finish(fig, f"Confusion matrix ({r['winner']})",
                  "Diagonal = correct predictions; off-diagonal = mistakes", height=460)


def importance_fig() -> go.Figure:
    rep = report()
    fig = go.Figure()
    for i, task in enumerate(["regression", "classification"]):
        imp = rep[task]["importance"]
        metric = "R²" if task == "regression" else "ROC-AUC"
        fig.add_trace(go.Bar(
            y=list(imp.keys()), x=list(imp.values()), orientation="h",
            name=f"{task.title()} ({rep[task]['winner']}): drop in {metric}",
            marker_color=OKABE_ITO[i], hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_xaxes(title="Score lost when the feature is shuffled (higher = more important)")
    fig.update_yaxes(autorange="reversed")
    fig = finish(fig, "What drives the predictions?",
                 "Permutation importance on the test set for each winning model", height=500)
    fig.update_layout(barmode="group", margin=dict(t=140),
                      legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom"))
    return fig
