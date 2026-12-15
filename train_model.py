"""
train_model.py - Task 5: predictive modeling (regression AND classification).

Both problems use the cleaned QCEW county data (private sector, 50 states + DC,
Total_All_Industries excluded). One row = one county x one industry.

  Regression:      predict the county's average weekly wage in that industry.
                   Ridge regression vs. gradient boosting (HistGradientBoostingRegressor).
  Classification:  predict whether the county pays ABOVE its industry's median county wage.
                   Logistic regression vs. random forest.

Features (identical for both, so one set of Dash controls drives both models):
  industry_label, state_abbr          categorical -> one-hot encoded
  log_employment                      log(annual_avg_emplvl)
  log_workers_per_estab               log(annual_avg_emplvl / annual_avg_estabs)

Leakage guard: total_annual_wages, avg_annual_pay and annual_avg_wkly_wage are all the
wage itself (or computed from it), so none of them is used as an input.

Model selection: 5-fold cross-validation on the TRAINING set picks the winner
(lowest CV RMSE / highest CV ROC-AUC); the held-out 20% test set is then used only to
report final metrics.

Run:     python train_model.py
Writes:  models/wage_regressor.joblib, models/above_median_classifier.joblib,
         models/model_report.json, models/regression_test_predictions.csv
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score, roc_curve)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
PROCESSED = BASE_DIR / "processed"
MODELS = BASE_DIR / "models"
SEED = 42
TEST_SIZE = 0.20

CATEGORICAL = ["industry_label", "state_abbr"]
NUMERIC = ["log_employment", "log_workers_per_estab"]
FEATURES = CATEGORICAL + NUMERIC
FEATURE_NAMES = {
    "industry_label": "Industry",
    "state_abbr": "State",
    "log_employment": "County employment (log)",
    "log_workers_per_estab": "Workers per establishment (log)",
}


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    q = pd.read_parquet(PROCESSED / "qcew_county_clean.parquet")
    q = q[(q["industry_label"] != "Total_All_Industries") & q["is_50_states_dc"]].copy()
    q = q.dropna(subset=["state_abbr", "annual_avg_wkly_wage", "annual_avg_emplvl", "workers_per_estab"])
    q["log_employment"] = np.log(q["annual_avg_emplvl"])
    q["log_workers_per_estab"] = np.log(q["workers_per_estab"])
    q["log_wage"] = np.log(q["annual_avg_wkly_wage"])

    # Classification label: is this county above the median county wage FOR ITS INDUSTRY?
    # The median is a fixed threshold that defines the label; it is not an input feature.
    medians = q.groupby("industry_label")["annual_avg_wkly_wage"].median()
    q["above_median"] = (q["annual_avg_wkly_wage"] > q["industry_label"].map(medians)).astype(int)
    return q.reset_index(drop=True), medians


def preprocessor(scale_numeric: bool) -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler() if scale_numeric else "passthrough", NUMERIC),
    ])


def importances(pipe, X, y, scoring) -> dict:
    """Permutation importance on the test set: how much the score drops when a feature is shuffled."""
    result = permutation_importance(pipe, X, y, scoring=scoring, n_repeats=10, random_state=SEED, n_jobs=-1)
    return {FEATURE_NAMES[f]: round(float(m), 4) for f, m in zip(X.columns, result.importances_mean)}


# ------------------------------------------------------------------------------
# Regression
# ------------------------------------------------------------------------------
def train_regression(q: pd.DataFrame) -> dict:
    X, y = q[FEATURES], q["log_wage"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=q["industry_label"])

    candidates = {
        "Ridge regression": Pipeline([("prep", preprocessor(True)), ("model", Ridge(alpha=1.0))]),
        "Gradient boosting": Pipeline([("prep", preprocessor(False)), ("model", HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, min_samples_leaf=20, random_state=SEED))]),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    actual = np.exp(y_test)
    results, fitted, preds = {}, {}, {}
    for name, pipe in candidates.items():
        cv_rmse = -cross_val_score(pipe, X_train, y_train, cv=cv, scoring="neg_root_mean_squared_error")
        pipe.fit(X_train, y_train)
        pred = np.exp(pipe.predict(X_test))  # back to dollars per week
        results[name] = {
            "cv_rmse_log": round(float(cv_rmse.mean()), 4),
            "cv_rmse_log_std": round(float(cv_rmse.std()), 4),
            "test_rmse": round(float(np.sqrt(mean_squared_error(actual, pred))), 2),
            "test_mae": round(float(mean_absolute_error(actual, pred)), 2),
            "test_r2": round(float(r2_score(actual, pred)), 4),
        }
        fitted[name], preds[name] = pipe, pred

    winner = min(results, key=lambda n: results[n]["cv_rmse_log"])
    loser = next(n for n in results if n != winner)
    w, l = results[winner], results[loser]
    why = (f"{winner} had the lower cross-validated error on the training data "
           f"(RMSE {w['cv_rmse_log']:.3f} vs. {l['cv_rmse_log']:.3f} in log-dollars), and on the held-out "
           f"test set it misses by ${w['test_mae']:,.0f}/week on average (vs. ${l['test_mae']:,.0f}) "
           f"with R² = {w['test_r2']:.2f} (vs. {l['test_r2']:.2f}).")

    joblib.dump(fitted[winner], MODELS / "wage_regressor.joblib")
    pd.DataFrame({
        "industry_label": X_test["industry_label"].to_numpy(),
        "state_abbr": X_test["state_abbr"].to_numpy(),
        "actual_wkly": actual.to_numpy(),
        "predicted_wkly": preds[winner],
    }).to_csv(MODELS / "regression_test_predictions.csv", index=False)

    return {
        "target": "County average weekly wage in the industry ($/week), modeled as log(wage)",
        "n_train": len(X_train), "n_test": len(X_test),
        "models": results, "winner": winner, "why": why,
        "importance": importances(fitted[winner], X_test, y_test, "r2"),
    }


# ------------------------------------------------------------------------------
# Classification
# ------------------------------------------------------------------------------
def train_classification(q: pd.DataFrame) -> dict:
    X, y = q[FEATURES], q["above_median"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

    candidates = {
        "Logistic regression": Pipeline([("prep", preprocessor(True)),
                                         ("model", LogisticRegression(max_iter=2000))]),
        "Random forest": Pipeline([("prep", preprocessor(False)), ("model", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=3, random_state=SEED, n_jobs=-1))]),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, fitted, roc = {}, {}, {}
    for name, pipe in candidates.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_test, prob)
        keep = np.unique(np.linspace(0, len(fpr) - 1, min(len(fpr), 200)).astype(int))
        roc[name] = {"fpr": fpr[keep].round(4).tolist(), "tpr": tpr[keep].round(4).tolist()}
        results[name] = {
            "cv_roc_auc": round(float(cv_auc.mean()), 4),
            "cv_roc_auc_std": round(float(cv_auc.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "test_f1": round(float(f1_score(y_test, pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
            "confusion_matrix": confusion_matrix(y_test, pred).tolist(),  # [[TN, FP], [FN, TP]]
        }
        fitted[name] = pipe

    winner = max(results, key=lambda n: results[n]["cv_roc_auc"])
    loser = next(n for n in results if n != winner)
    w, l = results[winner], results[loser]
    why = (f"{winner} had the higher cross-validated ROC-AUC on the training data "
           f"({w['cv_roc_auc']:.3f} vs. {l['cv_roc_auc']:.3f}). On the held-out test set it reaches "
           f"accuracy {w['test_accuracy']:.1%} and F1 {w['test_f1']:.2f} "
           f"(vs. {l['test_accuracy']:.1%} and {l['test_f1']:.2f}).")

    joblib.dump(fitted[winner], MODELS / "above_median_classifier.joblib")
    return {
        "target": "1 if the county's weekly wage is above the median county wage for its industry",
        "n_train": len(X_train), "n_test": len(X_test),
        "class_balance": round(float(y.mean()), 4),
        "models": results, "winner": winner, "why": why, "roc_curves": roc,
        "importance": importances(fitted[winner], X_test, y_test, "roc_auc"),
    }


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    q, medians = load_data()
    print(f"Modeling data: {len(q):,} county x industry rows, {q['state_abbr'].nunique()} states, "
          f"{q['industry_label'].nunique()} industries\n")

    print("Training regression models (5-fold CV + test set)...")
    reg = train_regression(q)
    print(pd.DataFrame(reg["models"]).T.to_string())
    print(f"  Winner: {reg['winner']}\n")

    print("Training classification models (5-fold CV + test set)...")
    clf = train_classification(q)
    print(pd.DataFrame(clf["models"]).T.drop(columns="confusion_matrix").to_string())
    print(f"  Winner: {clf['winner']}\n")

    report = {
        "features": [FEATURE_NAMES[f] for f in FEATURES],
        "industry_median_wkly": {k: float(v) for k, v in medians.items()},
        "sklearn_version": sklearn.__version__,
        "regression": reg,
        "classification": clf,
    }
    with open(MODELS / "model_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"Saved models and report to {MODELS}/ (scikit-learn {sklearn.__version__})")


if __name__ == "__main__":
    main()
