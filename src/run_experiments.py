"""End-to-end reproducible experiment pipeline for:

Kesgin, K., Kiraz, S., Kosunalp, S., & Stoycheva, B. (2025).
Beyond Performance: Explaining and Ensuring Fairness in Student Academic
Performance Prediction with Machine Learning. Applied Sciences, 15(15), 8409.
https://doi.org/10.3390/app15158409

All analyses are leak-free:
  - Train/test splits are created before any scaling, encoding, or SMOTENC.
  - Inside 5-fold StratifiedKFold CV, SMOTENC, OneHotEncoder, and StandardScaler
    run strictly inside each training fold via imblearn.pipeline.Pipeline.
  - Precision-recall threshold optimization uses out-of-fold training
    probabilities (never the hold-out test set).
  - Every table, metric, and figure is generated directly from execution on the
    official UCI Student Performance dataset (student-mat.csv & student-por.csv).
"""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from lime.lime_tabular import LimeTabularExplainer
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from xgboost import XGBClassifier, XGBRegressor

from adversarial_debiasing import run_lambda_sensitivity
from fairness_metrics import (
    audit_all_attributes,
    build_aggregate_indicators,
    build_sensitive_indicators,
    compute_group_fairness,
    compute_intersectional_sex_medu,
)

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

sns.set_theme(style="whitegrid", font_scale=1.05)


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load official UCI student-mat.csv, student-por.csv, and their concatenation."""
    mat = pd.read_csv(DATA_DIR / "student-mat.csv", sep=";")
    por = pd.read_csv(DATA_DIR / "student-por.csv", sep=";")
    unified = pd.concat([mat, por], ignore_index=True)
    return unified, mat, por


def get_feature_groups(df: pd.DataFrame, include_grades: bool) -> tuple[list[str], list[str], list[str]]:
    """Return (all_features, categorical_cols, numeric_cols)."""
    drop_cols = ["G3"] if include_grades else ["G1", "G2", "G3"]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    cat_cols = [c for c in feature_cols if df[c].dtype == "object" or c in ("Medu", "Fedu")]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    return feature_cols, cat_cols, num_cols


def make_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        verbose_feature_names_out=False,
    )


def build_smotenc_pipeline(
    feature_cols: list[str],
    cat_cols: list[str],
    num_cols: list[str],
    estimator,
) -> ImbPipeline:
    cat_indices = [feature_cols.index(c) for c in cat_cols]
    return ImbPipeline(
        steps=[
            ("smotenc", SMOTENC(categorical_features=cat_indices, random_state=RANDOM_STATE)),
            ("prep", make_preprocessor(cat_cols, num_cols)),
            ("clf", estimator),
        ]
    )


def prepare_binary_xy(df: pd.DataFrame, include_grades: bool) -> tuple[pd.DataFrame, np.ndarray, list[str], list[str], list[str]]:
    feature_cols, cat_cols, num_cols = get_feature_groups(df, include_grades=include_grades)
    X = df[feature_cols].copy()
    for c in ("Medu", "Fedu"):
        if c in X.columns:
            X[c] = X[c].astype(str)
    y = (df["G3"] >= 10).astype(int).to_numpy()
    return X, y, feature_cols, cat_cols, num_cols


def evaluate_classification_suite(
    df: pd.DataFrame,
    dataset_label: str,
    include_grades: bool,
    save_artifacts: bool = False,
) -> dict:
    """Run leak-free LR, RF, and XGBoost with 5-fold StratifiedKFold GridSearchCV."""
    X, y, feature_cols, cat_cols, num_cols = prepare_binary_xy(df, include_grades)
    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    X_train, X_test = X.iloc[idx_train].copy(), X.iloc[idx_test].copy()
    y_train, y_test = y[idx_train], y[idx_test]
    raw_train, raw_test = df.iloc[idx_train].reset_index(drop=True), df.iloc[idx_test].reset_index(drop=True)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Logistic Regression
    lr_pipe = build_smotenc_pipeline(
        feature_cols, cat_cols, num_cols, LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    )
    lr_cv_f1 = cross_val_score(lr_pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    lr_pipe.fit(X_train, y_train)

    # 2. Random Forest GridSearchCV
    rf_pipe = build_smotenc_pipeline(
        feature_cols, cat_cols, num_cols, RandomForestClassifier(random_state=RANDOM_STATE)
    )
    rf_grid = GridSearchCV(
        rf_pipe,
        param_grid={
            "clf__n_estimators": [100, 200, 300],
            "clf__max_depth": [5, 10, None],
            "clf__min_samples_split": [2, 5],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    rf_grid.fit(X_train, y_train)
    rf_best = rf_grid.best_estimator_
    rf_cv_f1 = np.array([rf_grid.cv_results_[f"split{i}_test_score"][rf_grid.best_index_] for i in range(5)])

    # 3. XGBoost GridSearchCV
    xgb_pipe = build_smotenc_pipeline(
        feature_cols,
        cat_cols,
        num_cols,
        XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=1),
    )
    xgb_grid = GridSearchCV(
        xgb_pipe,
        param_grid={
            "clf__learning_rate": [0.01, 0.05, 0.1],
            "clf__max_depth": [3, 5, 7],
            "clf__n_estimators": [100, 200],
        },
        cv=cv,
        scoring="f1",
        n_jobs=-1,
        refit=True,
    )
    xgb_grid.fit(X_train, y_train)
    xgb_best = xgb_grid.best_estimator_
    xgb_cv_f1 = np.array([xgb_grid.cv_results_[f"split{i}_test_score"][xgb_grid.best_index_] for i in range(5)])

    fitted_models = {
        "Logistic Regression": (lr_pipe, lr_cv_f1),
        "Random Forest": (rf_best, rf_cv_f1),
        "XGBoost": (xgb_best, xgb_cv_f1),
    }

    metric_rows = []
    gender_fairness_rows = []
    preds_map = {}
    probs_map = {}

    for name, (pipe, cv_scores) in fitted_models.items():
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        preds_map[name] = y_pred
        probs_map[name] = y_prob

        acc = float(accuracy_score(y_test, y_pred))
        f1 = float(f1_score(y_test, y_pred))
        auc = float(roc_auc_score(y_test, y_prob))
        prec = float(precision_score(y_test, y_pred))
        rec = float(recall_score(y_test, y_pred))

        metric_rows.append(
            {
                "dataset": dataset_label,
                "n_total": len(df),
                "n_train": len(X_train),
                "n_test": len(X_test),
                "with_G1_G2": include_grades,
                "model": name,
                "cv_f1_mean": round(float(cv_scores.mean()), 4),
                "cv_f1_std": round(float(cv_scores.std(ddof=1)), 4),
                "test_accuracy": round(acc, 4),
                "test_precision": round(prec, 4),
                "test_recall": round(rec, 4),
                "test_f1": round(f1, 4),
                "test_roc_auc": round(auc, 4),
            }
        )

        g_sex = (raw_test["sex"] == "M").astype(int).to_numpy()
        fm_sex = compute_group_fairness(y_test, y_pred, g_sex)
        gender_fairness_rows.append(
            {
                "dataset": dataset_label,
                "with_G1_G2": include_grades,
                "model": name,
                "test_accuracy": round(acc, 4),
                "test_f1": round(f1, 4),
                "dp_signed_sex_M": fm_sex["dp_signed"],
                "dp_abs_sex_M": fm_sex["dp_abs"],
                "eo_sum_sex_M": fm_sex["eo_sum"],
                "eo_max_sex_M": fm_sex["eo_max"],
                "eod_abs_sex_M": fm_sex["eod_abs"],
            }
        )

    # Top grid search configurations
    gs_rows = []
    for model_name, grid_obj in [("XGBoost", xgb_grid), ("Random Forest", rf_grid)]:
        order = np.argsort(grid_obj.cv_results_["mean_test_score"])[::-1][:5]
        for rank, idx in enumerate(order, start=1):
            params_clean = {k.replace("clf__", ""): v for k, v in grid_obj.cv_results_["params"][idx].items()}
            gs_rows.append(
                {
                    "dataset": dataset_label,
                    "with_G1_G2": include_grades,
                    "model": model_name,
                    "rank": rank,
                    "params": json.dumps(params_clean),
                    "cv_f1_mean": round(float(grid_obj.cv_results_["mean_test_score"][idx]), 4),
                    "cv_f1_std": round(float(grid_obj.cv_results_["std_test_score"][idx]), 4),
                }
            )

    # ANOVA + Tukey HSD on 5-fold CV F1 scores
    f_stat, p_val = stats.f_oneway(lr_cv_f1, rf_cv_f1, xgb_cv_f1)
    scores_all = np.concatenate([lr_cv_f1, rf_cv_f1, xgb_cv_f1])
    groups_all = np.array(["Logistic Regression"] * 5 + ["Random Forest"] * 5 + ["XGBoost"] * 5)
    tukey = pairwise_tukeyhsd(endog=scores_all, groups=groups_all, alpha=0.05)
    tukey_rows = []
    for row in tukey._results_table.data[1:]:
        tukey_rows.append(
            {
                "dataset": dataset_label,
                "with_G1_G2": include_grades,
                "anova_f": round(float(f_stat), 4),
                "anova_p": round(float(p_val), 4),
                "group1": row[0],
                "group2": row[1],
                "meandiff": round(float(row[2]), 4),
                "p_adj": round(float(row[3]), 4),
                "lower": round(float(row[4]), 4),
                "upper": round(float(row[5]), 4),
                "reject": bool(row[6]),
            }
        )

    result = {
        "metrics": metric_rows,
        "gender_fairness": gender_fairness_rows,
        "gridsearch": gs_rows,
        "tukey": tukey_rows,
        "best_params": {
            "Random Forest": {k.replace("clf__", ""): v for k, v in rf_grid.best_params_.items()},
            "XGBoost": {k.replace("clf__", ""): v for k, v in xgb_grid.best_params_.items()},
        },
        "smote_counts": {
            "train_before_pass": int((y_train == 1).sum()),
            "train_before_fail": int((y_train == 0).sum()),
        },
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "raw_train": raw_train,
        "raw_test": raw_test,
        "fitted_models": fitted_models,
        "preds_map": preds_map,
        "probs_map": probs_map,
        "feature_cols": feature_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
    }

    # Check exact resampled train counts from fitted LR SMOTENC
    cat_indices = [feature_cols.index(c) for c in cat_cols]
    sm = SMOTENC(categorical_features=cat_indices, random_state=RANDOM_STATE)
    _, y_res = sm.fit_resample(X_train, y_train)
    result["smote_counts"]["train_after_pass"] = int((y_res == 1).sum())
    result["smote_counts"]["train_after_fail"] = int((y_res == 0).sum())

    if save_artifacts:
        result["X_train_res"] = _
        result["y_train_res"] = y_res
        result["cv"] = cv

    return result


def run_regression_suite(df: pd.DataFrame) -> pd.DataFrame:
    """Continuous G3 regression (fills missing Table X referenced in Section 4.2.2)."""
    rows = []
    for include_grades in (True, False):
        feature_cols, cat_cols, num_cols = get_feature_groups(df, include_grades=include_grades)
        X = df[feature_cols].copy()
        for c in ("Medu", "Fedu"):
            if c in X.columns:
                X[c] = X[c].astype(str)
        y = df["G3"].astype(float).to_numpy()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
        cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        regressors = {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=200, max_depth=10, random_state=RANDOM_STATE, n_jobs=-1
            ),
            "XGBoost Regressor": XGBRegressor(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                random_state=RANDOM_STATE,
                n_jobs=1,
            ),
        }

        for name, reg in regressors.items():
            pipe = Pipeline([("prep", make_preprocessor(cat_cols, num_cols)), ("reg", reg)])
            cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2", n_jobs=-1)
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            mse = float(mean_squared_error(y_test, y_pred))
            rmse = float(np.sqrt(mse))
            mae = float(mean_absolute_error(y_test, y_pred))
            r2 = float(r2_score(y_test, y_pred))
            rows.append(
                {
                    "dataset": "unified_1044",
                    "n_total": len(df),
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "with_G1_G2": include_grades,
                    "model": name,
                    "cv_r2_mean": round(float(cv_r2.mean()), 4),
                    "cv_r2_std": round(float(cv_r2.std(ddof=1)), 4),
                    "test_mse": round(mse, 4),
                    "test_rmse": round(rmse, 4),
                    "test_mae": round(mae, 4),
                    "test_r2": round(r2, 4),
                }
            )
    return pd.DataFrame(rows)


def run_threshold_tuning(suite_res: dict) -> tuple[pd.DataFrame, dict]:
    """Optimize XGBoost decision threshold using out-of-fold CV probabilities (no test leakage)."""
    xgb_pipe = suite_res["fitted_models"]["XGBoost"][0]
    X_train, y_train = suite_res["X_train"], suite_res["y_train"]
    X_test, y_test = suite_res["X_test"], suite_res["y_test"]
    cv = suite_res["cv"]

    oof_probs = cross_val_predict(xgb_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    prec_cv, rec_cv, thresh_cv = precision_recall_curve(y_train, oof_probs)
    f1_cv = 2 * (prec_cv[:-1] * rec_cv[:-1]) / np.clip(prec_cv[:-1] + rec_cv[:-1], 1e-12, None)
    best_idx = int(np.argmax(f1_cv))
    best_thresh = float(thresh_cv[best_idx])

    test_probs = suite_res["probs_map"]["XGBoost"]
    rows = []
    for label, thr in [("default_0.50", 0.50), ("oof_optimal", best_thresh)]:
        y_pred = (test_probs >= thr).astype(int)
        for cls_name, cls_val in [("0 (Fail)", 0), ("1 (Pass)", 1)]:
            rows.append(
                {
                    "setting": label,
                    "threshold": round(thr, 4),
                    "class": cls_name,
                    "precision": round(float(precision_score(y_test, y_pred, pos_label=cls_val, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_test, y_pred, pos_label=cls_val, zero_division=0)), 4),
                    "f1_score": round(float(f1_score(y_test, y_pred, pos_label=cls_val, zero_division=0)), 4),
                    "support": int((y_test == cls_val).sum()),
                    "overall_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                }
            )
        rows.append(
            {
                "setting": label,
                "threshold": round(thr, 4),
                "class": "Macro Avg",
                "precision": round(float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4),
                "support": int(len(y_test)),
                "overall_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            }
        )
        rows.append(
            {
                "setting": label,
                "threshold": round(thr, 4),
                "class": "Weighted Avg",
                "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
                "support": int(len(y_test)),
                "overall_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            }
        )

    # Save PR curve figure (OOF training curve + test curve with OOF threshold marked)
    prec_te, rec_te, thresh_te = precision_recall_curve(y_test, test_probs)
    idx_te = int(np.argmin(np.abs(thresh_te - best_thresh))) if len(thresh_te) else 0

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(rec_cv, prec_cv, linestyle="--", color="#4C72B0", label="OOF Train PR Curve (for threshold selection)")
    ax.plot(rec_te, prec_te, linewidth=2.2, color="#1F4E79", label="Hold-out Test PR Curve (n=209)")
    ax.scatter(
        [rec_te[idx_te]],
        [prec_te[idx_te]],
        color="#C0392B",
        s=90,
        zorder=5,
        label=f"Selected Threshold = {best_thresh:.3f} (OOF F1={f1_cv[best_idx]:.3f})",
    )
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curve for Tuned XGBoost (Unified Dataset, N=1044)")
    ax.set_ylim(0.5, 1.02)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curve_xgb.png", dpi=300)
    plt.close(fig)

    info = {
        "oof_optimal_threshold": round(best_thresh, 4),
        "oof_best_f1": round(float(f1_cv[best_idx]), 4),
        "test_f1_at_0.50": round(float(f1_score(y_test, (test_probs >= 0.50).astype(int))), 4),
        "test_f1_at_optimal": round(float(f1_score(y_test, (test_probs >= best_thresh).astype(int))), 4),
        "test_accuracy_at_optimal": round(float(accuracy_score(y_test, (test_probs >= best_thresh).astype(int))), 4),
    }
    return pd.DataFrame(rows), info


def save_lr_eval_figures(suite_res: dict) -> None:
    y_test = suite_res["y_test"]
    y_pred = suite_res["preds_map"]["Logistic Regression"]
    y_prob = suite_res["probs_map"]["Logistic Regression"]
    auc = roc_auc_score(y_test, y_prob)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail (0)", "Pass (1)"],
        yticklabels=["Fail (0)", "Pass (1)"],
        cbar=True,
        ax=ax,
        annot_kws={"size": 14},
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix — Logistic Regression (Hold-out n={len(y_test)})")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix_lr.png", dpi=300)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.plot(fpr, tpr, color="#1F4E79", linewidth=2.2, label=f"Logistic Regression (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve — Logistic Regression (Hold-out n={len(y_test)})")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curve_lr.png", dpi=300)
    plt.close(fig)


def save_fairness_figures(
    ext_xgb_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    inter_stats: dict,
) -> None:
    # 1. Exact |DP| and EO_sum bar chart matching results/extended_fairness_xgb.csv
    x = np.arange(len(ext_xgb_df))
    w = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.bar(x - w / 2, ext_xgb_df["dp_abs"], width=w, color="#2E86AB", label="|Demographic Parity Difference| (|DP|)")
    ax.bar(x + w / 2, ext_xgb_df["eo_max"], width=w, color="#F18F01", label="Equalized Odds Max Gap (max |ΔTPR|, |ΔFPR|)")
    ax.axhline(0.05, color="#C0392B", linestyle="--", linewidth=1.0, alpha=0.75, label="DP Reference Threshold (0.05)")
    ax.set_xticks(x)
    ax.set_xticklabels(ext_xgb_df["sensitive_attribute"], rotation=35, ha="right")
    ax.set_ylabel("Disparity Magnitude")
    ax.set_title("Fairness Disparities Across Sensitive Attributes — Tuned XGBoost (Hold-out n=209)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fairness_dp_eo_bar.png", dpi=300)
    plt.close(fig)

    # 2. Intersectional Sex x Medu positive outcome rates (actual & predicted)
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    xi = np.arange(len(inter_df))
    ax.bar(xi - 0.19, inter_df["actual_pos_rate"], width=0.38, color="#1B998B", label="Actual Pass Rate (G3 ≥ 10)")
    ax.bar(xi + 0.19, inter_df["pred_pos_rate"], width=0.38, color="#3B5B92", label="XGBoost Predicted Pass Rate")
    labels = [f"{r['group']}\n(n={r['n']})" for _, r in inter_df.iterrows()]
    ax.set_xticks(xi)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Positive Outcome Rate")
    gap_note = inter_stats.get("pred_dp_gap_n_ge_5", inter_stats.get("pred_dp_gap_all"))
    ax.set_title(
        f"Intersectional Positive Outcome Rates (Sex × Medu, Hold-out n=209)\n"
        f"Predicted Max–Min Gap (subgroups n≥5): {gap_note:.3f}"
    )
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "intersectional_sex_medu.png", dpi=300)
    plt.close(fig)


def save_explainability_artifacts(
    suite_with: dict,
    suite_no: dict,
) -> dict:
    """Generate SHAP summary plots (XGB, LR), early-warning SHAP bar (no G1/G2), and LIME instance."""
    # Helper to extract transformed matrices & names
    def _transform_pair(suite: dict, model_name: str):
        pipe = suite["fitted_models"][model_name][0]
        prep = pipe.named_steps["prep"]
        clf = pipe.named_steps["clf"]
        X_tr_res = suite["X_train_res"]
        X_tr_t = prep.transform(X_tr_res)
        X_te_t = prep.transform(suite["X_test"])
        feat_names = list(prep.get_feature_names_out())
        return clf, pd.DataFrame(X_tr_t, columns=feat_names), pd.DataFrame(X_te_t, columns=feat_names), feat_names

    def _xgb_shap_values(clf, Xtr_df: pd.DataFrame, Xte_df: pd.DataFrame) -> np.ndarray:
        try:
            return shap.TreeExplainer(clf).shap_values(Xte_df)
        except Exception:
            bg = shap.kmeans(Xtr_df, 25)
            explainer = shap.KernelExplainer(lambda x: clf.predict_proba(x)[:, 1], bg)
            return explainer.shap_values(Xte_df, nsamples=100)

    # 1. SHAP summary for XGBoost (with G1/G2)
    xgb_clf, Xtr_xgb, Xte_xgb, _ = _transform_pair(suite_with, "XGBoost")
    sv_xgb = _xgb_shap_values(xgb_clf, Xtr_xgb, Xte_xgb)
    plt.figure(figsize=(8.5, 6.2))
    shap.summary_plot(sv_xgb, Xte_xgb, max_display=20, show=False)
    plt.title("SHAP Summary Plot — Tuned XGBoost (With G1 & G2, Hold-out n=209)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary_xgb.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    # 2. SHAP summary for Logistic Regression (with G1/G2)
    lr_clf, Xtr_lr, Xte_lr, _ = _transform_pair(suite_with, "Logistic Regression")
    explainer_lr = shap.LinearExplainer(lr_clf, Xtr_lr)
    sv_lr = explainer_lr.shap_values(Xte_lr)
    plt.figure(figsize=(8.5, 6.2))
    shap.summary_plot(sv_lr, Xte_lr, max_display=20, show=False)
    plt.title("SHAP Summary Plot — Logistic Regression (With G1 & G2, Hold-out n=209)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary_lr.png", dpi=300, bbox_inches="tight")
    plt.close("all")

    # 3. SHAP bar chart for early-warning XGBoost WITHOUT G1 & G2 (transparently labeled!)
    xgb_no_clf, Xtr_xgb_no, Xte_xgb_no, _ = _transform_pair(suite_no, "XGBoost")
    sv_no = _xgb_shap_values(xgb_no_clf, Xtr_xgb_no, Xte_xgb_no)
    mean_abs = np.abs(sv_no).mean(axis=0)
    top_df = (
        pd.DataFrame({"feature": Xte_xgb_no.columns, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .head(20)
        .iloc[::-1]
    )
    fig, ax = plt.subplots(figsize=(8.2, 6.0))
    ax.barh(top_df["feature"], top_df["mean_abs_shap"], color="#2E86AB")
    ax.set_xlabel("Mean |SHAP value| (impact on model output magnitude)")
    ax.set_title("Global SHAP Feature Importance — Early-Warning XGBoost (Without G1 & G2)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_bar_early_no_g1g2.png", dpi=300)
    plt.close(fig)

    # 4. LIME explanation on a representative hold-out student (consistent colors: green=Pass, red=Fail)
    lime_explainer = LimeTabularExplainer(
        training_data=Xtr_lr.to_numpy(),
        feature_names=list(Xtr_lr.columns),
        class_names=["Fail", "Pass"],
        mode="classification",
        random_state=RANDOM_STATE,
    )
    probs_lr = suite_with["probs_map"]["Logistic Regression"]
    # Choose a borderline test student (closest to 0.5 probability) for an informative local explanation
    rep_idx = int(np.argmin(np.abs(probs_lr - 0.5)))
    exp = lime_explainer.explain_instance(
        data_row=Xte_lr.iloc[rep_idx].to_numpy(),
        predict_fn=lr_clf.predict_proba,
        num_features=10,
    )
    contrib = exp.as_list()  # list of (feature_rule, weight toward Pass=1)
    contrib_sorted = sorted(contrib, key=lambda kv: abs(kv[1]))
    labels = [c[0] for c in contrib_sorted]
    vals = [float(c[1]) for c in contrib_sorted]
    colors = ["#2A9D8F" if v >= 0 else "#C0392B" for v in vals]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    bars = ax.barh(labels, vals, color=colors)
    ax.axvline(0.0, color="#333333", linewidth=0.9)
    max_abs = max(abs(v) for v in vals) if vals else 0.1
    ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.04 if v >= 0 else -max_abs * 0.04
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax.set_xlabel("Local LIME Contribution (Green: toward Pass [1], Red: toward Fail [0])")
    true_lbl = int(suite_with["y_test"][rep_idx])
    pred_lbl = int(suite_with["preds_map"]["Logistic Regression"][rep_idx])
    ax.set_title(
        f"LIME Local Explanation — Logistic Regression\n"
        f"Test Index #{rep_idx} | True={'Pass' if true_lbl==1 else 'Fail'}, "
        f"Pred={'Pass' if pred_lbl==1 else 'Fail'}, P(Pass)={probs_lr[rep_idx]:.3f}",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "lime_instance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    lime_info = {
        "test_row_position": rep_idx,
        "true_label": true_lbl,
        "predicted_label": pred_lbl,
        "predicted_prob_pass": round(float(probs_lr[rep_idx]), 4),
        "contributions": [{"feature_rule": k, "weight_toward_pass": round(float(v), 4)} for k, v in contrib],
    }
    with open(RESULTS_DIR / "lime_instance.json", "w", encoding="utf-8") as f:
        json.dump(lime_info, f, indent=2)

    return lime_info


def save_scatter_plots(df: pd.DataFrame) -> None:
    specs = [
        ("G1", "G1 (First Period Grade)", "g1_g3_scatter.png", "#2E86AB"),
        ("G2", "G2 (Second Period Grade)", "g2_g3_scatter.png", "#2A9D8F"),
        ("absences", "Absences", "absences_g3_scatter.png", "#C0392B"),
        ("failures", "Past Class Failures", "failures_g3_scatter.png", "#7E57C2"),
    ]
    for col, xlabel, fname, color in specs:
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        ax.scatter(df[col], df["G3"], alpha=0.45, s=28, color=color, edgecolors="none")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("G3 (Final Grade)")
        corr = float(df[col].corr(df["G3"]))
        ax.set_title(f"{col} vs. G3 (Unified Dataset, N={len(df)}, r={corr:.3f})")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / fname, dpi=300)
        plt.close(fig)


def save_error_analysis(suite_res: dict) -> pd.DataFrame:
    raw_test = suite_res["raw_test"]
    y_test = suite_res["y_test"]
    y_pred = suite_res["preds_map"]["Logistic Regression"]
    y_prob = suite_res["probs_map"]["Logistic Regression"]
    mis_idx = np.where(y_test != y_pred)[0]
    rows = []
    for i in mis_idx:
        err_type = "False Negative" if (y_test[i] == 1 and y_pred[i] == 0) else "False Positive"
        rows.append(
            {
                "test_idx": int(i),
                "school": raw_test.loc[i, "school"],
                "sex": raw_test.loc[i, "sex"],
                "age": int(raw_test.loc[i, "age"]),
                "studytime": int(raw_test.loc[i, "studytime"]),
                "failures": int(raw_test.loc[i, "failures"]),
                "absences": int(raw_test.loc[i, "absences"]),
                "G1": int(raw_test.loc[i, "G1"]),
                "G2": int(raw_test.loc[i, "G2"]),
                "G3": int(raw_test.loc[i, "G3"]),
                "true_label": int(y_test[i]),
                "prediction": int(y_pred[i]),
                "prob_pass": round(float(y_prob[i]), 4),
                "error_type": err_type,
            }
        )
    err_df = pd.DataFrame(rows)
    err_df.to_csv(RESULTS_DIR / "error_analysis.csv", index=False)
    return err_df


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/8] Loading UCI Student Performance datasets...")
    unified, mat, por = load_datasets()
    print(f"      student-mat={len(mat)}, student-por={len(por)}, unified={len(unified)}")

    print("[2/8] Running classification benchmarks (leak-free SMOTENC + 5-fold CV)...")
    suite_u_with = evaluate_classification_suite(unified, "unified_1044", include_grades=True, save_artifacts=True)
    suite_u_no = evaluate_classification_suite(unified, "unified_1044", include_grades=False, save_artifacts=True)
    suite_m_with = evaluate_classification_suite(mat, "math_395", include_grades=True, save_artifacts=False)
    suite_m_no = evaluate_classification_suite(mat, "math_395", include_grades=False, save_artifacts=False)

    all_metrics = (
        suite_u_with["metrics"]
        + suite_u_no["metrics"]
        + suite_m_with["metrics"]
        + suite_m_no["metrics"]
    )
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(RESULTS_DIR / "classification_metrics.csv", index=False)

    gs_df = pd.DataFrame(
        suite_u_with["gridsearch"]
        + suite_u_no["gridsearch"]
        + suite_m_with["gridsearch"]
        + suite_m_no["gridsearch"]
    )
    gs_df.to_csv(RESULTS_DIR / "gridsearch_cv_results.csv", index=False)

    tukey_df = pd.DataFrame(suite_u_with["tukey"] + suite_u_no["tukey"])
    tukey_df.to_csv(RESULTS_DIR / "tukey_hsd_f1.csv", index=False)

    gender_df = pd.DataFrame(
        suite_u_with["gender_fairness"] + suite_u_no["gender_fairness"]
    )
    gender_df.to_csv(RESULTS_DIR / "fairness_gender_models.csv", index=False)

    print("[3/8] Running continuous G3 regression (fills Section 4.2.2 'Table X')...")
    reg_df = run_regression_suite(unified)
    reg_df.to_csv(RESULTS_DIR / "regression_g3_metrics.csv", index=False)

    print("[4/8] Running out-of-fold threshold optimization (XGBoost, N=1044)...")
    thr_df, thr_info = run_threshold_tuning(suite_u_with)
    thr_df.to_csv(RESULTS_DIR / "threshold_optimization.csv", index=False)

    print("[5/8] Running fairness audits (12 sensitive attributes + intersectional)...")
    ext_xgb = audit_all_attributes(
        suite_u_with["y_test"], suite_u_with["preds_map"]["XGBoost"], suite_u_with["raw_test"]
    )
    ext_xgb.to_csv(RESULTS_DIR / "extended_fairness_xgb.csv", index=False)

    ext_lr = audit_all_attributes(
        suite_u_with["y_test"], suite_u_with["preds_map"]["Logistic Regression"], suite_u_with["raw_test"]
    )
    ext_lr.to_csv(RESULTS_DIR / "extended_fairness_lr.csv", index=False)

    agg_xgb = audit_all_attributes(
        suite_u_with["y_test"],
        suite_u_with["preds_map"]["XGBoost"],
        suite_u_with["raw_test"],
        indicators=build_aggregate_indicators(suite_u_with["raw_test"]),
    )
    agg_xgb.to_csv(RESULTS_DIR / "aggregate_fairness_xgb.csv", index=False)

    subgroup_cols = ["sensitive_attribute", "n_priv", "n_unpriv", "acc_priv", "acc_unpriv", "f1_priv", "f1_unpriv"]
    ext_xgb[subgroup_cols].to_csv(RESULTS_DIR / "subgroup_performance_xgb.csv", index=False)

    inter_df, inter_stats = compute_intersectional_sex_medu(
        suite_u_with["raw_test"], suite_u_with["y_test"], suite_u_with["preds_map"]["XGBoost"]
    )
    inter_df.to_csv(RESULTS_DIR / "intersectional_fairness.csv", index=False)

    print("[6/8] Running PyTorch Adversarial Debiasing lambda sensitivity (5 seeds x 6 lambdas)...")
    prep_adv = make_preprocessor(suite_u_with["cat_cols"], suite_u_with["num_cols"])
    X_tr_adv = prep_adv.fit_transform(suite_u_with["X_train"])
    X_te_adv = prep_adv.transform(suite_u_with["X_test"])
    A_tr_adv = np.column_stack(
        [
            (suite_u_with["raw_train"]["sex"] == "M").astype(int).to_numpy(),
            (suite_u_with["raw_train"]["school"] == "MS").astype(int).to_numpy(),
        ]
    )
    A_te_dict = {
        "sex_M": (suite_u_with["raw_test"]["sex"] == "M").astype(int).to_numpy(),
        "school_MS": (suite_u_with["raw_test"]["school"] == "MS").astype(int).to_numpy(),
    }
    adv_raw, adv_summary = run_lambda_sensitivity(
        X_train=X_tr_adv,
        y_train=suite_u_with["y_train"],
        A_train=A_tr_adv,
        X_test=X_te_adv,
        y_test=suite_u_with["y_test"],
        A_test_dict=A_te_dict,
        lambdas=[0.0, 0.1, 0.3, 0.5, 0.7, 0.9],
        seeds=[42, 100, 2024, 2025, 7],
        epochs=50,
    )
    adv_raw.to_csv(RESULTS_DIR / "adversarial_debiasing_raw_seeds.csv", index=False)
    adv_summary.to_csv(RESULTS_DIR / "adversarial_debiasing_lambda.csv", index=False)

    print("[7/8] Generating evaluation, fairness, explainability (SHAP/LIME), and scatter figures...")
    save_lr_eval_figures(suite_u_with)
    save_fairness_figures(ext_xgb, inter_df, inter_stats)
    lime_info = save_explainability_artifacts(suite_u_with, suite_u_no)
    save_scatter_plots(unified)
    err_df = save_error_analysis(suite_u_with)

    print("[8/8] Writing results/summary.json...")
    summary = {
        "datasets": {
            "student_mat_rows": int(len(mat)),
            "student_por_rows": int(len(por)),
            "unified_rows": int(len(unified)),
            "unified_pass_rate": round(float((unified["G3"] >= 10).mean()), 4),
            "math_pass_rate": round(float((mat["G3"] >= 10).mean()), 4),
            "unified_smote_train_counts": suite_u_with["smote_counts"],
            "math_smote_train_counts": suite_m_with["smote_counts"],
        },
        "best_hyperparameters_unified_with_G1_G2": suite_u_with["best_params"],
        "threshold_optimization_xgb": thr_info,
        "intersectional_sex_medu_stats": inter_stats,
        "lr_error_analysis_counts": {
            "total_errors": int(len(err_df)),
            "false_negatives": int((err_df["error_type"] == "False Negative").sum()) if len(err_df) else 0,
            "false_positives": int((err_df["error_type"] == "False Positive").sum()) if len(err_df) else 0,
        },
        "lime_instance_summary": lime_info,
    }
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("ALL EXPERIMENTS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
