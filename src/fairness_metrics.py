"""Fairness metrics and subgroup auditing utilities.

Implements Demographic Parity difference (DP), Equalized Odds difference (EO),
Equal Opportunity difference (EOD), subgroup performance metrics, and
intersectional (sex x Medu) audits used in:

Kesgin, K., Kiraz, S., Kosunalp, S., & Stoycheva, B. (2025).
Beyond Performance: Explaining and Ensuring Fairness in Student Academic
Performance Prediction with Machine Learning. Applied Sciences, 15(15), 8409.
https://doi.org/10.3390/app15158409
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


SENSITIVE_ATTR_NAMES = [
    "sex_M",
    "school_MS",
    "Pstatus_T",
    "famsize_LE3",
    "Medu_1",
    "Medu_2",
    "Medu_3",
    "Medu_4",
    "Fedu_1",
    "Fedu_2",
    "Fedu_3",
    "Fedu_4",
]


def build_sensitive_indicators(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return binary subgroup indicators (1 vs 0) for the 12 sensitive features."""
    return {
        "sex_M": (df["sex"] == "M").astype(int).to_numpy(),
        "school_MS": (df["school"] == "MS").astype(int).to_numpy(),
        "Pstatus_T": (df["Pstatus"] == "T").astype(int).to_numpy(),
        "famsize_LE3": (df["famsize"] == "LE3").astype(int).to_numpy(),
        "Medu_1": (df["Medu"] == 1).astype(int).to_numpy(),
        "Medu_2": (df["Medu"] == 2).astype(int).to_numpy(),
        "Medu_3": (df["Medu"] == 3).astype(int).to_numpy(),
        "Medu_4": (df["Medu"] == 4).astype(int).to_numpy(),
        "Fedu_1": (df["Fedu"] == 1).astype(int).to_numpy(),
        "Fedu_2": (df["Fedu"] == 2).astype(int).to_numpy(),
        "Fedu_3": (df["Fedu"] == 3).astype(int).to_numpy(),
        "Fedu_4": (df["Fedu"] == 4).astype(int).to_numpy(),
    }


def build_aggregate_indicators(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return high-level binary sensitive indicators (sex, school, Medu, Pstatus, famsize)."""
    return {
        "sex": (df["sex"] == "M").astype(int).to_numpy(),
        "school": (df["school"] == "MS").astype(int).to_numpy(),
        "Medu_high": (df["Medu"] >= 3).astype(int).to_numpy(),
        "Pstatus": (df["Pstatus"] == "T").astype(int).to_numpy(),
        "famsize": (df["famsize"] == "LE3").astype(int).to_numpy(),
    }


def _safe_rate(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def compute_group_fairness(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group: np.ndarray,
) -> dict[str, float]:
    """Compute fairness and subgroup performance metrics for a binary group vector.

    Follows Section 3.6 of the paper:
      - DP_signed = P(y_hat=1 | A=1) - P(y_hat=1 | A=0)
      - DP_abs    = |P(y_hat=1 | A=1) - P(y_hat=1 | A=0)|
      - EO_sum    = |TPR_{A=0} - TPR_{A=1}| + |FPR_{A=0} - FPR_{A=1}|
      - EO_max    = max(|TPR_{A=0} - TPR_{A=1}|, |FPR_{A=0} - FPR_{A=1}|)
      - EOD       = |TPR_{A=0} - TPR_{A=1}|
    """
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    group = np.asarray(group, dtype=int)

    mask_priv = group == 1
    mask_unpriv = group == 0

    n_priv = int(mask_priv.sum())
    n_unpriv = int(mask_unpriv.sum())

    pos_priv = float(y_pred[mask_priv].mean()) if n_priv > 0 else float("nan")
    pos_unpriv = float(y_pred[mask_unpriv].mean()) if n_unpriv > 0 else float("nan")
    dp_signed = pos_priv - pos_unpriv
    dp_abs = abs(dp_signed)

    def _tpr_fpr(yt: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
        tp = float(((yt == 1) & (yp == 1)).sum())
        fn = float(((yt == 1) & (yp == 0)).sum())
        fp = float(((yt == 0) & (yp == 1)).sum())
        tn = float(((yt == 0) & (yp == 0)).sum())
        return _safe_rate(tp, tp + fn), _safe_rate(fp, fp + tn)

    tpr_priv, fpr_priv = _tpr_fpr(y_true[mask_priv], y_pred[mask_priv])
    tpr_unpriv, fpr_unpriv = _tpr_fpr(y_true[mask_unpriv], y_pred[mask_unpriv])

    tpr_diff = abs(tpr_unpriv - tpr_priv)
    fpr_diff = abs(fpr_unpriv - fpr_priv)
    eo_sum = (
        tpr_diff + fpr_diff
        if not (np.isnan(tpr_diff) or np.isnan(fpr_diff))
        else float("nan")
    )
    eo_max = (
        max(tpr_diff, fpr_diff)
        if not (np.isnan(tpr_diff) or np.isnan(fpr_diff))
        else float("nan")
    )

    acc_priv = float(accuracy_score(y_true[mask_priv], y_pred[mask_priv])) if n_priv > 0 else float("nan")
    acc_unpriv = float(accuracy_score(y_true[mask_unpriv], y_pred[mask_unpriv])) if n_unpriv > 0 else float("nan")
    f1_priv = float(f1_score(y_true[mask_priv], y_pred[mask_priv], zero_division=0)) if n_priv > 0 else float("nan")
    f1_unpriv = float(f1_score(y_true[mask_unpriv], y_pred[mask_unpriv], zero_division=0)) if n_unpriv > 0 else float("nan")

    return {
        "n_priv": n_priv,
        "n_unpriv": n_unpriv,
        "pos_rate_priv": round(pos_priv, 4),
        "pos_rate_unpriv": round(pos_unpriv, 4),
        "dp_signed": round(dp_signed, 4),
        "dp_abs": round(dp_abs, 4),
        "tpr_priv": round(tpr_priv, 4),
        "tpr_unpriv": round(tpr_unpriv, 4),
        "fpr_priv": round(fpr_priv, 4),
        "fpr_unpriv": round(fpr_unpriv, 4),
        "eod_abs": round(tpr_diff, 4),
        "eo_sum": round(eo_sum, 4),
        "eo_max": round(eo_max, 4),
        "acc_priv": round(acc_priv, 4),
        "acc_unpriv": round(acc_unpriv, 4),
        "f1_priv": round(f1_priv, 4),
        "f1_unpriv": round(f1_unpriv, 4),
    }


def audit_all_attributes(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    raw_df: pd.DataFrame,
    indicators: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Compute fairness metrics across all sensitive indicators."""
    if indicators is None:
        indicators = build_sensitive_indicators(raw_df)
    rows = []
    for attr_name, group in indicators.items():
        metrics = compute_group_fairness(y_true, y_pred, group)
        rows.append({"sensitive_attribute": attr_name, **metrics})
    return pd.DataFrame(rows)


def compute_intersectional_sex_medu(
    raw_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compute positive outcome rates across sex x Medu intersectional subgroups."""
    tmp = pd.DataFrame(
        {
            "sex": raw_df["sex"].to_numpy(),
            "Medu": raw_df["Medu"].to_numpy(),
            "y_true": np.asarray(y_true, dtype=int),
        }
    )
    if y_pred is not None:
        tmp["y_pred"] = np.asarray(y_pred, dtype=int)

    rows = []
    for (sex, medu), grp in tmp.groupby(["sex", "Medu"], sort=True):
        row = {
            "group": f"{sex}, Medu={medu}",
            "sex": sex,
            "Medu": int(medu),
            "n": int(len(grp)),
            "actual_pos_rate": round(float(grp["y_true"].mean()), 4),
        }
        if y_pred is not None:
            row["pred_pos_rate"] = round(float(grp["y_pred"].mean()), 4)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    stats = {
        "actual_dp_gap_all": round(float(out_df["actual_pos_rate"].max() - out_df["actual_pos_rate"].min()), 4),
    }
    major = out_df[out_df["n"] >= 5]
    if len(major) >= 2:
        stats["actual_dp_gap_n_ge_5"] = round(float(major["actual_pos_rate"].max() - major["actual_pos_rate"].min()), 4)
    if y_pred is not None:
        stats["pred_dp_gap_all"] = round(float(out_df["pred_pos_rate"].max() - out_df["pred_pos_rate"].min()), 4)
        if len(major) >= 2:
            stats["pred_dp_gap_n_ge_5"] = round(float(major["pred_pos_rate"].max() - major["pred_pos_rate"].min()), 4)
    return out_df, stats
