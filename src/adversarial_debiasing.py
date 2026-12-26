"""PyTorch Adversarial Debiasing for binary classification.

Implements the predictor–adversary game described in Section 3.6–3.7 of the paper:
    L_total = L_pred(y, y_hat) - lambda * L_adv(A, A_hat)
trained over 50 epochs using the Adam optimizer across multiple random seeds.

Uses a Gradient Reversal Layer (GRL) to train the predictor and adversary
end-to-end with stable gradients, strictly fitting preprocessing on training
data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.autograd import Function

from fairness_metrics import compute_group_fairness


class _GradientReversalFn(Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, lambda_adv: float) -> torch.Tensor:
        ctx.lambda_adv = lambda_adv
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.lambda_adv * grad_output, None


def grad_reverse(x: torch.Tensor, lambda_adv: float) -> torch.Tensor:
    return _GradientReversalFn.apply(x, lambda_adv)


class AdversarialDebiasingNet(nn.Module):
    """MLP predictor with shared latent representation and sensitive-attribute adversary."""

    def __init__(self, input_dim: int, num_sensitive: int, hidden_dim: int = 32, latent_dim: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, latent_dim),
            nn.ReLU(),
        )
        self.predictor_head = nn.Linear(latent_dim, 1)
        self.adversary_head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, num_sensitive),
        )

    def forward(self, x: torch.Tensor, lambda_adv: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        y_logit = self.predictor_head(z).squeeze(-1)
        z_rev = grad_reverse(z, lambda_adv)
        a_logits = self.adversary_head(z_rev)
        return y_logit, a_logits


def _set_seed(seed: int) -> None:
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_and_evaluate_once(
    X_train: np.ndarray,
    y_train: np.ndarray,
    A_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    A_test_dict: dict[str, np.ndarray],
    lambda_adv: float,
    seed: int = 42,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 64,
) -> dict[str, float]:
    """Train one AdversarialDebiasingNet and return hold-out test metrics."""
    _set_seed(seed)
    device = torch.device("cpu")

    X_tr = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_tr = torch.tensor(y_train, dtype=torch.float32, device=device)
    A_tr = torch.tensor(A_train, dtype=torch.float32, device=device)
    if A_tr.ndim == 1:
        A_tr = A_tr.unsqueeze(1)

    X_te = torch.tensor(X_test, dtype=torch.float32, device=device)

    model = AdversarialDebiasingNet(input_dim=X_tr.shape[1], num_sensitive=A_tr.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()

    n_samples = X_tr.shape[0]
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            idx = perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            ab = A_tr[idx]

            optimizer.zero_grad()
            y_logit, a_logits = model(xb, lambda_adv=lambda_adv)
            loss_pred = bce(y_logit, yb)
            loss_adv = bce(a_logits, ab)
            # With GRL, minimizing (loss_pred + loss_adv) optimizes:
            # - adversary parameters to minimize loss_adv
            # - encoder parameters to minimize (loss_pred - lambda_adv * loss_adv)
            loss = loss_pred + loss_adv if lambda_adv > 0 else loss_pred
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits_te, _ = model(X_te, lambda_adv=0.0)
        probs_te = torch.sigmoid(logits_te).cpu().numpy()
    preds_te = (probs_te >= 0.5).astype(int)

    acc = float(accuracy_score(y_test, preds_te))
    f1 = float(f1_score(y_test, preds_te, zero_division=0))
    auc = float(roc_auc_score(y_test, probs_te))

    out = {
        "lambda": float(lambda_adv),
        "seed": int(seed),
        "accuracy": acc,
        "f1": f1,
        "auc": auc,
    }

    dp_list, eo_sum_list, eo_max_list, eod_list = [], [], [], []
    for name, g_te in A_test_dict.items():
        fm = compute_group_fairness(y_test, preds_te, g_te)
        out[f"dp_abs_{name}"] = fm["dp_abs"]
        out[f"eo_sum_{name}"] = fm["eo_sum"]
        out[f"eo_max_{name}"] = fm["eo_max"]
        out[f"eod_abs_{name}"] = fm["eod_abs"]
        dp_list.append(fm["dp_abs"])
        eo_sum_list.append(fm["eo_sum"])
        eo_max_list.append(fm["eo_max"])
        eod_list.append(fm["eod_abs"])

    out["dp_abs_mean"] = float(np.nanmean(dp_list))
    out["eo_sum_mean"] = float(np.nanmean(eo_sum_list))
    out["eo_max_mean"] = float(np.nanmean(eo_max_list))
    out["eod_abs_mean"] = float(np.nanmean(eod_list))
    return out


def run_lambda_sensitivity(
    X_train: np.ndarray,
    y_train: np.ndarray,
    A_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    A_test_dict: dict[str, np.ndarray],
    lambdas: list[float] | None = None,
    seeds: list[int] | None = None,
    epochs: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run adversarial debiasing across lambda values and multiple random seeds."""
    if lambdas is None:
        lambdas = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    if seeds is None:
        seeds = [42, 100, 2024, 2025, 7]

    records = []
    for lam in lambdas:
        for seed in seeds:
            rec = train_and_evaluate_once(
                X_train=X_train,
                y_train=y_train,
                A_train=A_train,
                X_test=X_test,
                y_test=y_test,
                A_test_dict=A_test_dict,
                lambda_adv=lam,
                seed=seed,
                epochs=epochs,
            )
            records.append(rec)

    raw_df = pd.DataFrame(records)
    agg_cols = [c for c in raw_df.columns if c not in ("lambda", "seed")]
    summary_rows = []
    for lam, grp in raw_df.groupby("lambda", sort=True):
        row: dict[str, float] = {"lambda": float(lam), "n_seeds": int(len(grp))}
        for col in agg_cols:
            row[f"{col}_mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_std"] = round(float(grp[col].std(ddof=1)), 4)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    return raw_df, summary_df
