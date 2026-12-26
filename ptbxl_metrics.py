"""Exact evaluation, calibration, and paired bootstrap metrics for PTB-XL v1.0.3.

Implements canonical Strodthoff et al. (IEEE JBHI 2021, DOI 10.1109/jbhi.2020.3022989)
macro-AUROC evaluation on Fold 10 alongside clinical probability calibration metrics
(multi-label Brier score and 15-bin Expected Calibration Error) and Fold-9
temperature scaling (zero Fold-10 leakage).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.metrics import roc_auc_score


# Verbatim official Fold-10 macro-AUROC leaderboard values from
# helme/ecg_ptbxl_benchmarking README.md (Strodthoff et al., IEEE JBHI 2021,
# DOI: 10.1109/jbhi.2020.3022989). Values in parentheses in the official table
# are 95% bootstrap half-widths (in last two digits).
STRODTHOFF_2021_PUBLISHED: Dict[str, Dict[str, float]] = {
    "superdiagnostic": {
        "resnet1d_wang": 0.930,
        "xresnet1d101": 0.928,
        "lstm": 0.927,
        "fcn_wang": 0.925,
        "inception1d": 0.921,
        "lstm_bidir": 0.921,
        "Wavelet+NN": 0.874,
    },
    "subdiagnostic": {
        "inception1d": 0.930,
        "xresnet1d101": 0.929,
        "lstm": 0.928,
        "resnet1d_wang": 0.928,
        "fcn_wang": 0.927,
        "lstm_bidir": 0.923,
        "Wavelet+NN": 0.859,
    },
    "diagnostic": {
        "xresnet1d101": 0.937,
        "resnet1d_wang": 0.936,
        "lstm_bidir": 0.932,
        "inception1d": 0.931,
        "lstm": 0.927,
        "fcn_wang": 0.926,
        "Wavelet+NN": 0.855,
    },
}


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid."""
    x = np.clip(logits, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def probs_to_logits(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Invert probabilities into log-odds safely."""
    p = np.clip(probs, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def binary_cross_entropy_from_logits(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Mean multi-label binary cross-entropy from logits."""
    z = np.clip(logits, -40.0, 40.0)
    loss = np.maximum(z, 0.0) - z * y_true + np.log1p(np.exp(-np.abs(z)))
    return float(np.mean(loss))


def compute_macro_auroc(
    y_true: np.ndarray, y_prob: np.ndarray
) -> Tuple[float, np.ndarray, int]:
    """Compute macro-AUROC and per-class AUROC across all valid classes."""
    n_classes = y_true.shape[1]
    per_class = np.full(n_classes, np.nan, dtype=np.float64)
    for c in range(n_classes):
        yt = y_true[:, c]
        if yt.min() < yt.max():
            per_class[c] = float(roc_auc_score(yt, y_prob[:, c]))
    valid = ~np.isnan(per_class)
    macro = float(np.mean(per_class[valid])) if np.any(valid) else float("nan")
    return macro, per_class, int(np.sum(valid))


def compute_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean multi-label Brier score (mean squared probability error)."""
    diff = np.asarray(y_prob, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
    return float(np.mean(diff * diff))


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15
) -> float:
    """Multi-label Expected Calibration Error (ECE) over flattened binary decisions."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.clip(np.asarray(y_prob, dtype=np.float64).ravel(), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = yt.size
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            avg_conf = float(np.mean(yp[mask]))
            avg_acc = float(np.mean(yt[mask]))
            ece += (cnt / n) * abs(avg_acc - avg_conf)
    return float(ece)


def fit_temperature_val(y_val: np.ndarray, logits_val: np.ndarray) -> float:
    """Fit scalar temperature T* > 0 strictly on Fold-9 validation logits (NLL)."""
    res = minimize_scalar(
        lambda t: binary_cross_entropy_from_logits(y_val, logits_val / t),
        bounds=(0.25, 5.0),
        method="bounded",
    )
    return float(res.x)


def fit_simplex_weights_val(
    y_val: np.ndarray,
    model_logits_val: Sequence[np.ndarray],
    n_random_starts: int = 1500,
    seed: int = 42,
) -> np.ndarray:
    """Fit non-negative simplex weights strictly on Fold-9 validation set.

    Optimizes Fold-9 macro-AUROC with a tiny NLL tie-breaker (1e-3 * BCE) so
    weights maximize clinical discrimination while preferring well-calibrated
    ensembles. Zero Fold-10 access.
    """
    m = len(model_logits_val)
    stacked = np.stack([np.asarray(x, dtype=np.float64) for x in model_logits_val], axis=0)
    rng = np.random.default_rng(seed)

    def score_weights(w: np.ndarray) -> float:
        z = np.tensordot(w, stacked, axes=([0], [0]))
        p = sigmoid(z)
        auc, _, _ = compute_macro_auroc(y_val, p)
        bce = binary_cross_entropy_from_logits(y_val, z)
        return auc - 1e-3 * bce

    # Deterministic candidates: uniform, each single model, equal neural-only, pairwise blends
    candidates: List[np.ndarray] = [np.ones(m, dtype=np.float64) / m]
    for i in range(m):
        e = np.zeros(m, dtype=np.float64)
        e[i] = 1.0
        candidates.append(e)
    for i in range(m):
        for j in range(i + 1, m):
            for a in (0.25, 0.5, 0.75):
                v = np.zeros(m, dtype=np.float64)
                v[i] = a
                v[j] = 1.0 - a
                candidates.append(v)
    # Dirichlet random exploration on the simplex
    for alpha in (0.5, 1.0, 2.5):
        draws = rng.dirichlet(np.full(m, alpha), size=n_random_starts // 3)
        for row in draws:
            candidates.append(row)

    best_w = candidates[0]
    best_s = -1e9
    for w in candidates:
        s = score_weights(w)
        if s > best_s:
            best_s = s
            best_w = w.copy()

    # Local Powell/Nelder-Mead refinement in softmax parameterization
    init_u = np.log(np.clip(best_w, 1e-4, 1.0))

    def neg_obj(u: np.ndarray) -> float:
        eu = np.exp(u - np.max(u))
        w = eu / np.sum(eu)
        return -score_weights(w)

    res = minimize(
        neg_obj,
        init_u,
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-5},
    )
    eu = np.exp(res.x - np.max(res.x))
    w_opt = eu / np.sum(eu)
    if score_weights(w_opt) > best_s:
        best_w = w_opt
    best_w = np.clip(best_w, 0.0, 1.0)
    best_w /= np.sum(best_w)
    return best_w


def paired_bootstrap_auroc(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Paired bootstrap test comparing Model A vs Model B on macro-AUROC.

    Returns mean delta (A - B), 95% CI, and two-sided / one-sided p-values.
    """
    rng = np.random.default_rng(seed)
    n = y_true.shape[0]
    obs_a, _, _ = compute_macro_auroc(y_true, prob_a)
    obs_b, _, _ = compute_macro_auroc(y_true, prob_b)
    obs_delta = obs_a - obs_b

    deltas = np.empty(n_resamples, dtype=np.float64)
    valid_cnt = 0
    attempts = 0
    max_attempts = n_resamples * 5
    while valid_cnt < n_resamples and attempts < max_attempts:
        attempts += 1
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        # Ensure every class present in full test set has both 0 and 1 in bootstrap sample
        # (skip only if a resample degenerates completely)
        auc_a, _, na = compute_macro_auroc(yt, prob_a[idx])
        auc_b, _, nb = compute_macro_auroc(yt, prob_b[idx])
        if na == nb and not np.isnan(auc_a) and not np.isnan(auc_b):
            deltas[valid_cnt] = auc_a - auc_b
            valid_cnt += 1

    deltas = deltas[:valid_cnt]
    ci_lo = float(np.quantile(deltas, 0.025))
    ci_hi = float(np.quantile(deltas, 0.975))
    # One-sided p-value: probability that A <= B under bootstrap distribution
    p_one_sided = float((np.sum(deltas <= 0.0) + 1) / (valid_cnt + 1))
    p_two_sided = float(min(1.0, 2.0 * min(p_one_sided, 1.0 - p_one_sided + 2.0 / (valid_cnt + 1))))
    return {
        "auroc_a": float(obs_a),
        "auroc_b": float(obs_b),
        "delta": float(obs_delta),
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "p_one_sided": p_one_sided,
        "p_two_sided": p_two_sided,
        "n_resamples": int(valid_cnt),
    }


def evaluate_taxonomy_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> Dict[str, object]:
    """Full metric bundle for one model on one diagnostic taxonomy."""
    macro_auc, per_class_auc, n_valid = compute_macro_auroc(y_true, y_prob)
    brier = compute_brier_score(y_true, y_prob)
    ece = compute_ece(y_true, y_prob, n_bins=15)
    per_class_map = {
        str(name): (None if np.isnan(val) else round(float(val), 6))
        for name, val in zip(class_names, per_class_auc)
    }
    return {
        "macro_auroc": float(macro_auc),
        "brier": float(brier),
        "ece_15bin": float(ece),
        "n_classes_total": int(len(class_names)),
        "n_classes_evaluated": int(n_valid),
        "per_class_auroc": per_class_map,
    }
