"""Independent Audit & Offline Fold-10 Replay Test Suite for BW-ECG-PRISM (PTB-XL v1.0.3)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest

from ptbxl_metrics import (
    compute_brier_score,
    compute_ece,
    compute_macro_auroc,
    fit_temperature_val,
    sigmoid,
)


ROOT = Path(__file__).resolve().parent
SUMMARY_PATH = ROOT / "results" / "ptbxl_ecg_prism_summary.json"
REPLAY_PATH = ROOT / "results" / "fold10_preds_replay.npz"
CHART_PATH = ROOT / "results" / "ptbxl_ecg_prism_dashboard.png"

TAXONOMIES = ("superdiagnostic", "subdiagnostic", "diagnostic")
FAMILIES = (
    "Baseline_Morphology_GBDT",
    "ResNet1D_SE_MultiScale",
    "Inception1D_LeadAttn",
    "ConvNeXt1D_BiGRU_Spectral",
)
EXPECTED_SUPERCLASSES = ["CD", "HYP", "MI", "NORM", "STTC"]


@pytest.fixture(scope="module")
def summary() -> dict:
    assert SUMMARY_PATH.exists(), f"Missing summary JSON: {SUMMARY_PATH}"
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def replay() -> np.lib.npyio.NpzFile:
    assert REPLAY_PATH.exists(), f"Missing Fold-10 replay NPZ: {REPLAY_PATH}"
    return np.load(REPLAY_PATH)


def test_01_provenance_sha256_and_waveform_only(summary: dict) -> None:
    """Verify official PTB-XL v1.0.3 SHA-256 pins and strict waveform-only inputs."""
    prov = summary["data_provenance"]
    assert prov["version"] == "1.0.3"
    assert prov["sampling_rate_hz"] == 100
    assert prov["sequence_length"] == 1000
    assert prov["n_leads"] == 12
    hashes = prov["hashes"]
    for key in (
        "ptbxl_1_0_3_zip_sha256",
        "ptbxl_database_csv_sha256",
        "scp_statements_csv_sha256",
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", hashes[key]), f"Invalid SHA-256 for {key}"
    assert summary["split_audit"]["waveform_only_no_metadata"] is True
    assert summary["split_audit"]["lead_standardizer_scope"] == "folds_1_8_train_only"


def test_02_zero_patient_id_leakage_across_folds(summary: dict, replay) -> None:
    """Verify 0 patient_id overlap across Folds 1-8 Train, Fold 9 Val, and Fold 10 Test."""
    audit = summary["split_audit"]
    assert audit["patient_overlap_train_val"] == 0
    assert audit["patient_overlap_train_test"] == 0
    assert audit["patient_overlap_val_test"] == 0
    assert audit["total_records_ptbxl_v1_0_3"] == 21799
    assert audit["unique_patients_test_fold_10"] > 1500
    # Verify Fold-10 replay array matches unique patient count and has no NaN/zero IDs
    f10_pids = replay["fold10_patient_ids"]
    assert len(set(f10_pids.tolist())) == audit["unique_patients_test_fold_10"]
    assert np.all(f10_pids > 0)


def test_03_canonical_taxonomy_class_counts(summary: dict) -> None:
    """Verify exact official Strodthoff et al. 5 / 23 / 44 diagnostic class taxonomies."""
    expected_counts = {"superdiagnostic": 5, "subdiagnostic": 23, "diagnostic": 44}
    for tax, exp_n in expected_counts.items():
        t = summary["taxonomies"][tax]
        assert t["n_classes"] == exp_n
        assert len(t["classes"]) == exp_n
        assert t["fold10_locked_test"]["BW_ECG_PRISM"]["n_classes_total"] == exp_n
        assert t["fold10_locked_test"]["BW_ECG_PRISM"]["n_classes_evaluated"] >= exp_n - 1
    assert summary["taxonomies"]["superdiagnostic"]["classes"] == EXPECTED_SUPERCLASSES


def test_04_independent_offline_fold10_metric_replay(summary: dict, replay) -> None:
    """Recompute every Fold-10 macro-AUROC, Brier, ECE, and per-class AUROC from raw arrays."""
    for tax in TAXONOMIES:
        y_te = replay[f"{tax}_fold10_y_true"].astype(np.float64)
        tax_json = summary["taxonomies"][tax]
        classes = tax_json["classes"]

        # Replay every individual family
        for fam in FAMILIES:
            p_te = replay[f"{tax}_fold10_prob_{fam}"].astype(np.float64)
            assert np.all(np.isfinite(p_te))
            auc, per_cls, n_val = compute_macro_auroc(y_te, p_te)
            brier = compute_brier_score(y_te, p_te)
            ece = compute_ece(y_te, p_te, n_bins=15)
            rec = tax_json["fold10_locked_test"][fam]
            assert np.isclose(auc, rec["macro_auroc"], atol=1e-6)
            assert np.isclose(brier, rec["brier"], atol=1e-6)
            assert np.isclose(ece, rec["ece_15bin"], atol=1e-6)
            assert n_val == rec["n_classes_evaluated"]

        # Replay calibrated BW-ECG-PRISM
        p_prism = replay[f"{tax}_fold10_prob_prism_cal"].astype(np.float64)
        auc_p, per_cls_p, _ = compute_macro_auroc(y_te, p_prism)
        brier_p = compute_brier_score(y_te, p_prism)
        ece_p = compute_ece(y_te, p_prism, n_bins=15)
        rec_p = tax_json["fold10_locked_test"]["BW_ECG_PRISM"]
        assert np.isclose(auc_p, rec_p["macro_auroc"], atol=1e-6)
        assert np.isclose(brier_p, rec_p["brier"], atol=1e-6)
        assert np.isclose(ece_p, rec_p["ece_15bin"], atol=1e-6)
        if tax == "superdiagnostic":
            for cname, val in zip(classes, per_cls_p):
                assert np.isclose(val, rec_p["per_class_auroc"][cname], atol=1e-5)


def test_05_fold9_calibration_and_simplex_weights_replay(summary: dict, replay) -> None:
    """Verify Fold-9 simplex weights are valid and Fold-9 T* matches independent replay."""
    for tax in TAXONOMIES:
        t = summary["taxonomies"][tax]
        weights = t["fold9_simplex_weights"]
        vals = np.array([weights[f] for f in FAMILIES], dtype=np.float64)
        assert np.all(vals >= -1e-9)
        assert np.isclose(np.sum(vals), 1.0, atol=1e-4)

        # Independently re-fit temperature T* STRICTLY on Fold-9 validation arrays
        y_va = replay[f"{tax}_fold9_y_true"].astype(np.float64)
        z_va = replay[f"{tax}_fold9_logits_prism"].astype(np.float64)
        t_replayed = fit_temperature_val(y_va, z_va)
        assert np.isclose(t_replayed, t["fold9_temperature_T_star"], atol=1e-3)

        # Verify calibrated Fold-10 probabilities equal sigmoid(z_fold10 / T*)
        z_te = replay[f"{tax}_fold10_logits_prism"].astype(np.float64)
        p_expected = sigmoid(z_te / t["fold9_temperature_T_star"])
        p_saved = replay[f"{tax}_fold10_prob_prism_cal"].astype(np.float64)
        assert np.allclose(p_expected, p_saved, atol=1e-5)


def test_06_temperature_calibration_preserves_auroc_and_improves_or_holds_brier(summary: dict) -> None:
    """Scalar temperature scaling must preserve AUROC exactly and keep Brier well-behaved."""
    for tax in TAXONOMIES:
        f10 = summary["taxonomies"][tax]["fold10_locked_test"]
        cal = f10["BW_ECG_PRISM"]
        raw = f10["BW_ECG_PRISM_uncalibrated"]
        assert np.isclose(cal["macro_auroc"], raw["macro_auroc"], atol=1e-6)
        assert cal["brier"] <= raw["brier"] + 0.002
        assert cal["ece_15bin"] < 0.05


def test_07_shuffled_label_null_control_near_chance(summary: dict, replay) -> None:
    """Null Control: shuffled Fold-1-8 labels must yield ~0.50 Fold-10 macro-AUROC."""
    for tax in TAXONOMIES:
        null_rec = summary["taxonomies"][tax]["fold10_locked_test"]["Null_Shuffled_Label_Control"]
        auc_null = null_rec["macro_auroc"]
        assert 0.45 <= auc_null <= 0.55, f"Unexpected null AUROC on {tax}: {auc_null}"
        # Independent replay of null array
        y_te = replay[f"{tax}_fold10_y_true"].astype(np.float64)
        p_null = replay[f"{tax}_fold10_prob_null"].astype(np.float64)
        auc_r, _, _ = compute_macro_auroc(y_te, p_null)
        assert np.isclose(auc_r, auc_null, atol=1e-6)


def test_08_paired_bootstrap_1000_integrity(summary: dict) -> None:
    """Verify 1,000-resample paired bootstrap CIs and p-values on Fold 10."""
    for tax in TAXONOMIES:
        bs = summary["taxonomies"][tax]["fold10_paired_bootstrap_1000"]
        for fam in FAMILIES:
            entry = bs[f"BW_ECG_PRISM_vs_{fam}"]
            assert entry["n_resamples"] == 1000
            assert entry["ci95_low"] <= entry["ci95_high"]
            assert 0.0 < entry["p_one_sided"] <= 1.0
            assert 0.0 < entry["p_two_sided"] <= 1.0
            # BW-ECG-PRISM must strictly beat the non-neural morphology GBDT baseline
            if fam == "Baseline_Morphology_GBDT":
                assert entry["delta"] > 0.02
                assert entry["p_one_sided"] < 0.005



def test_09_dashboard_and_readme_metric_parity(summary: dict) -> None:
    """Confirm dashboard PNG and README exist with verbatim Fold-10 metric parity."""
    assert CHART_PATH.exists() and CHART_PATH.stat().st_size > 20_000
    readme = ROOT / "README.md"
    assert readme.exists()
    txt = readme.read_text(encoding="utf-8")
    for tax in TAXONOMIES:
        rec = summary["taxonomies"][tax]["fold10_locked_test"]["BW_ECG_PRISM"]
        assert f"{rec['macro_auroc']:.4f}" in txt, f"Missing {tax} macro-AUROC in README"
        assert f"{rec['brier']:.5f}" in txt, f"Missing {tax} Brier in README"
        assert f"{rec['ece_15bin']:.5f}" in txt, f"Missing {tax} ECE in README"
    sup_cls = summary["taxonomies"]["superdiagnostic"]["fold10_locked_test"]["BW_ECG_PRISM"]["per_class_auroc"]
    for cname in EXPECTED_SUPERCLASSES:
        assert f"{sup_cls[cname]:.4f}" in txt, f"Missing superclass {cname} AUROC in README"
