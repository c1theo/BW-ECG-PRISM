# BW-ECG-PRISM: Patient-Disjoint 12-Lead ECG Benchmark & Calibration Verification on Official PhysioNet PTB-XL v1.0.3

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`, `theo@bespokeworks.ai`)  
**License:** MIT (code & verification suite) / CC-BY-4.0 (preprint & summary artifacts)  
**Preprint PDF:** [`P23_BW_ECG_PRISM_PTBXL_v1_0_3_Preprint.pdf`](https://github.com/c1theo/bespokeworks-benchmark-records/releases/download/v2026.12.26-wave1-preprints/P23_BW_ECG_PRISM_PTBXL_v1_0_3_Preprint.pdf)  
**Official Dataset:** PhysioNet PTB-XL v1.0.3 (`DOI: 10.13026/qgmg-0d46`; Wagner et al., *Scientific Data* 2020; canonical patient-disjoint split per Strodthoff et al., *IEEE JBHI* 2021)

> **Research Benchmark Disclosure:** All metrics are retrospective benchmark evaluations on de-identified PhysioNet waveforms. `BW-ECG-PRISM` is not a cleared medical device (`UKCA`/`CE`/`FDA`) and is not intended for unsupervised clinical diagnosis.

---

## Headline Locked Fold-10 Results (100 Hz Waveform-Only, 0 Patient Overlap)

Evaluated strictly on **12-lead 100 Hz ECG waveforms only** (zero demographic, anthropometric, or text metadata) across `21,799` records from `18,869` unique patients (`15,023` Train Folds 1-8 / `1,942` Val Fold 9 / `1,904` Test Fold 10; verified **0 cross-fold `patient_id` overlap**). Simplex weights and scalar temperature `T*` are fit strictly on Fold 9 before blind Fold-10 evaluation.

| Official PTB-XL Taxonomy | Classes (Fold 10) | **BW-ECG-PRISM Macro-AUROC** | Strodthoff et al. (2021) Best Single Model | **BW-ECG-PRISM Brier** | **BW-ECG-PRISM 15-bin ECE** | Fold-9 `T*` | Shuffled-Label Null |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Superdiagnostic** (`CD, HYP, MI, NORM, STTC`) | 5 / 5 | **0.9362** | 0.930 (`resnet1d_wang`) | **0.07634** | **0.00536** (-72.0%) | 1.1671 | 0.5086 |
| **Subdiagnostic** (23 subclasses) | 23 / 23 | **0.9383** | 0.930 (`inception1d`) | **0.02430** | **0.00291** (-59.1%) | 1.1452 | 0.5219 |
| **Diagnostic** (44 statements) | 44 / 44 | **0.9356** | 0.937 (`xresnet1d101`) | 0.01459 | **0.00290** (`0.002905`, -44.8%) | 1.1390 | 0.4760 |
| **3-Taxonomy Mean** | 72 / 72 | **0.9367** | 0.9313 | 0.03841 | **0.00373** | - | 0.5022 |

Per-class Superdiagnostic Fold-10 AUROC: `NORM 0.9544`, `STTC 0.9435`, `MI 0.9400`, `CD 0.9326`, `HYP 0.9103`.

## Four Orthogonal Model Families

1. `Baseline_Morphology_GBDT`: 367 deterministic time-morphology, rFFT spectral, and cross-lead spatial features with 72 LightGBM binary classifiers.
2. `ResNet1D_SE_MultiScale`: Multi-scale stem + 4-stage SE-ResNet1D + ConcatPool (2 seeds, EMA, 5-view TTA).
3. `Inception1D_LeadAttn`: Multi-kernel InceptionTime-1D + 2-layer Cross-Lead Transformer Self-Attention across all 12 anatomical leads (2 seeds, EMA, 5-view TTA).
4. `ConvNeXt1D_BiGRU_Spectral`: Dual-stream `[x, dx/dt]` ConvNeXt-1D + 2-layer BiGRU + explicit rFFT log-magnitude CNN branch (2 seeds, EMA, 5-view TTA).

## Independent Offline Verification (Zero GPU Required)

All 21 Fold-10 model evaluations, Fold-9 simplex weights, Fold-9 temperature scaling `T*`, shuffled-label null controls, and 1,000-resample paired bootstrap tests replay offline to `< 1e-6` drift directly from `results/fold10_preds_replay.npz`:

```bash
pip install numpy scipy scikit-learn pytest
pytest -v test_ptbxl_verification.py
```

## Honest Scientific Disclosures

1. **Diagnostic (44-class) Comparison & Brier Tradeoff:** `BW-ECG-PRISM` (`0.9356`) beats all four individual families (`p_two <= 0.016`) while trailing Strodthoff's `xresnet1d101` (`0.937 +/- 0.008`) by `-0.0014`, and trades `+0.00051` Brier vs. `Inception1D_LeadAttn` (`0.01459` vs. `0.01408`) due to Fold-9 rare-class GBDT weighting (`0.4418`), while achieving the lowest 15-bin ECE (`0.002905`).
2. **Subdiagnostic vs. `Inception1D_LeadAttn` Bootstrap Margin:** Observed delta `+0.001856` (`95% CI [-0.000325, +0.003728]`, `p_one = 0.0520`, `p_two = 0.1039`) marginally straddles zero while reducing ECE by `-58.4%`.
3. **Dataset Version & Scope:** Evaluates official PTB-XL v1.0.3 (`21,799` records, `100 Hz`, waveform-only from scratch) against Strodthoff et al. (2021) PTB-XL v1.0.1 (`21,837` records) single-model baselines; makes no claim of beating external hospital-pretrained foundation models or `500 Hz` inputs.

## Repository Contents

- `ptbxl_metrics.py`: Exact macro-AUROC, multi-label Brier, 15-bin ECE, Fold-9 temperature scaling, and paired bootstrap evaluators.
- `test_ptbxl_verification.py`: 9-check independent offline Fold-10 replay and provenance audit suite (`< 1e-6` drift).
- `results/ptbxl_ecg_prism_summary.json`: Complete Fold-9 & Fold-10 metrics, bootstrap CIs, and PhysioNet SHA-256 provenance pins.
- `results/fold10_preds_replay.npz`: Compact Fold-9 & Fold-10 labels, logits, and predicted probabilities for zero-trust offline replay.
- `results/ptbxl_ecg_prism_dashboard.png`: 300-DPI 4-panel clinical benchmark and calibration dashboard.
- `CITATION.cff`: Machine-readable citation metadata for GitHub "Cite this repository".
