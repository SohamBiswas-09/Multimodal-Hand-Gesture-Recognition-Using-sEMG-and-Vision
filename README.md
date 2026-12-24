# Multimodal Hand Gesture Recognition Using Surface Electromyography (sEMG) and Vision Under Visual Occlusion

[![CI — Unit Tests & Static Checks](https://github.com/SohamBiswas-09/Multimodal-Hand-Gesture-Recognition-Using-sEMG-and-Vision/actions/workflows/ci.yml/badge.svg)](https://github.com/SohamBiswas-09/Multimodal-Hand-Gesture-Recognition-Using-sEMG-and-Vision/actions/workflows/ci.yml)
[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://multimodal-hand-gesture-recognition-using-semg-and-vision-m3so.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C.svg)](requirements.txt)

A reproducible, research-oriented deep learning framework investigating whether **Surface Electromyography (sEMG)** compensates for degraded or missing visual information during hand gesture recognition under partial and complete visual occlusion.

---

## 1. Project Overview

Vision-based hand gesture recognition achieves near-ceiling accuracy under clean lighting and unobstructed views, yet degrades sharply when hands are partially or completely occluded. Surface Electromyography (sEMG) captures neuromuscular electrical activity directly from the forearm and is completely invariant to visual obstruction, lighting changes, and camera viewpoint.

This repository implements an end-to-end experimental framework—with strict **subject-independent evaluation**, **leak-free training-only normalization**, **genuinely time-synchronized multimodal recordings**, and an **interactive Streamlit demo**—to systematically evaluate unimodal and multimodal models across increasing levels of visual occlusion ($0\% \to 100\%$).

---

## 2. Problem Statement

Given a synchronized pair $(X_{\text{sEMG}}, X_{\text{vision}})$ recorded during a hand gesture $y \in \{1, \dots, K\}$, where $X_{\text{vision}}$ may undergo partial or complete visual occlusion of severity $s \in [0, 1]$ while $X_{\text{sEMG}}$ remains intact:

> **Central Research Question:** Can sEMG information compensate for the loss of visual information and improve hand gesture recognition under partial or complete visual occlusion?

---

## 3. Research Motivation & Research Questions and Contributions

### Research Questions
- **RQ1 (Unimodal Baselines):** How do sEMG-only (feature-based and deep learning) and vision-only models perform under strict subject-independent evaluation?
- **RQ2 (Visual Fragility):** How severely do vision-only CNN backbones degrade as visual occlusion increases from 0% to 100% across different occlusion geometries (`random_rect`, `partial_hand`, `multi_rect`)?
- **RQ3 (Multimodal Fusion & Occlusion Robustness):** Does combining sEMG and vision via Feature-Level, Decision-Level, or Gated/Attention Fusion preserve high clean accuracy while preventing catastrophic collapse under visual occlusion?
- **RQ4 (Modality Dominance & Training Strategy):** Do clean-trained multimodal networks suffer from visual modality dominance under occlusion, and does mixed clean/occluded training unlock adaptive cross-modal fallback?

### Key Empirical Contributions (Verified on Held-Out Subjects 18–21)
1. **Strict Multimodal Synchronization & Leakage Control:** Unlike studies that artificially pair independent datasets, all paired experiments use the genuinely synchronized **Ceolini et al. (2020)** dataset (1,575 aligned trials across 21 subjects, 0 dropped trials) with strict subject-wise splits (Train: S01–14, Val: S15–17, Test: S18–21) and train-only sEMG channel scaling.
2. **Quantified Visual Collapse:** Clean-trained `VisionCNN` drops from **98.79% accuracy (0.9879 Macro-F1)** at 0% occlusion to **25.54% (0.1709 F1)** at 20% random rectangular occlusion and **19.89% (0.0664 F1)** at 100% occlusion.
3. **Diagnosis of Modality Dominance:** Clean-trained multimodal fusion models (`Feature Fusion (Clean)`, `Gated Fusion (Clean)`, fixed `Decision Fusion (α=0.5)`) also collapse under occlusion (0.07–0.31 F1) because the strong visual branch dominates optimization during clean training.
4. **Adaptive Cross-Modal Compensation:** Training multimodal fusion with mixed clean and occluded visual batches resolves modality dominance:
   - `Gated Fusion (1D-CNN + VisionCNN, Occ-Aug)` achieves **0.9852 Macro-F1** on clean images, **0.5510 Macro-F1** at 40% occlusion (+0.4503 over Vision-only), and **0.5296 Macro-F1** at 100% occlusion (+0.4632 over Vision-only).
   - Learned modality gate weights shift autonomously from `w_sEMG = 0.440 / w_Vision = 0.560` (0% occlusion) to `w_sEMG = 0.963 / w_Vision = 0.037` (80% occlusion).

---

## 4. System Architecture

```mermaid
flowchart LR
    subgraph Input["Synchronized Trial Input (Ceolini et al. 2020)"]
        V["DAVIS APS Frame (40×40 → 48×48)\n+ Controlled Occlusion (0%–100%)"]
        E["8-Ch Myo sEMG Window\n(8 × 200 @ 200 Hz)"]
    end

    subgraph Prep["Leak-Free Preprocessing"]
        VP["Resize, [-1,1] Norm,\nOcclusion Simulator"]
        EP["Bandpass 5–95 Hz + 50 Hz Notch,\nTrain-Only Z-Score, TD Features"]
    end

    subgraph Enc["Modality Encoders (128-D Embeddings)"]
        VE["VisionCNN / ResNet18"]
        EE["SEMG1DCNN / SEMGCNNLSTM"]
    end

    subgraph Fusion["Multimodal Fusion Strategies"]
        FF["Feature-Level Fusion\n(Concat + LayerNorm MLP)"]
        DF["Decision-Level Fusion\n(α·P_vis + (1-α)·P_emg)"]
        GF["Gated / Attention Fusion\n(Learned Per-Sample Gates)"]
    end

    V --> VP --> VE
    E --> EP --> EE
    VE --> FF & DF & GF
    EE --> FF & DF & GF
    FF & DF & GF --> OUT["Gesture Class + Confidence\n+ Subject-Independent Metrics"]
```

---

## 5. Dataset Descriptions and Download Instructions

### Primary Synchronized Dataset: Ceolini et al. (2020)
- **Citation:** Ceolini, E., Frenkel, C., Shrestha, S. B., Taverni, G., Khacef, L., Payvand, M., & Donati, E. (2020). *Hand-Gesture Recognition Based on EMG and Event-Based Camera Sensor Fusion: A Benchmark in Neuromorphic Computing*. Frontiers in Neuroscience, 14, 637.
- **Repository:** Zenodo Record `3663616` ([doi:10.5281/zenodo.3663616](https://doi.org/10.5281/zenodo.3663616)).
- **Contents:** 21 subjects × 3 sessions × 25 trials = **1,575 synchronized trials** across 5 gestures (`pinky`, `elle`, `yo`, `index`, `thumb`), with 8-channel Myo sEMG @ 200 Hz (`relax21_raw_emg.zip`, 12.1 MB) and cropped $40\times40$ DAVIS APS frames (`relax21_cropped_aps.zip`, 178.2 MB).
- **Splits (4,070 total paired windows; zero subject or trial overlap):**
  - **Train:** Subjects 01–14 (2,695 windows)
  - **Validation:** Subjects 15–17 (631 windows)
  - **Test:** Subjects 18–21 (744 windows)
- **Download:**
  ```bash
  python -m src.data.download_ceolini --output-dir data/raw/ceolini2020
  ```

### Standalone Unimodal Benchmarks Evaluated
- **NinaPro DB5** ([doi:10.5281/zenodo.1000116](https://doi.org/10.5281/zenodo.1000116)): 10 subjects, 16-channel Myo sEMG @ 200 Hz, 52 gestures + rest. Contains **no synchronized RGB hand video** (only instructional prompt videos). Supported strictly as a standalone sEMG loader (`src/data/ninapro_loader.py`) and never paired with vision datasets.
- **HaGRID**: Unimodal RGB hand gesture image dataset (553k–1.08M images, 720 GB–1.5 TB) with no sEMG; excluded from paired multimodal experiments.

See [data/README.md](data/README.md) for full details.

---

## 6. Data Preprocessing Methodology

### sEMG Pipeline (`src/data/preprocessing.py`, `src/data/semg_loader.py`)
1. **Validation:** Shape `(T, 8)` check and finite-value (`NaN`/`Inf`) rejection.
2. **Filtering:** Zero-phase 4th-order Butterworth bandpass filter (`5.0–95.0 Hz`, Nyquist `100 Hz`) + `50.0 Hz` powerline notch filter (`Q = 30.0`) applied to continuous session recordings before trial slicing.
3. **Train-Only Normalization:** Per-channel z-score `ChannelStandardScaler` fit strictly on training subjects (S01–14) and serialized to `data/processed/ceolini2020_cache/semg_scaler.json`.
4. **Windowing:** Sliding windows of `200 samples` (1.0 s) with `100-sample` stride (0.5 s) performed strictly within individual trials after subject splitting.
5. **Time-Domain Features:** Hudgins TD set per channel — **MAV, RMS, WL, ZC, SSC** (40 features total for 8 channels) for Scikit-Learn RF/SVM baselines.

### Vision Pipeline & Occlusion Simulation (`src/data/vision_loader.py`, `src/data/occlusion.py`)
- Temporal midpoint of each sEMG window maps to the aligned APS frame index within the same `(subject, session, gesture, trial)` recording.
- Resized to `48×48` grayscale and normalized to `[-1, 1]`.
- Reproducible occlusion simulator (`apply_visual_occlusion`) supports `random_rect`, `partial_hand` (`left`/`right`/`top`/`bottom`/`center`), `multi_rect`, and `complete` across `0%–100%` severity with `zero`, `noise`, or `mean` fill while preserving original clean images.

---

## 7. Model Architectures

| Model | Modality | Architecture Summary | Parameters | Mean Latency (GPU) |
| :--- | :--- | :--- | ---: | ---: |
| `semg_td_rf` | sEMG | 300-tree Random Forest on 40 Hudgins TD features | — | 0.13 ms |
| `semg_td_svm` | sEMG | StandardScaler + RBF-SVM ($C=5.0$) on 40 TD features | — | 0.15 ms |
| `semg_1dcnn` | sEMG | 3-block 1D-CNN (32→64→128) + BN + GAP → 128-D emb | 54,213 | 1.01 ms |
| `semg_cnn_lstm` | sEMG | 2-block 1D-CNN + 2-layer BiLSTM (64/dir) → 128-D emb | 195,269 | 1.54–2.06 ms |
| `vision_cnn` | Vision | 4-block 2D-CNN (32→64→128→256) + BN + GAP → 128-D emb | 421,861 | 1.17–2.09 ms |
| `vision_resnet18` | Vision | Adapted 1-ch ResNet-18 (3×3 stride-1 stem) → 128-D emb | 11,233,989 | 3.99 ms |

---

## 8. Fusion Strategies (`src/models/fusion_model.py`)

1. **Feature-Level Fusion (`FeatureFusionModel`):** Concatenates 128-D sEMG and 128-D vision embeddings → `Linear(256, 128) + LayerNorm + ReLU + Dropout + Linear(128, 5)`.
2. **Decision-Level Fusion (`DecisionFusionModel`):** Late probability fusion $P_{\text{fused}} = \alpha P_{\text{vision}} + (1 - \alpha) P_{\text{sEMG}}$ with configurable weight $\alpha \in [0, 1]$.
3. **Gated / Attention Fusion (`GatedFusionModel`):** A learned 2-layer gating network outputs per-sample softmax weights $(w_{\text{sEMG}}, w_{\text{vision}})$ that dynamically modulate $[w_{\text{sEMG}} f_{\text{sEMG}},\, w_{\text{vision}} f_{\text{vision}}]$ before classification.

---

## 9. Experimental Methodology & 10. Evaluation Metrics

All experiments use fixed random seed (`42`), AdamW + CosineAnnealingLR, early stopping on validation Macro-F1, and report **Accuracy, Macro Precision, Macro Recall, Macro-F1, Confusion Matrices, Per-Class/Per-Subject Breakdowns, Parameter Counts, and Inference Latency**.

- **Experiment 1:** Individual modality baselines (6 models).
- **Experiment 2:** Vision-only robustness across occlusion levels (0%–100%) and 3 occlusion patterns.
- **Experiment 3:** Clean multimodal fusion comparison.
- **Experiment 4:** Multimodal vs. unimodal recognition under progressive visual occlusion (0%–100%) + learned gate trajectory.
- **Experiment 5:** Ablation study — (A) Decision weight $\alpha$ sweep, (B) Encoder backbone swaps (`1D-CNN` vs `CNN-LSTM`; `VisionCNN` vs `ResNet18`), (C) Missing/zeroed modality stress tests.

---

## 11. Results and Visualizations (Actual Experimental Runs)

### Experiment 1: Individual Modality Baselines (Subject-Independent Test Set, S18–21)

| Model | Modality | Test Accuracy | Test Macro-F1 | Params |
| :--- | :--- | ---: | ---: | ---: |
| `semg_td_rf` | sEMG | 48.52% | 0.4826 | — |
| `semg_td_svm` | sEMG | 47.04% | 0.4737 | — |
| `semg_1dcnn` | sEMG | 51.88% | 0.5106 | 54,213 |
| `semg_cnn_lstm` | sEMG | **54.84%** | **0.5433** | 195,269 |
| `vision_cnn` | Vision | **98.79%** | **0.9879** | 421,861 |
| `vision_resnet18` | Vision | 97.18% | 0.9717 | 11,233,989 |

### Experiments 3 & 4: Multimodal vs. Unimodal Macro-F1 Under Progressive Visual Occlusion (`random_rect`)

| Model | 0% (Clean) | 20% Occ | 40% Occ | 60% Occ | 80% Occ | 100% Occ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Vision-only (vision_cnn)` | 0.9879 | 0.1709 | 0.1007 | 0.1068 | 0.1279 | 0.0664 |
| `sEMG-only (semg_cnn_lstm)` | 0.5433 | 0.5433 | 0.5433 | 0.5433 | 0.5433 | 0.5433 |
| `Decision Fusion (α=0.5)` | **0.9906** | 0.1869 | 0.1185 | 0.1405 | 0.1511 | 0.1993 |
| `Feature Fusion (Clean)` | 0.9865 | 0.0745 | 0.0685 | 0.0747 | 0.0819 | 0.2470 |
| `Gated Fusion (Clean)` | 0.9879 | 0.1599 | 0.1121 | 0.1626 | 0.1638 | 0.3094 |
| `Feature Fusion (Occ-Aug)` | 0.9664 | **0.5964** | 0.4978 | 0.4898 | 0.4822 | 0.4809 |
| `Gated Fusion (CNN-LSTM + VisCNN, Occ-Aug)` | 0.9031 | 0.5313 | 0.4639 | 0.4586 | 0.4545 | 0.4544 |
| **`Gated Fusion (1D-CNN + VisCNN, Occ-Aug)` (Exp 5B)** | **0.9852** | — | **0.5510** | — | **0.5307** | **0.5296** |

### Adaptive Modality Gating (`Gated Fusion Occ-Aug`, Experiment 4)
| Occlusion Severity | Mean `w_sEMG` | Mean `w_Vision` |
| ---: | ---: | ---: |
| 0% (Clean) | 0.440 | 0.560 |
| 20% | 0.834 | 0.166 |
| 40% | 0.941 | 0.059 |
| 60% | 0.958 | 0.042 |
| 80% | 0.963 | 0.037 |
| 100% | 0.931 | 0.069 |

### Experiment 6: Subject-Adaptive Calibration (Held-Out Sessions 2 & 3 of Unseen Subjects S18–S21)
Calibrating strictly on Session 1 of an unseen test subject and evaluating on held-out Sessions 2 & 3 (508 samples, zero session overlap):

| Model / Protocol | 0% (Clean) | 20% Occ | 40% Occ | 60% Occ | 80% Occ | 100% Occ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sEMG-Only (Zero-Shot)` | 0.5927 | 0.5927 | 0.5927 | 0.5927 | 0.5927 | 0.5927 |
| `sEMG-Only (Unsupervised AdaBN)` | 0.3021 | 0.3021 | 0.3021 | 0.3021 | 0.3021 | 0.3021 |
| `sEMG-Only (Session-1 Calibrated)` | **0.6883** | **0.6883** | **0.6883** | **0.6883** | **0.6883** | **0.6883** |
| `Gated Fusion (Zero-Shot)` | **0.9920** | 0.6546 | 0.5648 | 0.5438 | 0.5478 | 0.5465 |
| **`Gated Fusion (Session-1 Calibrated)`** | 0.9534 | **0.7437** | **0.7294** | **0.7253** | **0.7280** | **0.7276** |

> Even under **100% complete visual occlusion**, Session-1 calibrated Multimodal Gated Fusion achieves **0.7276 Macro-F1** (+0.1811 over Zero-Shot Fusion and +0.6612 over Vision-Only).

### Key Experimental Figures

| Multimodal Occlusion Robustness (Exp 4) | Adaptive Modality Gating (Exp 4) |
| :---: | :---: |
| ![Multimodal Occlusion Macro-F1](results/figures/exp4_multimodal_occlusion_f1.png) | ![Adaptive Gate Weights](results/figures/exp4_adaptive_gate_weights.png) |

| Subject-Adaptive Calibration Under Occlusion (Exp 6) | Individual Modality Comparison (Exp 1) |
| :---: | :---: |
| ![Subject Adaptation](results/figures/exp6_subject_adaptation.png) | ![Individual Comparison](results/figures/exp1_individual_comparison.png) |

All 32 generated figures are stored in `results/figures/`.

### Ready-to-Run Tri-Modal Architecture (sEMG + APS + DVS Event Camera)
`DVSEventCNN`, `TriModalGatedFusion` (3-way learned gating `w_sEMG`, `w_APS`, `w_DVS`), and `events_to_polarity_frame` (`src/data/dvs_loader.py`) are implemented and unit-tested (`tests/test_models.py`). To run full tri-modal training on the 1.52 GB event stream from Zenodo `3663616`, download `relax21_raw_dvs.zip`:
```bash
python -m src.data.download_ceolini --output-dir data/raw/ceolini2020 --files relax21_raw_dvs.zip
```

---

## 12. Installation Instructions

```bash
# 1. Create Python 3.11 virtual environment
uv venv .venv --python 3.11
# Windows PowerShell activation:
.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CUDA 12.4 example; omit --index-url for CPU-only)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3. Install remaining dependencies
uv pip install -r requirements.txt
```

---

## 13. Training Instructions

```bash
# Download synchronized Ceolini et al. (2020) dataset (~190 MB)
python -m src.data.download_ceolini --output-dir data/raw/ceolini2020

# Experiment 1: Train & evaluate all individual sEMG and Vision models
python -m src.training.train --config configs/config.yaml
```

---

## 14. Evaluation Instructions

```bash
# Experiment 2: Vision-only robustness across occlusion levels & patterns
python -m src.experiments.occlusion_experiment --config configs/config.yaml --experiments configs/experiments.yaml

# Experiments 3 & 4: Multimodal fusion (clean & progressive occlusion 0%-100%)
python -m src.experiments.modality_comparison --config configs/config.yaml --experiments configs/experiments.yaml --semg-arch semg_cnn_lstm --vision-arch vision_cnn

# Experiment 5: Ablations (alpha sweep, encoder swaps, missing-modality stress tests)
python -m src.experiments.ablation_study --config configs/config.yaml --experiments configs/experiments.yaml

# Run full unit & integration test suite
python -m pytest tests/ -v
```

---

## 15. Streamlit Execution Instructions

```bash
streamlit run app/streamlit_app.py
```

The app provides:
1. **Synchronized Test Trial Explorer:** Browse held-out test trials (Subjects 18–21), adjust occlusion severity/pattern live, inspect 8-channel sEMG waveforms, and compare Vision-only, sEMG-only, Feature Fusion, and Gated Fusion predictions (plus live gate weights).
2. **Custom File Upload:** Upload an image and/or 8-channel sEMG `.npy`/`.csv` file with a strict **alignment guard** that blocks multimodal fusion unless paired synchronization is verified.
3. **Experiment Results & Visualizations:** Interactive tables and figures from Experiments 1–5.

---

## 16. Limitations and Future Work

- **Cross-Subject sEMG Variance:** Uncalibrated cross-subject 8-channel Myo sEMG accuracy (~55% across 5 classes) is bounded by inter-subject forearm anatomy and electrode shift; subject-adaptive domain adaptation or few-shot calibration is a high-impact next step.
- **Visual Resolution & Vocabulary:** Ceolini et al. (2020) uses $40\times40$ grayscale DAVIS APS crops and 5 gestures. Extending the protocol to higher-resolution RGB + multi-channel sEMG with a larger gesture taxonomy (15–30 classes) would further test real-world generalization.
- **Synthetic vs. Physical Occlusion:** Occlusion is simulated digitally (`random_rect`, `partial_hand`, `multi_rect`); recording physical occlusions (e.g., hand behind objects or low-light scenes) with synchronized hardware is planned future work.
- **Event-Stream Modality (DVS):** Incorporating the third synchronized modality (DVS event streams from Zenodo `3663616`) for tri-modal fusion (APS + DVS + sEMG) is a natural extension.

For a concise academic summary of methodology and findings, see [docs/research_report.md](docs/research_report.md).
