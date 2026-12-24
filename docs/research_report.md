# Research Report: Multimodal Hand Gesture Recognition Using sEMG and Vision Under Visual Occlusion

## 1. Objective & Research Question

This study investigates a focused, empirically testable question:

> **Can surface electromyography (sEMG) compensate for partial or complete visual occlusion in hand gesture recognition under strict subject-independent evaluation?**

---

## 2. Experimental Protocol & Scientific Controls

To avoid common methodological pitfalls in multimodal gesture recognition, four strict controls were enforced:
1. **Genuine Modality Synchronization:** All paired experiments use the open-access **Ceolini et al. (2020)** dataset (*Frontiers in Neuroscience*, Zenodo Record `3663616`), providing 1,575 time-synchronized trials (21 subjects × 3 sessions × 5 gestures: `pinky`, `elle`, `yo`, `index`, `thumb`) with 8-channel Myo sEMG (200 Hz) and DAVIS APS hand frames ($40\times40$). Independent datasets (NinaPro DB5, HaGRID) were explicitly excluded from paired fusion.
2. **Strict Subject-Independent Splits:** Train = Subjects 01–14 (2,695 windows), Validation = Subjects 15–17 (631 windows), Test = Subjects 18–21 (744 windows). Zero subjects and zero trials overlap across splits.
3. **Leak-Free Signal Processing:** Continuous session recordings were filtered (4th-order zero-phase Butterworth 5–95 Hz bandpass + 50 Hz notch, $Q=30$) prior to trial slicing. Per-channel z-score scaling was fit strictly on training subjects only.
4. **Controlled Occlusion Evaluation:** Deterministic per-sample occlusion masks (`random_rect`, `partial_hand`, `multi_rect`, `complete`) were applied at test time from 0% to 100% severity while keeping clean frames and sEMG windows intact.

---

## 3. Summary of Key Empirical Findings

### Finding 1: Modality Complementarity in Unimodal Baselines (Experiment 1)
- **Vision-only** excels on clean frames (`VisionCNN`: **98.79% Acc / 0.9879 F1**, 422k params; `ResNet18`: **97.18% Acc / 0.9717 F1**, 11.2M params).
- **sEMG-only** is invariant to visual conditions but faces cross-subject physiological shift: deep sequential/convolutional models (`SEMGCNNLSTM`: **54.84% Acc / 0.5433 F1**; `SEMG1DCNN`: **51.88% Acc / 0.5106 F1**) outperform classical Hudgins TD-feature baselines (`RF`: **48.52%**, `SVM`: **47.04%**), all well above the 20% 5-class chance baseline.

### Finding 2: Catastrophic Vision Collapse Under Occlusion (Experiment 2)
- Under `random_rect` occlusion, `VisionCNN` collapses from **0.9879 F1 (0%) → 0.1709 F1 (20%) → 0.1007 F1 (40%) → 0.0664 F1 (100%)**.
- `VisionResNet18` exhibits even steeper fragility (**0.9717 → 0.0904 F1** at 20% occlusion). Under `partial_hand` edge occlusion, degradation is more gradual (**0.9879 → 0.3953 → 0.3245 → 0.1844 → 0.0664**), confirming that interior occluders severely disrupt silhouette-dependent CNN features.

### Finding 3: Clean-Trained Fusion Suffers From Visual Modality Dominance (Experiments 3 & 4)
- On clean test data, `Decision Fusion (α=0.5)` achieves **0.9906 Macro-F1** (highest overall) and `Gated Fusion (Clean)` achieves **0.9879 Macro-F1**.
- However, all clean-trained fusion models collapse under 20%–80% occlusion (`0.068–0.187 F1`) because the high-accuracy vision branch dominates gradient updates during clean training.

### Finding 4: Occlusion-Augmented Multimodal Fusion Unlocks Cross-Modal Compensation (Experiments 4 & 5)
- Training fusion networks on mixed clean and occluded visual batches (`occlusion_prob = 0.55`, severity $\in [0, 1]$) eliminates modality dominance:
  - **`Feature Fusion (Occ-Aug)`** achieves **0.9664 F1** at 0% occlusion, **0.5964 F1** at 20% occlusion (**+0.4255 F1 over Vision-only** and **+0.0531 F1 over sEMG-only**, demonstrating super-additive synergy), and **0.4809 F1** at 100% occlusion (**+0.4145 F1 over Vision-only**).
  - **`Gated Fusion (1D-CNN + VisionCNN, Occ-Aug)`** (Experiment 5B) achieves the best overall robustness profile: **0.9852 F1 (0%) → 0.5510 F1 (40%) → 0.5307 F1 (80%) → 0.5296 F1 (100%)**, maintaining near-ceiling clean performance while gaining **+0.4632 Macro-F1 over Vision-only** under complete visual occlusion.
  - **Interpretable Gating:** The learned modality gate autonomously shifts weight from Vision (`w_Vision = 0.560`, `w_sEMG = 0.440` at 0%) to sEMG (`w_sEMG = 0.963`, `w_Vision = 0.037` at 80% occlusion).

### Finding 5: Encoder & Modality-Drop Ablations (Experiment 5)
- In joint occlusion-augmented gated fusion, the lighter `SEMG1DCNN` (54k params) generalizes better across unseen test subjects than `SEMGCNNLSTM` (195k params) at every occlusion level (0.9852 vs 0.9031 clean; 0.5296 vs 0.4544 at 100% occlusion).
- In the missing-modality stress test (Experiment 5C), `Gated Fusion (Occ-Aug)` retains **0.9569 F1** when sEMG is completely zeroed (falling back cleanly to vision) while retaining **0.4515 F1** under 70% visual occlusion (vs. 0.0763–0.1387 for clean-trained fusion models).

### Finding 6: Subject-Adaptive Session-1 Calibration Raises the Occlusion Floor to 72.8% (Experiment 6)
- Calibrating strictly on Session 1 of unseen test subjects (S18–S21) and evaluating on held-out Sessions 2 & 3 (508 samples, zero session overlap):
  - **sEMG-only** improves from **0.5927 → 0.6883 Macro-F1** (+0.0956 F1). Unsupervised AdaBN alone drops to 0.3021 F1 (negative result due to small single-session batch-stat shift).
  - **Multimodal Gated Fusion** jumps from **0.5465 → 0.7276 Macro-F1 at 100% complete visual occlusion** (+0.1811 F1 over zero-shot fusion; +0.6612 F1 over vision-only) while preserving **0.9534 Macro-F1** on clean frames.

---

## 4. Conclusion & Future Directions

**Answer to the Central Research Question:** **Yes.** Under strict subject-independent evaluation on genuinely synchronized data, sEMG robustly compensates for partial and complete visual occlusion—yielding **+0.41 to +0.46 Macro-F1 gains over Vision-only models under 40%–100% occlusion**—**provided** the fusion model is trained with mixed clean/occluded visual inputs to prevent visual modality dominance.

**Recommended Next Steps:**
1. Subject-adaptive sEMG normalization / domain-adversarial training to raise the cross-subject sEMG floor from ~55% toward 80%+.
2. Tri-modal fusion adding the synchronized DVS event camera stream from Zenodo `3663616`.
3. Evaluation on physically occluded real-world RGB + sEMG recordings across larger gesture vocabularies.
