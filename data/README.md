# Dataset Documentation & Download Instructions

This repository does **not** commit raw datasets or personal recordings. Follow the instructions below to obtain the datasets locally.

---

## 1. Primary Synchronized Multimodal Dataset: Ceolini et al. (2020)

- **Title:** *EMG and Video Dataset for Sensor Fusion Based Hand Gestures Recognition*
- **Publication:** Ceolini, E., Frenkel, C., Shrestha, S. B., Taverni, G., Khacef, L., Payvand, M., & Donati, E. (2020). *Hand-Gesture Recognition Based on EMG and Event-Based Camera Sensor Fusion: A Benchmark in Neuromorphic Computing*. Frontiers in Neuroscience, 14, 637.
- **DOI / Repository:** [https://doi.org/10.5281/zenodo.3663616](https://doi.org/10.5281/zenodo.3663616)
- **Subjects:** 21 participants (`subject01`–`subject21`), 3 sessions per subject.
- **Gestures (5 classes):** `pinky`, `elle`, `yo`, `index`, `thumb` (plus structured relaxation phases).
- **Modalities (Synchronized):**
  - **sEMG:** 8-channel Thalmic Myo armband @ **200 Hz** (`relax21_raw_emg.zip`).
  - **Vision (APS):** Cropped $40\times40$ grayscale Active Pixel Sensor (APS) frames from a DAVIS camera (`relax21_cropped_aps.zip`), synchronized per subject, session, gesture, and trial.
- **Download Command:**
  ```bash
  python -m src.data.download_ceolini --output-dir data/raw/ceolini2020
  ```
- **Documented Limitations:**
  - Smaller gesture vocabulary (5 classes) compared to unimodal datasets like NinaPro (52) or HaGRID (18).
  - APS visual frames are low-resolution ($40\times40$) grayscale crops rather than Full HD RGB.

---

## 2. Optional Standalone sEMG Benchmark: NinaPro DB5

- **Title:** *NinaPro Database 5 (Double Myo Armband)*
- **DOI / Repository:** [https://doi.org/10.5281/zenodo.1000116](https://doi.org/10.5281/zenodo.1000116)
- **Subjects:** 10 intact subjects (`s1.zip`–`s10.zip`, ~210 MB total).
- **Modalities:** 16-channel sEMG (2× Thalmic Myo @ 200 Hz), IMU, CyberGlove kinematics.
- **Important Synchronization Notice:** NinaPro DB5 does **not** include synchronized RGB video of the participant's hand (video was only used as an instructional prompt on a laptop). Therefore, NinaPro DB5 is supported strictly as a **standalone sEMG-only dataset** via `src/data/ninapro_loader.py` and is **never** paired with external vision datasets such as HaGRID.

---

## 3. Unimodal Vision Reference: HaGRID (Not Used for Paired Fusion)

- **HaGRID** ([github.com/hukenovs/hagrid](https://github.com/hukenovs/hagrid)) contains 553k–1.08M Full HD RGB images (720 GB – 1.5 TB) across 18–33 gesture classes, with **no sEMG recordings**. It is excluded from paired multimodal training to preserve strict scientific validity.
