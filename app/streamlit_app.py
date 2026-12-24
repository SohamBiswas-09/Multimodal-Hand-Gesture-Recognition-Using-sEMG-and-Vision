"""Interactive Streamlit Demo for Multimodal Hand Gesture Recognition (sEMG + Vision).

Features:
    - Tab 1: Synchronized Test Trial Explorer (held-out subjects 18-21) with interactive
      visual occlusion simulation, Vision-only vs. sEMG-only vs. Multimodal Fusion
      comparison, live adaptive gate weights, and 8-channel sEMG waveform display.
    - Tab 2: Custom Upload Mode (image and/or sEMG .npy/.csv) with a strict alignment
      guard that refuses to run multimodal fusion on unaligned/independent uploads.
    - Tab 3: Experimental Results & Figures (actual CSV tables and plots from Exp 1-5).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.data.occlusion import apply_visual_occlusion
from src.data.preprocessing import ChannelStandardScaler, SEMGFilterConfig, filter_semg_signal, segment_signal_windows
from src.models.fusion_model import GatedFusionModel, build_fusion_model
from src.models.semg_model import build_semg_model
from src.models.vision_model import build_vision_model
from src.utils.config import load_config, resolve_path
from src.visualization.plots import plot_semg_waveform


st.set_page_config(
    page_title="Multimodal Hand Gesture Recognition (sEMG + Vision)",
    page_icon="🖐️",
    layout="wide",
)


@st.cache_resource
def load_assets() -> Dict[str, Any]:
    cfg = load_config("configs/config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    demo_dir = resolve_path("demo_assets")
    cache_dir = resolve_path(cfg["paths"]["processed_data_dir"]) / "ceolini2020_cache"
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    gestures: List[str] = list(cfg["dataset"]["gestures"])

    models: Dict[str, torch.nn.Module] = {}

    def _try_load(key: str, builder_fn, ckpt_name: str) -> None:
        p = ckpt_dir / ckpt_name
        if not p.exists():
            p = demo_dir / ckpt_name
        if p.exists():
            m = builder_fn().to(device)
            state = torch.load(p, map_location=device, weights_only=True)
            m.load_state_dict(state["model_state_dict"])
            m.eval()
            models[key] = m

    _try_load("semg_only", lambda: build_semg_model("semg_cnn_lstm", 8, 5), "semg_cnn_lstm.pt")
    _try_load("vision_only", lambda: build_vision_model("vision_cnn", 1, 5, pretrained=False), "vision_cnn.pt")
    _try_load(
        "feature_fusion_occ",
        lambda: build_fusion_model("feature_fusion", "semg_cnn_lstm", "vision_cnn", 8, 1, 5),
        "feature_fusion_occ_aug.pt",
    )
    _try_load(
        "gated_fusion_occ",
        lambda: build_fusion_model("gated_fusion", "semg_cnn_lstm", "vision_cnn", 8, 1, 5),
        "gated_fusion_occ_aug.pt",
    )

    scaler: Optional[ChannelStandardScaler] = None
    scaler_path = cache_dir / "semg_scaler.json"
    if not scaler_path.exists():
        scaler_path = demo_dir / "semg_scaler.json"
    if scaler_path.exists():
        with scaler_path.open("r", encoding="utf-8") as f:
            scaler = ChannelStandardScaler.from_dict(json.load(f))

    test_data = None
    test_meta = None
    test_npz_path = cache_dir / "test.npz"
    if not test_npz_path.exists():
        test_npz_path = demo_dir / "test.npz"

    meta_full_path = cache_dir / "metadata.json"
    meta_demo_path = demo_dir / "test_metadata.json"

    if test_npz_path.exists() and (meta_full_path.exists() or meta_demo_path.exists()):
        npz = np.load(test_npz_path)
        test_data = {
            "semg": npz["semg"],
            "images": npz["images"],
            "labels": npz["labels"],
            "subjects": npz["subjects"],
        }
        if meta_full_path.exists():
            with meta_full_path.open("r", encoding="utf-8") as f:
                test_meta = json.load(f)["samples"]["test"]
        else:
            with meta_demo_path.open("r", encoding="utf-8") as f:
                test_meta = json.load(f)

    return {
        "cfg": cfg,
        "device": device,
        "gestures": gestures,
        "models": models,
        "scaler": scaler,
        "test_data": test_data,
        "test_meta": test_meta,
        "metrics_dir": metrics_dir,
        "figures_dir": figures_dir,
    }


@torch.no_grad()
def predict_probs_single(
    model: torch.nn.Module,
    modality: str,
    device: torch.device,
    semg_tensor: Optional[torch.Tensor] = None,
    vision_tensor: Optional[torch.Tensor] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    gates_np = None
    if modality == "semg":
        logits = model(semg_tensor.to(device))
    elif modality == "vision":
        logits = model(vision_tensor.to(device))
    elif isinstance(model, GatedFusionModel):
        logits, gates = model.forward_with_gates(semg_tensor.to(device), vision_tensor.to(device))
        gates_np = gates.squeeze(0).cpu().numpy()
    else:
        logits = model(semg_tensor.to(device), vision_tensor.to(device))
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    return probs, gates_np


def render_confidence_chart(probs: np.ndarray, gestures: List[str], title: str) -> None:
    df = pd.DataFrame({"Gesture": gestures, "Confidence": probs}).set_index("Gesture")
    st.markdown(f"**{title}** — Pred: `{gestures[int(np.argmax(probs))]}` ({float(np.max(probs))*100:.1f}%)")
    st.bar_chart(df, height=180)


def main() -> None:
    assets = load_assets()
    cfg = assets["cfg"]
    device = assets["device"]
    gestures = assets["gestures"]
    models = assets["models"]

    st.title("🖐️ Multimodal Hand Gesture Recognition (sEMG + Vision)")
    st.caption(
        "Research Prototype — Investigating whether Surface Electromyography (sEMG) compensates for "
        "partial or complete visual occlusion on the synchronized Ceolini et al. (2020) dataset."
    )

    with st.sidebar:
        st.header("System Status")
        st.write(f"**Device:** `{device}`")
        st.write(f"**Loaded Models:** `{', '.join(models.keys()) if models else 'None'}`")
        st.divider()
        st.header("Visual Occlusion Controls")
        occ_pct = st.slider("Occlusion Severity (%)", min_value=0, max_value=100, value=60, step=10)
        occ_mode = st.selectbox("Occlusion Pattern", ["random_rect", "partial_hand", "multi_rect", "complete"])
        occ_fill = st.selectbox("Occluder Fill", ["zero", "noise", "mean"])
        occ_seed = st.number_input("Occlusion Seed", min_value=0, max_value=9999, value=42, step=1)

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Synchronized Test Trial Explorer",
            "2. Custom File Upload (Unimodal & Alignment Guard)",
            "3. Experiment Results & Visualizations",
        ]
    )

    # === TAB 1: Synchronized Held-Out Test Trials ===
    with tab1:
        st.subheader("Held-Out Subject-Independent Test Set (Subjects 18–21)")
        test_data = assets["test_data"]
        test_meta = assets["test_meta"]

        if test_data is None or not models:
            st.warning(
                "Processed dataset cache or trained checkpoints not found. "
                "Run `python -m src.training.train` and `python -m src.experiments.modality_comparison` first."
            )
        else:
            n_samples = len(test_data["labels"])
            col_sel1, col_sel2 = st.columns([2, 1])
            with col_sel1:
                sample_idx = st.slider("Select Synchronized Test Sample Index", 0, n_samples - 1, 0)
            with col_sel2:
                meta = test_meta[sample_idx]
                st.info(
                    f"**Trial:** `{meta['trial_key']}`  \n"
                    f"**Subject:** `{meta['subject_id']:02d}` | **True Gesture:** `{meta['gesture']}`"
                )

            clean_img = test_data["images"][sample_idx]  # (48, 48) in [0, 1]
            semg_win = test_data["semg"][sample_idx]  # (200, 8) normalized
            occ_img, mask = apply_visual_occlusion(
                clean_img,
                severity=occ_pct / 100.0,
                mode=occ_mode,
                fill_mode=occ_fill,
                seed=int(occ_seed),
            )

            # Visual side-by-side + sEMG waveform
            vcol1, vcol2, scol = st.columns([1, 1, 2])
            with vcol1:
                st.image(clean_img, caption="Original Clean APS Frame (48×48)", clamp=True, width=220)
            with vcol2:
                actual_pct = float(mask.mean()) * 100.0
                st.image(
                    occ_img,
                    caption=f"Occluded Frame ({occ_mode}, {actual_pct:.1f}% masked)",
                    clamp=True,
                    width=220,
                )
            with scol:
                fig_emg = plot_semg_waveform(
                    semg_win,
                    fs_hz=float(cfg["dataset"]["semg_fs_hz"]),
                    title=f"Synchronized 8-Channel sEMG Window ({meta['trial_key']})",
                )
                st.pyplot(fig_emg)
                plt.close(fig_emg)

            # Run inference across Vision-only, sEMG-only, Feature Fusion, Gated Fusion
            semg_t = torch.from_numpy(semg_win.T[np.newaxis, :, :].astype(np.float32))
            vis_t = torch.from_numpy(((occ_img - 0.5) / 0.5)[np.newaxis, np.newaxis, :, :].astype(np.float32))

            st.divider()
            st.markdown("### Modality & Multimodal Predictions (True Label: `" + meta["gesture"] + "`)")
            pcols = st.columns(4)

            if "vision_only" in models:
                p_vis, _ = predict_probs_single(models["vision_only"], "vision", device, vision_tensor=vis_t)
                with pcols[0]:
                    render_confidence_chart(p_vis, gestures, "Vision-Only (CNN)")

            if "semg_only" in models:
                p_emg, _ = predict_probs_single(models["semg_only"], "semg", device, semg_tensor=semg_t)
                with pcols[1]:
                    render_confidence_chart(p_emg, gestures, "sEMG-Only (CNN-LSTM)")

            if "feature_fusion_occ" in models:
                p_ff, _ = predict_probs_single(
                    models["feature_fusion_occ"], "multimodal", device, semg_tensor=semg_t, vision_tensor=vis_t
                )
                with pcols[2]:
                    render_confidence_chart(p_ff, gestures, "Feature Fusion (Occ-Aug)")

            if "gated_fusion_occ" in models:
                p_gf, gates = predict_probs_single(
                    models["gated_fusion_occ"], "multimodal", device, semg_tensor=semg_t, vision_tensor=vis_t
                )
                with pcols[3]:
                    render_confidence_chart(p_gf, gestures, "Gated Fusion (Occ-Aug)")
                    if gates is not None:
                        st.caption(f"Adaptive Gates → sEMG: **{gates[0]:.2f}** | Vision: **{gates[1]:.2f}**")

    # === TAB 2: Upload Mode with Strict Alignment Guard ===
    with tab2:
        st.subheader("Upload Custom Vision Image and/or sEMG Recording")
        st.info(
            "**Scientific Alignment Guard:** Independently uploaded images and sEMG files cannot be assumed "
            "to be temporally synchronized. When both are uploaded separately, this interface evaluates each "
            "modality independently and refuses to generate a multimodal prediction unless you explicitly "
            "verify that both files originate from the exact same synchronized gesture trial."
        )

        ucol1, ucol2 = st.columns(2)
        uploaded_img = ucol1.file_uploader("Upload Hand Gesture Image (.png, .jpg, .tiff)", type=["png", "jpg", "jpeg", "tiff", "tif"])
        uploaded_emg = ucol2.file_uploader("Upload 8-Channel sEMG Window (.npy or .csv, shape T×8)", type=["npy", "csv"])

        vis_tensor_up: Optional[torch.Tensor] = None
        semg_tensor_up: Optional[torch.Tensor] = None

        if uploaded_img is not None:
            file_bytes = np.frombuffer(uploaded_img.read(), np.uint8)
            raw_im = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            if raw_im is None:
                st.error("Could not decode uploaded image.")
            else:
                img_size = int(cfg["vision_preprocessing"]["image_size"])
                im_resized = cv2.resize(raw_im, (img_size, img_size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                im_occ, _ = apply_visual_occlusion(im_resized, severity=occ_pct / 100.0, mode=occ_mode, fill_mode=occ_fill, seed=int(occ_seed))
                ucol1.image([im_resized, im_occ], caption=["Uploaded (Resized)", f"Occluded ({occ_pct}%)"], clamp=True, width=180)
                vis_tensor_up = torch.from_numpy(((im_occ - 0.5) / 0.5)[np.newaxis, np.newaxis, :, :].astype(np.float32))
                if "vision_only" in models:
                    p_vis, _ = predict_probs_single(models["vision_only"], "vision", device, vision_tensor=vis_tensor_up)
                    with ucol1:
                        render_confidence_chart(p_vis, gestures, "Vision-Only Prediction")

        if uploaded_emg is not None:
            try:
                if uploaded_emg.name.lower().endswith(".npy"):
                    arr = np.load(uploaded_emg, allow_pickle=False)
                else:
                    arr = np.loadtxt(uploaded_emg, delimiter=",", dtype=np.float32)
                if arr.ndim != 2 or arr.shape[1] != 8:
                    ucol2.error(f"Expected 2D sEMG array of shape (T, 8), got {arr.shape}.")
                else:
                    prep_cfg = cfg["semg_preprocessing"]
                    fcfg = SEMGFilterConfig(
                        fs_hz=float(cfg["dataset"]["semg_fs_hz"]),
                        bandpass_low_hz=float(prep_cfg["bandpass_low_hz"]),
                        bandpass_high_hz=float(prep_cfg["bandpass_high_hz"]),
                        bandpass_order=int(prep_cfg["bandpass_order"]),
                        notch_freq_hz=float(prep_cfg["notch_freq_hz"]),
                        notch_q=float(prep_cfg["notch_q"]),
                    )
                    filt = filter_semg_signal(arr, fcfg)
                    if assets["scaler"] is not None:
                        filt = assets["scaler"].transform(filt)
                    win = segment_signal_windows(filt, window_size=int(prep_cfg["window_size_samples"]), stride=100, pad_if_short=True)[0]
                    fig_up = plot_semg_waveform(win, fs_hz=float(cfg["dataset"]["semg_fs_hz"]), title="Uploaded 8-Ch sEMG (Filtered & Normalized)")
                    ucol2.pyplot(fig_up)
                    plt.close(fig_up)
                    semg_tensor_up = torch.from_numpy(win.T[np.newaxis, :, :].astype(np.float32))
                    if "semg_only" in models:
                        p_emg, _ = predict_probs_single(models["semg_only"], "semg", device, semg_tensor=semg_tensor_up)
                        with ucol2:
                            render_confidence_chart(p_emg, gestures, "sEMG-Only Prediction")
            except Exception as exc:
                ucol2.error(f"Failed to process uploaded sEMG file: {exc}")

        if vis_tensor_up is not None and semg_tensor_up is not None:
            st.divider()
            confirmed_sync = st.checkbox(
                "I confirm these two uploaded files were recorded synchronously from the exact same gesture trial."
            )
            if not confirmed_sync:
                st.warning(
                    "Multimodal fusion is **disabled** because temporal alignment between the uploaded "
                    "image and sEMG recording is unverified. Check the confirmation box above only if "
                    "the files are genuinely paired."
                )
            elif "gated_fusion_occ" in models:
                p_gf, gates = predict_probs_single(
                    models["gated_fusion_occ"], "multimodal", device, semg_tensor=semg_tensor_up, vision_tensor=vis_tensor_up
                )
                render_confidence_chart(p_gf, gestures, "Multimodal Gated Fusion Prediction (Confirmed Paired)")
                if gates is not None:
                    st.caption(f"Adaptive Gates → sEMG: **{gates[0]:.2f}** | Vision: **{gates[1]:.2f}**")

    # === TAB 3: Experimental Results & Plots ===
    with tab3:
        st.subheader("Actual Experimental Results (Experiments 1–5)")
        metrics_dir: Path = assets["metrics_dir"]
        figures_dir: Path = assets["figures_dir"]

        csv_files = [
            ("Experiment 1: Individual Modalities", "exp1_individual_modalities.csv"),
            ("Experiment 2: Vision-Only Occlusion", "exp2_vision_occlusion.csv"),
            ("Experiment 3: Clean Multimodal Fusion", "exp3_multimodal_fusion.csv"),
            ("Experiment 4: Multimodal Under Occlusion", "exp4_multimodal_occlusion.csv"),
            ("Experiment 4: Adaptive Gate Weights", "exp4_gate_weights.csv"),
            ("Experiment 5A: Decision Fusion Alpha Sweep", "exp5_ablation_alpha_sweep.csv"),
            ("Experiment 5B: Encoder Backbone Ablation", "exp5_ablation_encoders.csv"),
            ("Experiment 5C: Missing Modality Stress Test", "exp5_ablation_modality_drop.csv"),
            ("Experiment 6A: Subject-Adaptive sEMG Calibration", "exp6_subject_adaptation_semg.csv"),
            ("Experiment 6B: Subject-Adaptive Multimodal Occlusion", "exp6_subject_adaptation_multimodal.csv"),
        ]

        for heading, fname in csv_files:
            p = metrics_dir / fname
            if p.exists():
                with st.expander(heading, expanded=(fname in ("exp1_individual_modalities.csv", "exp4_multimodal_occlusion.csv", "exp6_subject_adaptation_multimodal.csv"))):
                    st.dataframe(pd.read_csv(p), use_container_width=True)

        st.divider()
        st.subheader("Generated Figures")
        fig_names = [
            "exp1_individual_comparison.png",
            "exp2_vision_occlusion_f1.png",
            "exp3_multimodal_comparison.png",
            "exp4_multimodal_occlusion_f1.png",
            "exp4_adaptive_gate_weights.png",
            "exp5_alpha_sweep.png",
            "exp6_subject_adaptation.png",
        ]
        fcols = st.columns(2)
        shown = 0
        for fn in fig_names:
            fp = figures_dir / fn
            if fp.exists():
                fcols[shown % 2].image(str(fp), caption=fn, use_container_width=True)
                shown += 1


if __name__ == "__main__":
    main()
