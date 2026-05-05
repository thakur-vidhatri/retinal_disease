"""
Simple Streamlit UI for fundus disease classification.
Loads a trained checkpoint and predicts class for an uploaded image.
"""

import os
import sys
from typing import Dict, Any, List

# Force CPU-only runtime for UI stability in shared/cloud environments.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
import streamlit as st

import config as cfg


# Ensure local model module imports work when running directly from myproject.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VERSION2_DIR = os.path.join(SCRIPT_DIR, "version2")
if VERSION2_DIR not in sys.path:
    sys.path.insert(0, VERSION2_DIR)

from models_flair import create_fundus_student  # noqa: E402


CLASS_NAMES = ["AMD", "CSC", "DR", "ERM", "RVO", "NORMAL", "GCL"]


def get_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((cfg.IMG_SIZE, cfg.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


@st.cache_resource
def load_artifacts(checkpoint_path: str, device_name: str):
    device = torch.device("cpu")

    with open(cfg.CONCEPTS_PATH, "r", encoding="utf-8") as f:
        concepts = [line.strip() for line in f.readlines()][: cfg.NUM_CONCEPTS]

    model = create_fundus_student(concepts, num_classes=cfg.NUM_CLASSES, device="cpu")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    model.eval()

    return model, checkpoint, device


def predict_image(
    model: torch.nn.Module,
    image: Image.Image,
    device: torch.device,
    transform: transforms.Compose,
) -> Dict[str, Any]:
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits, _ = model(x, return_concepts=True)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_conf = float(probs[pred_idx])
    entropy = float(-(probs * np.log(probs + 1e-8)).sum())

    top_idx = probs.argsort()[-3:][::-1]
    top3: List[Dict[str, Any]] = []
    for idx in top_idx:
        class_name = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else f"Class_{idx}"
        top3.append({"class": class_name, "confidence": float(probs[idx])})

    class_name = CLASS_NAMES[pred_idx] if pred_idx < len(CLASS_NAMES) else f"Class_{pred_idx}"
    return {
        "pred_idx": pred_idx,
        "pred_class": class_name,
        "pred_conf": pred_conf,
        "entropy": entropy,
        "top3": top3,
    }


def main():
    st.set_page_config(page_title="Fundus Classifier", layout="wide")
    st.title("Fundus Disease Classifier")
    st.caption("Upload a fundus image and get predicted class with confidence.")

    default_ckpt = os.path.join(cfg.CHECKPOINT_DIR, "fundus_v3_osr.pth")

    with st.sidebar:
        st.header("Settings")
        checkpoint_path = st.text_input("Checkpoint path", value=default_ckpt)
        st.caption("Device: CPU (fixed for stability)")

        use_osr = st.checkbox("Enable OSR rejection", value=True)

        if st.button("Clear model cache"):
            load_artifacts.clear()
            st.success("Model cache cleared.")

    if not os.path.exists(checkpoint_path):
        st.error(f"Checkpoint not found: {checkpoint_path}")
        return

    try:
        model, checkpoint, device = load_artifacts(checkpoint_path, "cpu")
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return

    st.success(f"Model loaded on {device}")

    ckpt_threshold = float(checkpoint.get("osr_threshold", 0.70))
    if use_osr:
        threshold = st.sidebar.slider("OSR threshold", min_value=0.0, max_value=1.0, value=ckpt_threshold, step=0.01)
    else:
        threshold = None

    uploaded = st.file_uploader("Upload fundus image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
    if uploaded is None:
        st.info("Upload an image to run prediction.")
        return

    image = Image.open(uploaded).convert("RGB")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.image(image, caption="Uploaded image", use_container_width=True)

    with col2:
        result = predict_image(model, image, device, get_transform())

        st.subheader("Prediction")
        st.write(f"Confidence: {result['pred_conf']*100:.2f}%")
        st.write(f"Entropy: {result['entropy']:.4f}")

        accepted = True
        if use_osr:
            accepted = result["pred_conf"] >= threshold
            st.write(f"OSR threshold: {threshold:.2f}")
            st.write(f"Accepted: {'Yes' if accepted else 'No'}")

        if accepted:
            st.success(f"Predicted class: {result['pred_class']}")
            top_df = pd.DataFrame(result["top3"])
            top_df["confidence"] = (top_df["confidence"] * 100).map(lambda x: f"{x:.2f}%")
            st.subheader("Top-3 classes")
            st.table(top_df)
        else:
            st.warning("Prediction rejected by OSR. Output: Unknown/OOD")


if __name__ == "__main__":
    main()
