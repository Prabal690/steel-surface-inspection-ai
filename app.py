"""Streamlit app: upload -> segment -> class, map, confidence.

    streamlit run app.py

Point 'Checkpoint' (sidebar) at a trained best.pth, e.g.
outputs/exp2_resnet34_unetpp/best.pth. Without a checkpoint the app still
opens and shows the uploaded image with a warning.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
from PIL import Image

from src.constants import CLASS_LABELS
from src.visualize import colorize_mask, draw_detections, overlay_mask

st.set_page_config(page_title="Steel Surface Defect Detection", layout="wide")
st.title("Steel Surface Defect Detection")
st.caption("Pixel-level, multi-class U-Net++ segmentation — defect location + type + confidence")

PROJECT_ROOT = Path(__file__).resolve().parent


@st.cache_resource(show_spinner="Loading model...")
def load_segmenter(checkpoint_path: str, tile_size: int, stride: int):
    from src.inference import SteelSegmenter
    return SteelSegmenter(checkpoint_path=checkpoint_path,
                          tile_size=tile_size, stride=stride)


# ---------------------------------------------------------------- sidebar ---
st.sidebar.header("Model")
default_ckpt = PROJECT_ROOT / "checkpoints" / "best.pth"
exp_ckpt = PROJECT_ROOT / "outputs" / "exp2_resnet34_unetpp" / "best.pth"
checkpoint_path = st.sidebar.text_input(
    "Checkpoint (.pth)", value=str(exp_ckpt if exp_ckpt.exists() else default_ckpt))
tile_size = st.sidebar.selectbox("Tile size", [256, 384, 512], index=0)
stride = st.sidebar.selectbox("Inference stride (overlap)", [192, 128, 256], index=0)
threshold = st.sidebar.slider("Confidence threshold", 0.1, 0.9, 0.5, step=0.05)
thresholds_path = st.sidebar.text_input(
    "Per-class thresholds JSON (optional)", value="",
    help="From calibrate_thresholds.py or conformal_calibrate.py (CRC); overrides the slider.")
min_area = st.sidebar.number_input("Min defect area (px)", min_value=1, value=32, step=1)
use_clahe = st.sidebar.checkbox("CLAHE preprocessing (match checkpoint)", value=True)

uploaded = st.file_uploader("Upload a steel-strip image", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
sample_dir = PROJECT_ROOT / "data" / "raw" / "images"

segmenter, load_error = None, None
if Path(checkpoint_path).exists():
    try:
        segmenter = load_segmenter(checkpoint_path, int(tile_size), int(stride))
    except Exception as exc:  # keep the app alive with a readable message
        load_error = exc
else:
    st.sidebar.warning(f"Checkpoint not found:\n{checkpoint_path}\n\nTrain first: `python train.py`")

# ------------------------------------------------------------------- main ---
image_gray = None
if uploaded is not None:
    pil_image = Image.open(uploaded).convert("L")
    image_gray = np.array(pil_image)
elif sample_dir.exists() and any(sample_dir.glob("*")):
    samples = sorted(p for p in sample_dir.iterdir() if p.is_file())
    chosen = st.selectbox("…or pick an image from data/raw/images", samples) if samples else None
    if chosen is not None:
        image_gray = cv2.imread(str(chosen), cv2.IMREAD_GRAYSCALE)

if image_gray is None:
    st.info("Upload a steel-strip image (or place images in data/raw/images/) to run inspection.")
    st.stop()

if load_error is not None:
    st.error(f"Could not load checkpoint: {load_error}")
    st.image(image_gray, caption="Uploaded image (no model loaded)", use_container_width=True)
    st.stop()
if segmenter is None:
    st.warning("No checkpoint loaded — showing the image only. "
               "Train a model or fix the checkpoint path in the sidebar.")
    st.image(image_gray, caption="Uploaded image", use_container_width=True)
    st.stop()

# The checkbox wins only if the user changed it from the checkpoint default:
# by default inference follows the checkpoint config (freeze + audit).
threshold_arg = float(threshold)
if thresholds_path and Path(thresholds_path).exists():
    from src.utils import load_thresholds_file
    threshold_arg = load_thresholds_file(thresholds_path)
    st.sidebar.success(f"Using per-class thresholds from {thresholds_path}")
result = segmenter.predict_array(image_gray, threshold=threshold_arg,
                                 min_area=int(min_area), use_clahe=bool(use_clahe))
detections, summary = result["detections"], result["summary"]
mask_rgb = colorize_mask(result["mask"])
overlay_rgb = overlay_mask(image_gray, result["mask"])
annotated_rgb = draw_detections(overlay_rgb, detections)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Defects found", summary["total_defects"])
c2.metric("Defect classes", ", ".join(summary["classes_found"]) or "none")
c3.metric("Defect area (px)", f"{summary['total_defect_area_pixels']:,}")
c4.metric("Inference time", f"{result['latency_ms']:.0f} ms")

col_img, col_mask, col_over = st.columns(3)
col_img.image(image_gray, caption="Steel-strip image", use_container_width=True)
col_mask.image(mask_rgb, caption="Pixel-level defect map", use_container_width=True)
col_over.image(annotated_rgb, caption="Overlay + detections", use_container_width=True)

legend = " &nbsp; ".join(
    f'<span style="color:rgb{tuple(int(v) for v in colour)}">■</span> {CLASS_LABELS[cid]}'
    for cid, colour in [(1, (255, 42, 42)), (2, (0, 230, 118)),
                        (3, (0, 145, 234)), (4, (255, 214, 0))])
st.markdown(legend, unsafe_allow_html=True)

st.subheader("Detected defects — WHERE / WHAT / HOW MUCH / HOW CONFIDENT")
if detections:
    rows = [{
        "Defect": CLASS_LABELS[d.class_id],
        "Location (x, y)": f"{d.centroid_x:.0f}, {d.centroid_y:.0f}",
        "BBox (x, y, w, h)": f"{d.bbox_x}, {d.bbox_y}, {d.bbox_width}, {d.bbox_height}",
        "Area (px)": d.area_pixels,
        "Severity": d.severity,
        "Mean confidence": round(d.mean_confidence, 3),
        "Max confidence": round(d.max_confidence, 3),
    } for d in detections]
    st.dataframe(rows, use_container_width=True)
    st.markdown("**Defect descriptions** (structured attributes, SteelDefectX T4-style)")
    for d in detections:
        if d.description:
            st.caption(f"• {d.description}")
else:
    st.success("No defects above the current threshold / min-area settings.")

report = {
    "checkpoint": checkpoint_path, "threshold": threshold_arg,
    "use_clahe": bool(use_clahe), "latency_ms": round(result["latency_ms"], 1),
    "mean_uncertainty": round(result["mean_uncertainty"], 4),
    "summary": summary, "detections": [d.to_dict() for d in detections],
}
dl1, dl2 = st.columns(2)
annotated_png = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
ok, buf = cv2.imencode(".png", annotated_png)
if ok:
    dl1.download_button("Download annotated image", data=buf.tobytes(),
                        file_name="prediction_overlay.png", mime="image/png")
dl2.download_button("Download defect report (JSON)",
                    data=json.dumps(report, indent=2).encode(),
                    file_name="defect_report.json", mime="application/json")
