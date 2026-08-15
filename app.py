"""
Phase 7: Gradio demo.

Inference runs once per uploaded image at a low confidence floor (0.05);
the confidence slider only re-filters and redraws the already-computed
detections, so dragging it is instant and doesn't re-run the model.
"""
from pathlib import Path

import gradio as gr
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "improved_yolov8n_1280" / "weights" / "best.pt"
DATA_YAML = ROOT / "data" / "yolo" / "data.yaml"
IMGSZ = 1280
MIN_CONF = 0.05  # inference floor -- slider filters from here upward, never below

BOX_COLOR = (27, 175, 122)  # aqua, matches the GT/prediction color used throughout this project

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
except OSError:
    FONT = ImageFont.load_default()

NAMES = yaml.safe_load(DATA_YAML.read_text())["names"]
MODEL = YOLO(str(WEIGHTS))


def run_inference(image: Image.Image):
    """Run the model once; return raw detections as plain dicts (JSON-safe for gr.State)."""
    if image is None:
        return []
    result = MODEL.predict(image, imgsz=IMGSZ, conf=MIN_CONF, device=DEVICE, verbose=False)[0]
    dets = []
    for box, cls, conf in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist()):
        dets.append({"box": box, "class_id": int(cls), "conf": float(conf)})
    return dets


def _rects_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return ax1 < bx2 and bx1 < ax2 and ay1 < by2 and by1 < ay2


def render(image: Image.Image, detections: list, threshold: float):
    if image is None:
        return None
    im = image.convert("RGB").copy()
    draw = ImageDraw.Draw(im)
    shown = [d for d in detections if d["conf"] >= threshold]

    # draw all box outlines first, so label banners always sit on top of them
    for d in shown:
        draw.rectangle(d["box"], outline=BOX_COLOR, width=3)

    # place labels with collision avoidance: nearby/overlapping detections (a
    # common occurrence -- multiple classes firing on the same sign location)
    # get their banners stacked upward instead of drawn on top of each other
    placed_rects = []
    for d in sorted(shown, key=lambda d: -d["conf"]):
        left, top, right, bottom = d["box"]
        label = f"{NAMES[d['class_id']]} {d['conf']:.2f}"
        tbox = draw.textbbox((0, 0), label, font=FONT)
        tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
        label_left = max(0, min(left, im.width - tw - 6))

        candidate_top = top - th - 6
        for _ in range(50):
            top_bg = max(0, candidate_top)
            rect = (label_left, top_bg, label_left + tw + 6, top_bg + th + 6)
            if not any(_rects_overlap(rect, p) for p in placed_rects):
                break
            candidate_top -= (th + 6)
            if candidate_top < -1000:
                break
        placed_rects.append(rect)

        draw.rectangle(rect, fill=BOX_COLOR)
        draw.text((rect[0] + 3, rect[1] + 2), label, fill="white", font=FONT)

    return im, f"{len(shown)} detection(s) shown (of {len(detections)} found above {MIN_CONF:.2f} confidence)"


def on_image_change(image):
    dets = run_inference(image)
    annotated, status = render(image, dets, 0.25)
    return dets, annotated, status


def on_slider_change(image, detections, threshold):
    annotated, status = render(image, detections or [], threshold)
    return annotated, status


EXAMPLES_DIR = ROOT / "demo_examples"
example_paths = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg")) if EXAMPLES_DIR.exists() else []

with gr.Blocks(title="Traffic Sign Detector") as demo:
    gr.Markdown(
        "# Traffic Sign Detector\n"
        "YOLOv8n trained on GTSDB (German Traffic Sign Detection Benchmark), 43 sign classes. "
        "Upload a street-scene image, or pick an example below. "
        "The confidence slider re-filters instantly — it does not re-run the model."
    )
    detections_state = gr.State([])

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Input image")
            threshold_slider = gr.Slider(minimum=MIN_CONF, maximum=1.0, value=0.25, step=0.01,
                                          label="Confidence threshold")
            if example_paths:
                gr.Examples(examples=example_paths, inputs=input_image)
        with gr.Column():
            output_image = gr.Image(type="pil", label="Detections")
            status_text = gr.Markdown()

    input_image.change(on_image_change, inputs=input_image, outputs=[detections_state, output_image, status_text])
    threshold_slider.change(on_slider_change, inputs=[input_image, detections_state, threshold_slider],
                             outputs=[output_image, status_text])

if __name__ == "__main__":
    demo.launch()
