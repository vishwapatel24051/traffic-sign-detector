"""
Phase 7: Gradio demo.

Inference runs once per uploaded image at a low confidence floor (0.05);
the confidence slider only re-filters and redraws the already-computed
detections, so dragging it is instant and doesn't re-run the model.

Correct/wrong coloring: only possible for images we have ground truth for,
i.e. the bundled demo_examples (copied from the labeled val split). A
genuinely user-uploaded photo has no ground truth to compare against, so it
always falls back to plain single-color boxes -- there's no way to know
"correct" without labels, regardless of how confident the model looks.
"""
import hashlib
from pathlib import Path

import gradio as gr
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs" / "improved_yolov8n_1280" / "weights" / "best.pt"
DATA_YAML = ROOT / "data" / "yolo" / "data.yaml"
LABELS_VAL_DIR = ROOT / "data" / "yolo" / "labels" / "val"
EXAMPLES_DIR = ROOT / "demo_examples"
IMGSZ = 1280
MIN_CONF = 0.05  # inference floor -- slider filters from here upward, never below
GT_MATCH_IOU = 0.5

BOX_COLOR = (27, 175, 122)     # aqua -- default, no ground truth available
GOOD_COLOR = (12, 145, 12)     # green -- matched a ground-truth box (correct)
WRONG_COLOR = (208, 59, 59)    # red -- unmatched prediction (wrong / extra)
MISSED_COLOR = (200, 145, 10)  # amber -- ground-truth box with no matching prediction

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
except OSError:
    FONT = ImageFont.load_default()

NAMES = yaml.safe_load(DATA_YAML.read_text())["names"]
MODEL = YOLO(str(WEIGHTS))


def _image_hash(image: Image.Image) -> str:
    return hashlib.md5(image.convert("RGB").tobytes()).hexdigest()


def _load_gt_boxes(stem: str, w: int, h: int):
    label_path = LABELS_VAL_DIR / f"{stem}.txt"
    if not label_path.exists():
        return None
    boxes = []
    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue
        c, x, y, bw, bh = line.split()
        c = int(c)
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        boxes.append((c, (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return boxes


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    a_area, b_area = (ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)
    return inter / (a_area + b_area - inter + 1e-9)


# hash -> ground-truth boxes, built once at startup from the bundled examples
EXAMPLE_GT = {}
for _p in EXAMPLES_DIR.glob("*.jpg") if EXAMPLES_DIR.exists() else []:
    _im = Image.open(_p)
    _gt = _load_gt_boxes(_p.stem, *_im.size)
    if _gt is not None:
        EXAMPLE_GT[_image_hash(_im)] = _gt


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


def render(image: Image.Image, detections: list, threshold: float, gt: list = None):
    """
    gt=None (real upload, no ground truth): all shown boxes drawn in the
    single default color -- there's no way to know which are correct.

    gt=[...] (a bundled example we have labels for): each shown box is
    matched against ground truth by class + IoU and colored green (correct)
    or red (wrong/extra); unmatched ground-truth boxes are drawn in amber
    so misses are visible too, not just false positives.
    """
    if image is None:
        return None
    im = image.convert("RGB").copy()
    draw = ImageDraw.Draw(im)
    shown = sorted((d for d in detections if d["conf"] >= threshold), key=lambda d: -d["conf"])

    if gt is not None:
        matched_gt = set()
        colored = []
        for d in shown:
            best_iou, best_j = 0.0, -1
            for j, (gc, gbox) in enumerate(gt):
                if j in matched_gt or gc != d["class_id"]:
                    continue
                v = _iou(d["box"], gbox)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= GT_MATCH_IOU:
                matched_gt.add(best_j)
                colored.append((d, GOOD_COLOR, f"{NAMES[d['class_id']]} {d['conf']:.2f}"))
            else:
                colored.append((d, WRONG_COLOR, f"{NAMES[d['class_id']]} {d['conf']:.2f}"))
        missed = [(gc, gbox) for j, (gc, gbox) in enumerate(gt) if j not in matched_gt]
        n_correct = len(matched_gt)
        n_wrong = len(shown) - n_correct
        n_missed = len(missed)
    else:
        colored = [(d, BOX_COLOR, f"{NAMES[d['class_id']]} {d['conf']:.2f}") for d in shown]
        missed = []
        n_correct = n_wrong = n_missed = None

    # draw all box outlines first, so label banners always sit on top of them
    for d, color, _ in colored:
        draw.rectangle(d["box"], outline=color, width=3)
    for gc, gbox in missed:
        draw.rectangle(gbox, outline=MISSED_COLOR, width=3)

    # place labels with collision avoidance: nearby/overlapping detections (a
    # common occurrence -- multiple classes firing on the same sign location)
    # get their banners stacked upward instead of drawn on top of each other
    placed_rects = []

    def place_and_draw(box, color, label):
        left, top, *_ = box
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
        draw.rectangle(rect, fill=color)
        draw.text((rect[0] + 3, rect[1] + 2), label, fill="white", font=FONT)

    for d, color, label in colored:
        place_and_draw(d["box"], color, label)
    for gc, gbox in missed:
        place_and_draw(gbox, MISSED_COLOR, f"missed: {NAMES[gc]}")

    return im, status_html(len(shown), len(detections), n_correct, n_wrong, n_missed)


def status_html(shown: int, total: int, n_correct=None, n_wrong=None, n_missed=None) -> str:
    if total == 0 and n_correct is None:
        bg, fg, text = "var(--background-fill-secondary)", "var(--body-text-color-subdued)", "No image yet"
    elif n_correct is not None:
        # ground-truth mode: report actual correctness, not just a raw count
        bg, fg = ("#e7f7f0", "#0e7a52") if (n_wrong == 0 and n_missed == 0) else ("#fdf0e6", "#a15c1e")
        text = (f"✓ {n_correct} correct &nbsp;·&nbsp; ✗ {n_wrong} wrong/extra &nbsp;·&nbsp; "
                f"missed {n_missed} &nbsp;<span style='opacity:0.7'>(known example — verified against ground truth)</span>")
    elif shown == 0:
        bg, fg, text = "#fdf0e6", "#a15c1e", f"0 shown (of {total} candidate(s) below the current threshold)"
    else:
        bg, fg, text = "#e7f7f0", "#0e7a52", f"{shown} detection(s) shown (of {total} found above {MIN_CONF:.2f} confidence)"
    return (
        f'<div style="background:{bg};color:{fg};font-weight:600;'
        f'padding:0.6rem 1rem;border-radius:0.6rem;text-align:center;">{text}</div>'
    )


def on_image_change(image):
    if image is None:
        return [], None, status_html(0, 0)
    dets = run_inference(image)
    gt = EXAMPLE_GT.get(_image_hash(image))
    annotated, status = render(image, dets, DEFAULT_THRESHOLD, gt)
    return dets, annotated, status


def on_slider_change(image, detections, threshold):
    if image is None:
        return None, status_html(0, 0)
    gt = EXAMPLE_GT.get(_image_hash(image))
    annotated, status = render(image, detections or [], threshold, gt)
    return annotated, status


example_paths = sorted(str(p) for p in EXAMPLES_DIR.glob("*.jpg")) if EXAMPLES_DIR.exists() else []

DEFAULT_THRESHOLD = 0.25

THEME = gr.themes.Soft(
    primary_hue="emerald",
    secondary_hue="emerald",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
)

CUSTOM_CSS = """
.gradio-container { max-width: 1180px !important; margin: 0 auto !important; }
#header { text-align: center; margin-bottom: 0.25rem; }
#header h1 { margin-bottom: 0.25rem; }
#subtitle { text-align: center; color: var(--body-text-color-subdued); margin-bottom: 1.25rem; font-size: 0.95rem; }
#panel { border-radius: 1rem; }
#footer { text-align: center; color: var(--body-text-color-subdued); font-size: 0.8rem; margin-top: 1rem; }
"""

with gr.Blocks(title="Traffic Sign Detector") as demo:
    gr.Markdown("# 🚦 Traffic Sign Detector", elem_id="header")
    gr.Markdown(
        "YOLOv8n trained on **GTSDB** (German Traffic Sign Detection Benchmark) · 43 German sign classes  \n"
        "Upload a street-scene photo or pick an example below — the confidence slider re-filters "
        "instantly and never re-runs the model.",
        elem_id="subtitle",
    )
    detections_state = gr.State([])

    with gr.Row(equal_height=True):
        with gr.Column():
            with gr.Group(elem_id="panel"):
                input_image = gr.Image(type="pil", label="Input image", height=420)
                threshold_slider = gr.Slider(minimum=MIN_CONF, maximum=1.0, value=DEFAULT_THRESHOLD, step=0.01,
                                              label="Confidence threshold")
            if example_paths:
                gr.Examples(examples=example_paths, inputs=input_image, label="Try an example")
        with gr.Column():
            with gr.Group(elem_id="panel"):
                output_image = gr.Image(type="pil", label="Detections", height=420)
                status_text = gr.HTML(status_html(0, 0))

    gr.Markdown(
        "Trained on 900 real GTSDB street scenes · out-of-distribution signage (non-German, e.g. UK/US) "
        "will not be recognized correctly.  \n"
        "On the bundled examples (labeled, so correctness is verifiable): "
        "🟢 correct &nbsp; 🔴 wrong/extra &nbsp; 🟠 missed sign. "
        "Your own uploads always show plain teal boxes — there's no ground truth to check them against.",
        elem_id="footer",
    )

    input_image.change(on_image_change, inputs=input_image, outputs=[detections_state, output_image, status_text])
    threshold_slider.change(on_slider_change, inputs=[input_image, detections_state, threshold_slider],
                             outputs=[output_image, status_text])

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CUSTOM_CSS)
