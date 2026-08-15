"""
Phase 8: deployment readiness check.

Loads the exported ONNX model and runs inference using ONLY onnxruntime +
numpy + PIL -- deliberately no `ultralytics`, no `torch` -- to prove the
export is genuinely portable (runs outside the training stack), not just
"works when ultralytics is there to wrap it."

All pre/post-processing (letterbox resize, box decoding, NMS, coordinate
un-letterboxing) is implemented by hand here for the same reason.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
IMGSZ = 1280
CONF_THRESH = 0.25
IOU_THRESH = 0.7
BOX_COLOR = (27, 175, 122)

try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
except OSError:
    FONT = ImageFont.load_default()


def letterbox(im: Image.Image, size: int):
    w, h = im.size
    scale = min(size / w, size / h)
    nw, nh = round(w * scale), round(h * scale)
    resized = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, scale, pad_x, pad_y


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float):
    order = scores.argsort()[::-1]
    keep = []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_thresh]
    return keep


def detect(session, image: Image.Image, names: list):
    canvas, scale, pad_x, pad_y = letterbox(image, IMGSZ)
    x = np.asarray(canvas, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]  # HWC -> NCHW

    input_name = session.get_inputs()[0].name
    raw = session.run(None, {input_name: x})[0][0]  # (47, 33600)
    raw = raw.T  # (33600, 47)

    boxes_cxcywh = raw[:, :4]
    scores_all = raw[:, 4:]
    class_ids = scores_all.argmax(axis=1)
    confs = scores_all.max(axis=1)

    mask = confs >= CONF_THRESH
    boxes_cxcywh, class_ids, confs = boxes_cxcywh[mask], class_ids[mask], confs[mask]
    if len(confs) == 0:
        return []

    cx, cy, w, h = boxes_cxcywh[:, 0], boxes_cxcywh[:, 1], boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

    detections = []
    for cls in np.unique(class_ids):
        cls_mask = class_ids == cls
        keep = nms(boxes_xyxy[cls_mask], confs[cls_mask], IOU_THRESH)
        cls_boxes = boxes_xyxy[cls_mask][keep]
        cls_confs = confs[cls_mask][keep]
        for box, conf in zip(cls_boxes, cls_confs):
            # undo letterbox: subtract padding, divide by scale -> original image coords
            ox1 = (box[0] - pad_x) / scale
            oy1 = (box[1] - pad_y) / scale
            ox2 = (box[2] - pad_x) / scale
            oy2 = (box[3] - pad_y) / scale
            detections.append(dict(class_id=int(cls), name=names[int(cls)], conf=float(conf),
                                    box=(ox1, oy1, ox2, oy2)))
    detections.sort(key=lambda d: -d["conf"])
    return detections


def draw(image: Image.Image, detections: list):
    im = image.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    for det in detections:
        box = det["box"]
        d.rectangle(box, outline=BOX_COLOR, width=3)
        label = f"{det['name']} {det['conf']:.2f}"
        tbox = d.textbbox((0, 0), label, font=FONT)
        tw, th = tbox[2] - tbox[0], tbox[3] - tbox[1]
        left = max(0, min(box[0], im.width - tw - 6))
        top_bg = max(0, box[1] - th - 6)
        d.rectangle([left, top_bg, left + tw + 6, box[1]], fill=BOX_COLOR)
        d.text((left + 3, top_bg + 2), label, fill="white", font=FONT)
    return im


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", default=str(ROOT / "runs" / "improved_yolov8n_1280" / "weights" / "best.onnx"))
    parser.add_argument("--image", default=str(ROOT / "demo_examples" / "00839.jpg"))
    parser.add_argument("--out", default=str(ROOT / "outputs" / "onnx_portability_check.png"))
    args = parser.parse_args()

    assert "ultralytics" not in sys.modules and "torch" not in sys.modules, \
        "this script must run without ultralytics/torch imported, to prove true portability"

    names = yaml.safe_load((ROOT / "data" / "yolo" / "data.yaml").read_text())["names"]

    session = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    image = Image.open(args.image)

    detections = detect(session, image, names)
    print(f"onnxruntime providers in use: {session.get_providers()}")
    print(f"{len(detections)} detections (conf >= {CONF_THRESH}) on {args.image}:")
    for det in detections:
        print(f"  {det['name']:30s} conf={det['conf']:.3f} box={[round(v) for v in det['box']]}")

    annotated = draw(image, detections)
    annotated.save(args.out)
    print(f"Saved annotated image to {args.out}")

    assert len(detections) > 0, "ONNX model produced zero detections -- export or postprocessing is broken"
    print("\nPASSED: ONNX export loads and runs correctly with no ultralytics/torch dependency.")


if __name__ == "__main__":
    main()
