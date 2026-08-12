"""
Phase 5: evaluation.

- Overall mAP@0.5 / mAP@0.5:0.95 (via ultralytics model.val()).
- Per-class precision/recall/mAP -- a single overall number hides which
  classes actually work, so this is reported per class, sorted worst-first,
  with classes that have zero val examples called out separately (they
  can't be scored at all, which is itself a finding).
- Confusion matrix (ultralytics' own, regenerated here against best.pt).
- A grid of the model's worst predictions: false positives, false
  negatives, and the lowest-confidence correct detections, cropped and
  zoomed around the box (GTSDB signs are tiny -- median 0.13% of image
  area per Phase 2 EDA -- so a full-frame view would make failures
  impossible to see) with GT and predicted boxes in different colors.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = ROOT / "data" / "yolo"

IOU_MATCH_THRESH = 0.5
PRED_CONF = 0.1  # low, so FP/FN analysis isn't blind to near-miss detections

GT_COLOR = (27, 175, 122)     # aqua — ground truth
PRED_COLOR = (211, 59, 59)    # red — false positive / prediction
TP_PRED_COLOR = (234, 161, 0)  # yellow — predicted box on a correct (TP) match

try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
except OSError:
    FONT = ImageFont.load_default()


def load_names():
    return yaml.safe_load((YOLO_DIR / "data.yaml").read_text())["names"]


def per_class_report(model, names):
    r = model.val(data=str(YOLO_DIR / "data.yaml"), split="val", imgsz=IMGSZ, plots=True,
                  project=str(OUT_DIR), name="plots", exist_ok=True, verbose=False)

    val_counts = count_val_instances()
    rows = []
    present = set(int(i) for i in r.box.ap_class_index)
    for idx, class_id in enumerate(r.box.ap_class_index):
        class_id = int(class_id)
        rows.append(dict(
            class_id=class_id, name=names[class_id],
            val_instances=val_counts.get(class_id, 0),
            precision=float(r.box.p[idx]), recall=float(r.box.r[idx]),
            mAP50=float(r.box.ap50[idx]), mAP50_95=float(r.box.ap[idx]),
        ))
    for class_id in range(len(names)):
        if class_id not in present:
            rows.append(dict(
                class_id=class_id, name=names[class_id],
                val_instances=val_counts.get(class_id, 0),
                precision=np.nan, recall=np.nan, mAP50=np.nan, mAP50_95=np.nan,
            ))

    df = pd.DataFrame(rows).sort_values("mAP50", ascending=False, na_position="last")
    df.to_csv(OUT_DIR / "per_class_metrics.csv", index=False)

    print(f"\nOverall: mAP50={r.box.map50:.3f}  mAP50-95={r.box.map:.3f}  "
          f"precision={r.box.mp:.3f}  recall={r.box.mr:.3f}")
    n_unscored = df["mAP50"].isna().sum()
    print(f"{n_unscored} / {len(names)} classes have zero val examples and cannot be scored: "
          f"{', '.join(df[df['mAP50'].isna()]['name'])}")
    print(f"\nWorst 10 scoreable classes by mAP50:")
    print(df.dropna(subset=['mAP50']).tail(10)[["name", "val_instances", "precision", "recall", "mAP50"]]
          .to_string(index=False))

    return r, df


def count_val_instances():
    counts = {}
    for label_path in (YOLO_DIR / "labels" / "val").glob("*.txt"):
        for line in label_path.read_text().splitlines():
            if line.strip():
                class_id = int(line.split()[0])
                counts[class_id] = counts.get(class_id, 0) + 1
    return counts


def yolo_to_xyxy(x, y, w, h, img_w, img_h):
    return ((x - w / 2) * img_w, (y - h / 2) * img_h, (x + w / 2) * img_w, (y + h / 2) * img_h)


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    a_area = (ax2 - ax1) * (ay2 - ay1)
    b_area = (bx2 - bx1) * (by2 - by1)
    return inter / (a_area + b_area - inter)


def collect_failure_cases(model, names):
    img_dir = YOLO_DIR / "images" / "val"
    lbl_dir = YOLO_DIR / "labels" / "val"

    false_positives, false_negatives, true_positives = [], [], []

    for img_path in sorted(img_dir.glob("*.jpg")):
        with Image.open(img_path) as im:
            img_w, img_h = im.size

        gts = []
        for line in (lbl_dir / (img_path.stem + ".txt")).read_text().splitlines():
            if not line.strip():
                continue
            class_id, x, y, w, h = line.split()
            gts.append(dict(class_id=int(class_id), box=yolo_to_xyxy(float(x), float(y), float(w), float(h), img_w, img_h), matched=False))

        result = model.predict(str(img_path), imgsz=IMGSZ, conf=PRED_CONF, verbose=False)[0]
        preds = []
        for box, cls, conf in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.cls.cpu().numpy(), result.boxes.conf.cpu().numpy()):
            preds.append(dict(class_id=int(cls), box=tuple(box), conf=float(conf)))
        preds.sort(key=lambda p: -p["conf"])

        for pred in preds:
            candidates = [g for g in gts if not g["matched"] and g["class_id"] == pred["class_id"]]
            best_iou, best_gt = 0.0, None
            for g in candidates:
                v = iou(pred["box"], g["box"])
                if v > best_iou:
                    best_iou, best_gt = v, g
            if best_iou >= IOU_MATCH_THRESH:
                best_gt["matched"] = True
                true_positives.append(dict(img_path=img_path, pred=pred, gt=best_gt, img_size=(img_w, img_h)))
            else:
                false_positives.append(dict(img_path=img_path, pred=pred, img_size=(img_w, img_h)))

        for g in gts:
            if not g["matched"]:
                false_negatives.append(dict(img_path=img_path, gt=g, img_size=(img_w, img_h)))

    false_positives.sort(key=lambda x: -x["pred"]["conf"])       # worst FPs = most confident wrong calls
    true_positives.sort(key=lambda x: x["pred"]["conf"])          # worst TPs = least confident correct calls
    print(f"\nOn val set (conf>={PRED_CONF}): {len(true_positives)} TP, {len(false_positives)} FP, {len(false_negatives)} FN")
    return false_positives, false_negatives, true_positives


def crop_panel(img_path, img_size, gt_box, pred_box, size=320, pad_factor=3.0, min_pad=60):
    img_w, img_h = img_size
    boxes = [b for b in (gt_box, pred_box) if b is not None]
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    bw, bh = x2 - x1, y2 - y1
    pad_x = max(bw * pad_factor, min_pad)
    pad_y = max(bh * pad_factor, min_pad)
    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(img_w, x2 + pad_x)
    cy2 = min(img_h, y2 + pad_y)

    im = Image.open(img_path).convert("RGB").crop((cx1, cy1, cx2, cy2))
    scale = size / max(im.size)
    im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))))
    canvas = Image.new("RGB", (size, size), "#fcfcfb")
    canvas.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
    off_x, off_y = (size - im.width) // 2, (size - im.height) // 2

    def to_canvas(box):
        return (
            (box[0] - cx1) * scale + off_x, (box[1] - cy1) * scale + off_y,
            (box[2] - cx1) * scale + off_x, (box[3] - cy1) * scale + off_y,
        )
    return canvas, to_canvas


def draw_label(draw, box, text, color):
    draw.rectangle(box, outline=color, width=2)
    tbox = draw.textbbox((box[0], box[1]), text, font=FONT)
    th = tbox[3] - tbox[1]
    top = max(0, box[1] - th - 4)
    draw.rectangle([box[0], top, tbox[2] + 4, box[1]], fill=color)
    draw.text((box[0] + 2, top + 1), text, fill="white", font=FONT)


def build_failure_grid(names, false_positives, false_negatives, true_positives, n_per_row=3):
    categories = [
        ("FALSE POSITIVE", false_positives[:n_per_row]),
        ("FALSE NEGATIVE (missed)", false_negatives[:n_per_row]),
        ("LOWEST-CONFIDENCE TP", true_positives[:n_per_row]),
    ]
    size = 320
    grid = Image.new("RGB", (size * n_per_row, size * len(categories)), "#fcfcfb")

    for row, (cat_name, items) in enumerate(categories):
        for col, item in enumerate(items):
            gt_box = item["gt"]["box"] if "gt" in item else None
            pred_box = item["pred"]["box"] if "pred" in item else None
            panel, to_canvas = crop_panel(item["img_path"], item["img_size"], gt_box, pred_box, size=size)
            draw = ImageDraw.Draw(panel)

            if cat_name == "FALSE POSITIVE":
                draw_label(draw, to_canvas(pred_box), f"pred: {names[item['pred']['class_id']]} {item['pred']['conf']:.2f}", PRED_COLOR)
            elif cat_name.startswith("FALSE NEGATIVE"):
                draw_label(draw, to_canvas(gt_box), f"missed GT: {names[item['gt']['class_id']]}", GT_COLOR)
            else:
                draw_label(draw, to_canvas(gt_box), f"GT: {names[item['gt']['class_id']]}", GT_COLOR)
                draw_label(draw, to_canvas(pred_box), f"pred conf {item['pred']['conf']:.2f}", TP_PRED_COLOR)

            draw.rectangle([0, 0, size - 1, 18], fill="#0b0b0b")
            draw.text((4, 2), f"{cat_name} #{col+1}", fill="white", font=FONT)
            grid.paste(panel, (col * size, row * size))

    out_path = OUT_DIR / "worst_predictions.png"
    grid.save(out_path)
    print(f"Saved {out_path}")


def main():
    global WEIGHTS, IMGSZ, OUT_DIR

    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(ROOT / "runs" / "baseline_yolov8n" / "weights" / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--out", default=str(ROOT / "outputs" / "eval"))
    args = parser.parse_args()

    WEIGHTS = Path(args.weights).resolve()
    IMGSZ = args.imgsz
    OUT_DIR = Path(args.out).resolve()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    names = load_names()
    model = YOLO(str(WEIGHTS))

    _, df = per_class_report(model, names)

    fps, fns, tps = collect_failure_cases(model, names)
    build_failure_grid(names, fps, fns, tps)


if __name__ == "__main__":
    main()
