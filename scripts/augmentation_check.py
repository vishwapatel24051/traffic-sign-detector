"""
Visualize augmentation on real training data using the ACTUAL ultralytics
dataset/transform pipeline (not a reimplementation), so what we see here is
exactly what the trainer will apply in Phase 4.

Produces:
  outputs/augmentation_check/single_image_augmentations.png
      1 original + 5 augmented versions of one training image, boxes
      overlaid, mosaic disabled so box-transform correctness is isolated
      and easy to eyeball.
  outputs/augmentation_check/mosaic_example.png
      One real mosaic sample (4 images combined) from the pipeline with
      mosaic enabled, confirming mosaic is actually wired up for training.

Both use aug_hyp.AUG_HYP (fliplr=0.0 pinned — no horizontal flip is ever
produced, confirming the direction-specific-sign requirement is respected).
"""
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from ultralytics.cfg import get_cfg
from ultralytics.data.build import build_yolo_dataset

from aug_hyp import AUG_HYP

ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = ROOT / "data" / "yolo"
OUT_DIR = ROOT / "outputs" / "augmentation_check"
OUT_DIR.mkdir(parents=True, exist_ok=True)

IMGSZ = 960

try:
    FONT = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
except OSError:
    FONT = ImageFont.load_default()


def load_names():
    return yaml.safe_load((YOLO_DIR / "data.yaml").read_text())["names"]


def make_dataset(overrides):
    data = yaml.safe_load((YOLO_DIR / "data.yaml").read_text())
    cfg = get_cfg(overrides={
        "task": "detect", "mode": "train", "imgsz": IMGSZ,
        "fraction": 1.0, "classes": None, "rect": False, "cache": None,
        "single_cls": False, **overrides,
    })
    return build_yolo_dataset(cfg, str(YOLO_DIR / "images" / "train"), batch=1, data=data, mode="train")


def draw_sample(sample, names, title):
    img = sample["img"].permute(1, 2, 0).numpy().astype(np.uint8)
    im = Image.fromarray(img).convert("RGB")
    draw = ImageDraw.Draw(im)
    h, w = img.shape[:2]
    boxes = sample["bboxes"].numpy()
    classes = sample["cls"].numpy().reshape(-1).astype(int)
    for (cx, cy, bw, bh), cls_id in zip(boxes, classes):
        left, top = (cx - bw / 2) * w, (cy - bh / 2) * h
        right, bottom = (cx + bw / 2) * w, (cy + bh / 2) * h
        draw.rectangle([left, top, right, bottom], outline=(27, 175, 122), width=2)
        label = names[cls_id]
        tbox = draw.textbbox((left, top), label, font=FONT)
        th = tbox[3] - tbox[1]
        draw.rectangle([left, max(0, top - th - 4), tbox[2] + 4, top], fill=(27, 175, 122))
        draw.text((left + 2, max(0, top - th - 3)), label, fill="white", font=FONT)
    draw.text((6, 6), title, fill="white", font=FONT, stroke_width=3, stroke_fill=(0, 0, 0))
    return im


def find_anchor_index(ds, min_boxes=3):
    """Index of a training image with several boxes, for a clear before/after check."""
    best_idx, best_count = 0, -1
    for i, label in enumerate(ds.labels):
        n = len(label["cls"])
        if n > best_count:
            best_idx, best_count = i, n
        if n >= min_boxes:
            return i
    return best_idx


def single_image_check(names):
    no_mosaic_hyp = {**AUG_HYP, "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0}
    ds_aug = make_dataset(no_mosaic_hyp)
    ds_plain = make_dataset({**no_mosaic_hyp, "hsv_h": 0, "hsv_s": 0, "hsv_v": 0, "degrees": 0, "translate": 0, "scale": 0})
    # ds_plain still runs augment=True (mode="train") but with all jitter zeroed -> effectively the resized original

    idx = find_anchor_index(ds_aug, min_boxes=3)
    im_file = ds_aug.labels[idx]["im_file"]
    print(f"Anchor image: {im_file} ({len(ds_aug.labels[idx]['cls'])} ground-truth boxes)")

    panels = [draw_sample(ds_plain[idx], names, "original (resized, no jitter)")]
    for k in range(5):
        panels.append(draw_sample(ds_aug[idx], names, f"augmented #{k+1}"))

    thumb = 380
    cols, rows = 3, 2
    grid = Image.new("RGB", (thumb * cols, thumb * rows), "#fcfcfb")
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        grid.paste(panel.resize((thumb, thumb)), (c * thumb, r * thumb))

    out_path = OUT_DIR / "single_image_augmentations.png"
    grid.save(out_path)
    print(f"Saved {out_path}")


def mosaic_check(names):
    ds = make_dataset(AUG_HYP)  # mosaic=1.0 as in real training
    idx = find_anchor_index(ds, min_boxes=1)
    sample = ds[idx]
    im = draw_sample(sample, names, "mosaic (real training config, mosaic=1.0)")
    out_path = OUT_DIR / "mosaic_example.png"
    im.save(out_path)
    print(f"Saved {out_path}")


def main():
    names = load_names()
    single_image_check(names)
    mosaic_check(names)


if __name__ == "__main__":
    main()
