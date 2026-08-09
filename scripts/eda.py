"""
Exploratory analysis of the YOLO-converted GTSDB dataset, run before any
training: class distribution (flag classes with <50 examples), bounding-box
size distribution (flag if signs are mostly small), and a sample grid of
ground-truth boxes for a manual sanity check.
"""
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = ROOT / "data" / "yolo"
OUT_DIR = ROOT / "outputs" / "eda"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_EXAMPLES_FLAG = 50
SMALL_OBJECT_AREA_FRAC = 0.05

# palette (light mode, from dataviz skill reference palette)
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
BASELINE = "#c3c2b7"
SURFACE = "#fcfcfb"
SERIES_TRAIN = "#2a78d6"   # blue, slot 1
SERIES_VAL = "#eb6834"     # orange, slot 2
STATUS_CRITICAL = "#d03b3b"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_SECONDARY,
    "text.color": INK_PRIMARY,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "grid.color": GRIDLINE,
    "font.size": 9,
})


def load_data_yaml():
    data_yaml = yaml.safe_load((YOLO_DIR / "data.yaml").read_text())
    return data_yaml["names"], data_yaml["nc"]


def load_labels(split: str):
    """Returns list of (image_path, [(class_id, x, y, w, h), ...])."""
    img_dir = YOLO_DIR / "images" / split
    lbl_dir = YOLO_DIR / "labels" / split
    items = []
    for img_path in sorted(img_dir.glob("*.jpg")):
        label_path = lbl_dir / (img_path.stem + ".txt")
        boxes = []
        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split()
            class_id = int(parts[0])
            x, y, w, h = (float(p) for p in parts[1:])
            boxes.append((class_id, x, y, w, h))
        items.append((img_path, boxes))
    return items


def class_distribution(names, train_items, val_items):
    train_counts = defaultdict(int)
    val_counts = defaultdict(int)
    for _, boxes in train_items:
        for class_id, *_ in boxes:
            train_counts[class_id] += 1
    for _, boxes in val_items:
        for class_id, *_ in boxes:
            val_counts[class_id] += 1

    class_ids = sorted(range(len(names)), key=lambda i: train_counts[i] + val_counts[i], reverse=True)
    totals = [train_counts[i] + val_counts[i] for i in class_ids]
    train_vals = [train_counts[i] for i in class_ids]
    val_vals = [val_counts[i] for i in class_ids]
    labels = [names[i] for i in class_ids]

    flagged = [names[i] for i in class_ids if (train_counts[i] + val_counts[i]) < MIN_EXAMPLES_FLAG]

    fig, ax = plt.subplots(figsize=(9, 12))
    y = np.arange(len(class_ids))
    ax.barh(y, train_vals, color=SERIES_TRAIN, height=0.7, label="train", edgecolor=SURFACE, linewidth=1)
    ax.barh(y, val_vals, left=train_vals, color=SERIES_VAL, height=0.7, label="val", edgecolor=SURFACE, linewidth=1)

    ax.axvline(MIN_EXAMPLES_FLAG, color=STATUS_CRITICAL, linewidth=1.2, linestyle="--", zorder=3)
    ax.text(MIN_EXAMPLES_FLAG + 1, len(class_ids) - 0.5, f"{MIN_EXAMPLES_FLAG}-example flag threshold",
            color=STATUS_CRITICAL, fontsize=8, va="top")

    for label in ax.get_yticklabels():
        pass
    ax.set_yticks(y)
    ytick_labels = ax.set_yticklabels(labels, fontsize=7.5)
    for i, (class_id, lbl_obj) in enumerate(zip(class_ids, ytick_labels)):
        if (train_counts[class_id] + val_counts[class_id]) < MIN_EXAMPLES_FLAG:
            lbl_obj.set_color(STATUS_CRITICAL)

    ax.invert_yaxis()
    ax.set_xlabel("bounding boxes")
    ax.set_title("Class distribution (bounding boxes per class, train+val)", loc="left", color=INK_PRIMARY, fontsize=11)
    ax.grid(axis="x", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "class_distribution.png", dpi=150)
    plt.close(fig)

    return flagged, dict(zip([names[i] for i in class_ids], totals))


def bbox_size_distribution(train_items, val_items):
    areas = []
    for _, boxes in train_items + val_items:
        for _, x, y, w, h in boxes:
            areas.append(w * h)
    areas = np.array(areas)
    pct_small = (areas < SMALL_OBJECT_AREA_FRAC).mean() * 100

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, max(areas.max(), SMALL_OBJECT_AREA_FRAC * 2), 40)
    ax.hist(areas, bins=bins, color=SERIES_TRAIN, edgecolor=SURFACE, linewidth=0.5)
    ax.axvline(SMALL_OBJECT_AREA_FRAC, color=STATUS_CRITICAL, linewidth=1.2, linestyle="--")
    ax.text(SMALL_OBJECT_AREA_FRAC * 1.05, ax.get_ylim()[1] * 0.95,
            f"5% image-area threshold\n{pct_small:.0f}% of boxes are smaller than this",
            color=STATUS_CRITICAL, fontsize=8, va="top")

    ax.set_xlabel("bounding box area (fraction of image area)")
    ax.set_ylabel("count")
    ax.set_title("Bounding box size distribution (all boxes, train+val)", loc="left", color=INK_PRIMARY, fontsize=11)
    ax.grid(axis="y", linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)
    ax.spines["left"].set_color(BASELINE)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bbox_size_distribution.png", dpi=150)
    plt.close(fig)

    return pct_small, float(np.median(areas)) * 100


def sample_grid(names, train_items, n=9, seed=0):
    rng = np.random.default_rng(seed)
    with_boxes = [item for item in train_items if item[1]]
    idx = rng.choice(len(with_boxes), size=min(n, len(with_boxes)), replace=False)
    chosen = [with_boxes[i] for i in idx]

    thumb = 320
    cols = 3
    rows = (len(chosen) + cols - 1) // cols
    grid = Image.new("RGB", (thumb * cols, thumb * rows), SURFACE)

    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 13)
    except OSError:
        font = ImageFont.load_default()

    box_color = (26, 175, 122)  # aqua, series slot 3 — high contrast against street scenes

    for i, (img_path, boxes) in enumerate(chosen):
        im = Image.open(img_path).convert("RGB")
        im = im.resize((thumb, thumb))
        draw = ImageDraw.Draw(im)
        for class_id, x, y, w, h in boxes:
            left = (x - w / 2) * thumb
            top = (y - h / 2) * thumb
            right = (x + w / 2) * thumb
            bottom = (y + h / 2) * thumb
            draw.rectangle([left, top, right, bottom], outline=box_color, width=2)
            label = names[class_id]
            tbox = draw.textbbox((left, top), label, font=font)
            th = tbox[3] - tbox[1]
            draw.rectangle([left, max(0, top - th - 4), tbox[2] + 4, top], fill=box_color)
            draw.text((left + 2, max(0, top - th - 3)), label, fill="white", font=font)

        r, c = divmod(i, cols)
        grid.paste(im, (c * thumb, r * thumb))

    grid.save(OUT_DIR / "sample_grid.png")


def main():
    names, nc = load_data_yaml()
    train_items = load_labels("train")
    val_items = load_labels("val")

    flagged, totals = class_distribution(names, train_items, val_items)
    pct_small, median_area_pct = bbox_size_distribution(train_items, val_items)
    sample_grid(names, train_items)

    print(f"Classes: {nc}")
    print(f"Classes flagged (<{MIN_EXAMPLES_FLAG} total examples): {len(flagged)} / {nc}")
    for name in flagged:
        print(f"  - {name}: {totals[name]} examples")
    print(f"\nBounding box size: {pct_small:.1f}% of boxes are smaller than {SMALL_OBJECT_AREA_FRAC*100:.0f}% of image area")
    print(f"Median box area: {median_area_pct:.2f}% of image area")
    if pct_small > 50:
        print("-> Most signs are small relative to the image. Consider higher input resolution for training.")

    print(f"\nSaved: {OUT_DIR / 'class_distribution.png'}")
    print(f"Saved: {OUT_DIR / 'bbox_size_distribution.png'}")
    print(f"Saved: {OUT_DIR / 'sample_grid.png'}")


if __name__ == "__main__":
    main()
