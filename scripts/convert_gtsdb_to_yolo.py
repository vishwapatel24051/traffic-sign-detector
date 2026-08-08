"""
Convert the raw GTSDB (German Traffic Sign Detection Benchmark) archive into
YOLO format.

Source: data/raw/FullIJCNN2013/  (900 PPM images + gt.txt bounding boxes)
Output: data/yolo/{images,labels}/{train,val}/  +  data/yolo/data.yaml

Split: images 00000-00599 -> train (official IJCNN2013 train split, 600 imgs)
       images 00600-00899 -> val   (official IJCNN2013 test split, 300 imgs)

Images with no annotated signs still get an (empty) label file, which is the
correct YOLO convention for background/negative examples.
"""
import csv
from pathlib import Path
from PIL import Image

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "FullIJCNN2013"
OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "yolo"
GT_FILE = RAW_DIR / "gt.txt"

CLASS_NAMES = [
    "speed_limit_20", "speed_limit_30", "speed_limit_50", "speed_limit_60",
    "speed_limit_70", "speed_limit_80", "restriction_ends_80", "speed_limit_100",
    "speed_limit_120", "no_overtaking", "no_overtaking_trucks",
    "priority_at_next_intersection", "priority_road", "give_way", "stop",
    "no_traffic_both_ways", "no_trucks", "no_entry", "danger", "bend_left",
    "bend_right", "bend", "uneven_road", "slippery_road", "road_narrows",
    "construction", "traffic_signal", "pedestrian_crossing", "school_crossing",
    "cycles_crossing", "snow", "animals", "restriction_ends", "go_right",
    "go_left", "go_straight", "go_right_or_straight", "go_left_or_straight",
    "keep_right", "keep_left", "roundabout", "restriction_ends_overtaking",
    "restriction_ends_overtaking_trucks",
]
assert len(CLASS_NAMES) == 43


def load_annotations(gt_file: Path) -> dict[str, list[tuple[int, int, int, int, int]]]:
    if not gt_file.exists():
        raise FileNotFoundError(f"Ground truth file not found: {gt_file}")
    annotations: dict[str, list[tuple[int, int, int, int, int]]] = {}
    with open(gt_file, newline="") as f:
        reader = csv.reader(f, delimiter=";")
        for row_num, row in enumerate(reader, start=1):
            if len(row) != 6:
                raise ValueError(f"{gt_file}:{row_num}: expected 6 fields, got {len(row)}: {row}")
            fname, left, top, right, bottom, class_id = row
            left, top, right, bottom, class_id = int(left), int(top), int(right), int(bottom), int(class_id)
            if not (0 <= class_id < len(CLASS_NAMES)):
                raise ValueError(f"{gt_file}:{row_num}: class_id {class_id} out of range for {fname}")
            if right <= left or bottom <= top:
                raise ValueError(f"{gt_file}:{row_num}: degenerate box for {fname}: {row}")
            annotations.setdefault(fname, []).append((left, top, right, bottom, class_id))
    return annotations


def convert_image(src_ppm: Path, dst_jpg: Path) -> tuple[int, int]:
    if not src_ppm.exists():
        raise FileNotFoundError(f"Missing source image: {src_ppm}")
    with Image.open(src_ppm) as im:
        im = im.convert("RGB")
        dst_jpg.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst_jpg, "JPEG", quality=95)
        return im.size  # (width, height)


def write_label(dst_txt: Path, boxes: list[tuple[int, int, int, int, int]], img_w: int, img_h: int):
    dst_txt.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for left, top, right, bottom, class_id in boxes:
        x_center = (left + right) / 2 / img_w
        y_center = (top + bottom) / 2 / img_h
        w = (right - left) / img_w
        h = (bottom - top) / img_h
        for v, name in [(x_center, "x_center"), (y_center, "y_center"), (w, "w"), (h, "h")]:
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"{dst_txt}: normalized {name}={v} out of [0,1] range")
        lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
    dst_txt.write_text("\n".join(lines) + ("\n" if lines else ""))


def main():
    annotations = load_annotations(GT_FILE)
    print(f"Loaded {sum(len(v) for v in annotations.values())} boxes across {len(annotations)} annotated images")

    n_train = n_val = 0
    n_boxes_train = n_boxes_val = 0
    for idx in range(900):
        fname = f"{idx:05d}.ppm"
        src = RAW_DIR / fname
        split = "train" if idx < 600 else "val"

        img_dst = OUT_DIR / "images" / split / f"{idx:05d}.jpg"
        label_dst = OUT_DIR / "labels" / split / f"{idx:05d}.txt"

        w, h = convert_image(src, img_dst)
        boxes = annotations.get(fname, [])
        write_label(label_dst, boxes, w, h)

        if split == "train":
            n_train += 1
            n_boxes_train += len(boxes)
        else:
            n_val += 1
            n_boxes_val += len(boxes)

    data_yaml = OUT_DIR / "data.yaml"
    yaml_lines = [
        f"path: {OUT_DIR.resolve()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(CLASS_NAMES)]
    data_yaml.write_text("\n".join(yaml_lines) + "\n")

    print(f"train: {n_train} images, {n_boxes_train} boxes")
    print(f"val:   {n_val} images, {n_boxes_val} boxes")
    print(f"Wrote {data_yaml}")


if __name__ == "__main__":
    main()
