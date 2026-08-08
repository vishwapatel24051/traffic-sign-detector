"""
Verify the YOLO dataset structure before any EDA/training touches it.
Exits non-zero and prints every problem found (missing pairs, malformed
label lines, unreadable images, out-of-range values) rather than skipping
bad entries silently.
"""
import sys
from pathlib import Path
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
YOLO_DIR = ROOT / "data" / "yolo"


def fail(errors: list[str]):
    print(f"FAILED: {len(errors)} problem(s) found:\n")
    for e in errors[:200]:
        print(f"  - {e}")
    if len(errors) > 200:
        print(f"  ... and {len(errors) - 200} more")
    sys.exit(1)


def main():
    errors = []

    data_yaml_path = YOLO_DIR / "data.yaml"
    if not data_yaml_path.exists():
        fail([f"data.yaml not found at {data_yaml_path}"])
    data_yaml = yaml.safe_load(data_yaml_path.read_text())

    for key in ("path", "train", "val", "nc", "names"):
        if key not in data_yaml:
            errors.append(f"data.yaml missing required key: {key}")
    if errors:
        fail(errors)

    nc = data_yaml["nc"]
    names = data_yaml["names"]
    if len(names) != nc:
        errors.append(f"data.yaml: nc={nc} but {len(names)} names given")

    for split in ("train", "val"):
        img_dir = YOLO_DIR / "images" / split
        lbl_dir = YOLO_DIR / "labels" / split

        if not img_dir.exists():
            errors.append(f"missing images dir: {img_dir}")
            continue
        if not lbl_dir.exists():
            errors.append(f"missing labels dir: {lbl_dir}")
            continue

        images = sorted(img_dir.glob("*.jpg"))
        if not images:
            errors.append(f"{img_dir}: no .jpg images found")

        n_boxes = 0
        n_empty = 0
        for img_path in images:
            label_path = lbl_dir / (img_path.stem + ".txt")
            if not label_path.exists():
                errors.append(f"{split}: missing label file for {img_path.name} (expected {label_path})")
                continue

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    w, h = im.size
            except Exception as e:
                errors.append(f"{split}: unreadable image {img_path.name}: {e}")
                continue

            text = label_path.read_text()
            lines = [l for l in text.splitlines() if l.strip()]
            if not lines:
                n_empty += 1
            for line_num, line in enumerate(lines, start=1):
                parts = line.split()
                if len(parts) != 5:
                    errors.append(f"{split}/{label_path.name}:{line_num}: expected 5 fields, got {len(parts)}: '{line}'")
                    continue
                try:
                    class_id = int(parts[0])
                    x, y, bw, bh = (float(p) for p in parts[1:])
                except ValueError:
                    errors.append(f"{split}/{label_path.name}:{line_num}: non-numeric field: '{line}'")
                    continue
                if not (0 <= class_id < nc):
                    errors.append(f"{split}/{label_path.name}:{line_num}: class_id {class_id} out of range [0,{nc})")
                for v, name in [(x, "x"), (y, "y"), (bw, "w"), (bh, "h")]:
                    if not (0.0 <= v <= 1.0):
                        errors.append(f"{split}/{label_path.name}:{line_num}: {name}={v} out of [0,1]")
                if bw <= 0 or bh <= 0:
                    errors.append(f"{split}/{label_path.name}:{line_num}: non-positive box size w={bw} h={bh}")
                n_boxes += 1

        # labels with no matching image (orphans)
        label_files = {p.stem for p in lbl_dir.glob("*.txt")}
        image_stems = {p.stem for p in images}
        orphan_labels = label_files - image_stems
        for stem in sorted(orphan_labels):
            errors.append(f"{split}: label file {stem}.txt has no matching image")

        print(f"{split}: {len(images)} images, {n_boxes} boxes, {n_empty} background (no-box) images")

    if errors:
        fail(errors)

    print("\nPASSED: dataset structure, labels, and images are all valid.")


if __name__ == "__main__":
    main()
