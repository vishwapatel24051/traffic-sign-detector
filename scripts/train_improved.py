"""
Phase 6: targeted improvement.

Phase 5 evaluation showed two candidate problems (severe class imbalance,
and small/illegible signs), but the failure-case grid pointed specifically
at resolution: false positives were dominated by digit confusion within
the speed-limit family (a 70 sign read as speed_limit_50 at 0.96 conf, an
80 read as speed_limit_100 at 0.95 conf) even for classes with reasonable
instance counts (speed_limit_50: 22 val instances, only 0.30 precision),
and false negatives were consistently small/occluded signs. Both point at
the same fix: the baseline's 960px input still isn't enough resolution to
read a tiny sign's digits or find it behind occlusion (Phase 2 EDA: median
box is 0.13% of image area). Class-imbalance is real too, but a resolution
increase is the single change that plausibly addresses both observed
failure patterns at once, so it's the one targeted fix made here.

Only imgsz (960 -> 1280) and batch (16 -> 8, to fit 1280px activations in
16GB unified memory) change from train_baseline.py. Everything else --
augmentation hyperparameters, epochs, patience, seed, pretrained COCO
starting weights -- is held identical so the before/after comparison
isolates the effect of resolution.
"""
from pathlib import Path

from ultralytics import YOLO

from aug_hyp import AUG_HYP

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "yolo" / "data.yaml"

RUN_NAME = "improved_yolov8n_1280"


def main():
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        patience=15,
        imgsz=1280,
        batch=8,
        device="mps",
        project=str(ROOT / "runs"),
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        seed=0,
        **AUG_HYP,
    )


if __name__ == "__main__":
    main()
