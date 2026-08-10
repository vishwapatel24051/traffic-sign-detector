"""
Phase 4: baseline training.

yolov8n from COCO-pretrained weights, transfer-learned on GTSDB. imgsz=960
(not YOLO's default 640) because Phase 2 EDA found 100% of boxes are smaller
than 5% of image area (median 0.13%) -- small-object detection needs the
extra resolution. Augmentation hyperparameters come from aug_hyp.AUG_HYP,
the exact config visually verified in Phase 3.

Ultralytics natively logs box_loss/cls_loss/dfl_loss/mAP50/mAP50-95 per
epoch to runs/detect/<name>/results.csv, and saves best.pt by validation
fitness (a mAP50/mAP50-95 blend) rather than final-epoch weights -- exactly
what the project spec asks for, no custom logging needed.
"""
from pathlib import Path

from ultralytics import YOLO

from aug_hyp import AUG_HYP

ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = ROOT / "data" / "yolo" / "data.yaml"

RUN_NAME = "baseline_yolov8n"


def main():
    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        patience=15,          # early stopping: stop if val fitness plateaus for 15 epochs
        imgsz=960,
        batch=16,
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
