"""
Shared augmentation hyperparameters for training and for the pre-training
visual check (scripts/augmentation_check.py). Kept in one place so the
pipeline we visually verify is exactly the pipeline used in Phase 4 training.

fliplr is pinned to 0.0: traffic signs are direction-specific (e.g. a
"no left turn" sign flipped horizontally reads as a different, incorrect
sign), so horizontal flip augmentation is never safe for this task.
"""

AUG_HYP = dict(
    mosaic=1.0,        # combine 4 images into one — on
    hsv_h=0.015,        # hue jitter (ultralytics default)
    hsv_s=0.7,          # saturation jitter (ultralytics default)
    hsv_v=0.4,          # value/brightness jitter (ultralytics default) — brightness/contrast-equivalent
    degrees=10.0,       # slight rotation — off (0.0) by default in ultralytics, enabled here
    translate=0.1,      # ultralytics default
    scale=0.5,          # ultralytics default
    shear=0.0,          # no shear
    perspective=0.0,    # no perspective warp
    flipud=0.0,         # no vertical flip
    fliplr=0.0,         # NO horizontal flip — direction-specific signs
    mixup=0.0,
    copy_paste=0.0,
)
