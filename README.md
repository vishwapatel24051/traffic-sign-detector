# Traffic Sign Detector

A YOLOv8 object detector for German road signs, trained end-to-end from raw
benchmark data through evaluation, a targeted improvement, a live demo, and
an ONNX export — with an emphasis on the evaluation and error-analysis work
that a tutorial-level project usually skips.

## The problem

Detect and classify traffic signs in full street-scene photos: given an
arbitrary road image, draw a box around every sign and label its class. This
is a small-object detection problem (signs are a tiny fraction of the frame)
combined with fine-grained classification (a `speed_limit_70` and a
`speed_limit_100` sign look nearly identical except for two digits).

## Dataset

**[GTSDB](https://benchmark.ini.rub.de/gtsdb_dataset.html)** (German Traffic
Sign **Detection** Benchmark, IJCNN 2013) — 900 full 1360×800 street-scene
images with pixel-coordinate bounding boxes for 43 sign classes, downloaded
directly from the official archive and converted to YOLO format
([scripts/convert_gtsdb_to_yolo.py](scripts/convert_gtsdb_to_yolo.py)).

This is deliberately **not** [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html)
(German Traffic Sign *Recognition* Benchmark), which is a much more popular
dataset consisting of ~50,000 pre-cropped single-sign thumbnails with no
bounding-box annotations at all. GTSRB is a classification dataset; it has no
notion of "where is the sign in the image," which is the entire task here.
Detection requires GTSDB (or an equivalent detection-format dataset).

Split: official IJCNN2013 train/test partition (image index 0–599 → train,
600–899 → val), which gave 600 train / 300 val images, 852 / 361 boxes
respectively, with `data/yolo/data.yaml` listing all 43 named classes.
[scripts/verify_dataset.py](scripts/verify_dataset.py) checks every
image/label pair, box bounds, and class range before anything else runs.

## Exploratory analysis ([scripts/eda.py](scripts/eda.py) → [outputs/eda/](outputs/eda/))

Two findings shaped every later decision:

- **Severe class imbalance**: 34 of 43 classes (79%) have fewer than 50
  total examples; 5 classes have *zero* validation examples at all. This is
  a property of the source benchmark (900 images total), not a data
  pipeline bug.
- **Signs are tiny**: 100% of boxes are smaller than 5% of image area;
  median box is **0.13%** of the image. This directly motivated training at
  960px and then 1280px input resolution, well above YOLO's 640px default.

A ground-truth sample grid ([sample_grid.png](outputs/eda/sample_grid.png))
confirmed the annotations themselves are correct before training on them.

## Augmentation ([scripts/aug_hyp.py](scripts/aug_hyp.py))

Mosaic, HSV (hue/saturation/brightness) jitter, and a slight rotation
(±10°) are enabled. **Horizontal flip is forced off** (`fliplr=0.0`) —
traffic signs are direction-specific (a "keep right" sign flipped becomes a
"keep left" instruction), so mirroring would silently generate mislabeled
training data. [scripts/augmentation_check.py](scripts/augmentation_check.py)
runs the actual ultralytics training-time dataset pipeline (not a
reimplementation) and renders 5 augmented versions of a real training image
plus a mosaic example, visually confirming boxes transform correctly with
the image and no version is ever mirrored.

## Architecture

**YOLOv8n**, COCO-pretrained, transfer-learned on GTSDB. Chosen over
`yolov8s`/`m` for fast iteration given the tiny dataset (600 train images) —
a bigger backbone has more capacity to overfit 600 images, not less. Trained
with `ultralytics` on Apple Silicon (MPS).

## Baseline results ([scripts/train_baseline.py](scripts/train_baseline.py), [scripts/evaluate.py](scripts/evaluate.py))

960px input, 50 epochs, COCO transfer learning, best checkpoint selected by
validation fitness (not final-epoch weights):

| Metric | Value |
|---|---|
| mAP@0.5 | 0.459 |
| mAP@0.5:0.95 | 0.383 |
| Precision | 0.567 |
| Recall | 0.456 |

**Per-class metrics matter more than the overall number here**
([outputs/eval/per_class_metrics.csv](outputs/eval/per_class_metrics.csv)):
well-represented classes did well (`stop`: 0.99 mAP50, `priority_road`: 0.98,
`give_way`: 0.95), while 5 classes were entirely unscoreable (no val
examples) and several more scored near zero.

**The failure-case grid**
([outputs/eval/worst_predictions.png](outputs/eval/worst_predictions.png))
surfaced something more specific than "rare classes fail": a systematic
**digit-confusion pattern within the speed-limit sign family**. A `70` sign
was predicted as `speed_limit_50` at 0.96 confidence; an `80` sign was
predicted as `speed_limit_100` at 0.95 confidence. Checking the per-class
table confirmed this wasn't a data-volume problem — `speed_limit_50` had 22
val instances but only 0.30 precision. The model was localizing these
circular signs correctly but misreading the digit inside. Separately, false
negatives were consistently small or occluded signs (behind branches,
between cars), matching the EDA's small-object finding.

## Targeted improvement: input resolution 960px → 1280px

Both failure modes (illegible digits, missed small/occluded signs) trace to
the same root cause: at 960px a tiny sign is only a handful of pixels.
[scripts/train_improved.py](scripts/train_improved.py) reruns training with
**only `imgsz` changed** (960→1280, batch 16→8 to fit memory) — same data,
augmentation, epochs, seed, and starting weights as the baseline, isolating
the effect of resolution.

**Before → after:**

| Metric | Baseline (960px) | Improved (1280px) | Δ |
|---|---|---|---|
| mAP@0.5 | 0.459 | **0.516** | +0.057 |
| mAP@0.5:0.95 | 0.383 | **0.430** | +0.047 |
| Precision | 0.567 | 0.438 | −0.129 |
| Recall | 0.456 | **0.543** | +0.087 |

**The speed-limit family specifically** — the classes whose digit-confusion
false positives motivated this fix:

| Class | val instances | mAP50 before | mAP50 after |
|---|---|---|---|
| speed_limit_100 | 4 | 0.241 | **0.888** |
| speed_limit_80 | 16 | 0.436 | **0.870** |
| speed_limit_120 | 10 | 0.750 | **0.917** |
| speed_limit_70 | 37 | 0.547 | **0.740** |
| speed_limit_60 | 9 | 0.091 | **0.294** |
| speed_limit_50 | 22 | 0.612 | 0.660 |

**Why it helped:** ~78% more linear resolution on the same physical sign is
enough for the network to actually resolve the digits, so every speed-limit
class except `speed_limit_30` improved, several dramatically. Recall also
rose (fewer missed small signs), consistent with the other failure mode
identified in Phase 5.

**Why it's not a full fix:** precision dropped overall (0.567→0.438) — the
model now fires more readily at the low analysis threshold used for failure
inspection, including on some new confusions (`no_entry` misread as
`no_overtaking`, both red-circle signs). The improved model's own failure
grid ([outputs/eval_improved/worst_predictions.png](outputs/eval_improved/worst_predictions.png))
still shows an `80` sign misread as `speed_limit_50` at 0.98 confidence in
one case. And this fix does nothing for the 5 zero-instance classes — it
targets resolution, not data volume, so class imbalance remains unaddressed
(see below).

## Demo ([app.py](app.py))

Gradio app using the improved (1280px) model. Upload an image (or use one of
the bundled [demo_examples/](demo_examples/)) to see predicted boxes, class
labels, and confidence scores drawn on it. Inference runs once per image at
a low confidence floor; the confidence slider only re-filters and redraws
the cached detections, so it updates instantly without re-running the model.

```
python app.py
```

## Deployment: ONNX export

The final model is exported to ONNX
(`runs/improved_yolov8n_1280/weights/best.onnx`) and verified with
[scripts/verify_onnx_portable.py](scripts/verify_onnx_portable.py), which
was run in a **separate, minimal virtual environment containing only
`onnxruntime`, `numpy`, `pillow`, and `pyyaml` — no `torch`, no
`ultralytics`** — with all pre/post-processing (letterbox resize, box
decoding, NMS) implemented by hand. This confirms the export is genuinely
portable rather than merely "works inside the same script that trained it."
Detections matched the ultralytics-based pipeline closely on the same test
image.

## What I'd change with more data / compute / time

- **Class imbalance is the biggest unaddressed problem.** 5 of 43 classes
  have zero validation examples and several more have single-digit example
  counts; no amount of resolution tuning fixes that. The right next step
  (explicitly deferred in Phase 6 to isolate the resolution effect) is
  class-weighted loss or oversampling of rare classes, or — better — more
  source data. GTSDB is only 900 images total; a Roboflow-style detection
  dataset with thousands of images per class would likely help more than
  any architecture change.
- **The speed-limit digit confusion isn't fully solved.** Even at 1280px,
  some misreads remain. A higher-resolution crop/two-stage approach (detect
  the sign, then classify the crop at full resolution) would likely resolve
  this more completely than brute-force input resolution.
- **Precision regressed** with the resolution increase. Worth exploring
  whether a higher confidence operating threshold at deployment time (rather
  than the 0.1–0.25 analysis thresholds used here) recovers most of that
  precision without giving back the recall gains — the demo's confidence
  slider makes this trade-off directly explorable.
- **Only yolov8n was tried.** Given more compute budget, yolov8s/m at
  1280px would be a natural next comparison now that resolution is known to
  matter more than expected for this dataset.

## Project structure

```
scripts/
  convert_gtsdb_to_yolo.py   raw GTSDB -> YOLO format
  verify_dataset.py          fail-loud dataset structure/label validation
  eda.py                     class distribution, bbox size, sample grid
  aug_hyp.py                 shared augmentation hyperparameters
  augmentation_check.py      visualizes real training-time augmentation
  train_baseline.py          960px baseline training
  evaluate.py                per-class metrics, confusion matrix, failure grid
  train_improved.py          1280px targeted-improvement training
  verify_onnx_portable.py    standalone ONNX portability check
app.py                       Gradio demo
data/yolo/                   converted dataset (gitignored, regenerate via convert script)
outputs/                     EDA, augmentation-check, and evaluation artifacts
runs/                        ultralytics training runs + checkpoints (gitignored)
```

## Reproducing

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install ultralytics torch matplotlib opencv-python pyyaml pandas seaborn gradio onnx onnxruntime pillow

python scripts/convert_gtsdb_to_yolo.py   # downloads must be placed in data/raw/ first
python scripts/verify_dataset.py
python scripts/eda.py
python scripts/augmentation_check.py
python scripts/train_baseline.py
python scripts/evaluate.py
python scripts/train_improved.py
python scripts/evaluate.py --weights runs/improved_yolov8n_1280/weights/best.pt --imgsz 1280 --out outputs/eval_improved
python scripts/verify_onnx_portable.py
python app.py
```
