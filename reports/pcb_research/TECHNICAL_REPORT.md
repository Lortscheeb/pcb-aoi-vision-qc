# PCB-AOI Vision QC — Technical Evaluation Report

**Model:** `YOLO11s` (`runs/train_yolo11s_e100/weights/best.pt`, epoch 33, 19.18 MB, SHA-256 `13fe29d7...57c5`)  
**Dataset:** DeepPCB (`800` train / `200` val / `500` held-out test, `10,013` defect boxes across 6 classes)  
**Hardware:** NVIDIA GeForce RTX 5070 Ti (`16 GB VRAM`, PyTorch `2.11.0+cu128`, Python `3.12.16`)  
**Reproducibility:** Fixed seed `42`, zero split overlap verified, machine-readable outputs in [`research_eval_summary.json`](research_eval_summary.json) and [`split_manifest.json`](split_manifest.json).

---

## 1. Executive Summary

Evaluating `YOLO11s` strictly on the **500 held-out DeepPCB test boards** (3,140 ground-truth defects, zero train/val overlap) confirms strong generalization and surfaces the exact engineering boundaries for factory deployment:

* **Strong held-out generalization:** **96.16% mAP@50** and **73.34% mAP@50-95** on held-out test vs **97.44% mAP@50** and **74.28% mAP@50-95** on validation (`-1.28 pp` mAP@50 gap) at **3.02 ms/board** warm batched GPU inference.
* **Leakage-free threshold calibration:** Selecting the operating point strictly on `val` (`conf = 0.475`) yields **92.94% Precision / 93.06% Recall / 93.00% Micro F1** on held-out test (`2,922 TP`, `222 FP`, `218 FN`).
* **Clear primary failure modes:** **72.1% of false positives** (`160 / 222`) are background detections concentrated in `pin-hole` (`92`) and `short` (`45`), while **66.1% of false negatives** (`144 / 218`) are already localized below threshold.
* **Quantified zero-defect false-alarm risk:** Auditing all **500 held-out clean `_temp` template boards** measures a **19.4%** board false-alarm rate at `conf = 0.475` (**16.0%** at the demo's `conf = 0.55`), directly attributable to DeepPCB's zero empty-board training samples.
* **Stress-test boundaries:** The detector is virtually invariant to lighting shifts, low contrast, and 180° flips (`|ΔmAP@50| ≤ 0.40 pp`), but degrades sharply under defocus blur (`σ = 2.0`: `-10.71 pp` mAP@50) and non-orthogonal board rotation (`+15°`: `-17.69 pp` mAP@50), confirming that **autofocus + fiducial deskewing** are mandatory in production.
* **Checkpoint validation via no-retrain ablation:** `last.pt` (epoch 58) reaches slightly higher mAP@50 (`97.03%`) than `best.pt` (epoch 33, `96.16%`), but suffers a **`-15.12 pp` collapse in mAP@50-95** (`58.22%` vs `73.34%`), validating `best.pt` as the superior localization checkpoint.

---

## 2. Dataset & Split Integrity

All splits were audited prior to evaluation (`split_manifest.json`) with exact SHA-256 hashes over sorted image/label pairs:

| Split | Boards | Boxes | Mean Boxes/Board | Empty Boards | Resolution | Overlap w/ Other Splits |
| :--- | ---: | ---: | ---: | ---: | :---: | :---: |
| `train` | 800 | 5,485 | 6.86 | 0 | 640×640 | 0 |
| `val` | 200 | 1,388 | 6.94 | 0 | 640×640 | 0 |
| `test` (held-out) | 500 | 3,140 | 6.28 | 0 | 640×640 | 0 |
| **Total** | **1,500** | **10,013** | **6.68** | **0** | **640×640** | **Passed** |

Per-class box counts on held-out `test`: `open` (659), `mousebite` (586), `spur` (483), `short` (478), `pin-hole` (470), `copper` (464).

---

## 3. Held-Out Test Scorecard & Threshold Calibration

### 3.1 Validation vs. Held-Out Test (`YOLO11s best.pt`, `640×640`, `nms_iou=0.70`)

| Class | Val AP@50 | Val AP@50-95 | Test AP@50 | Test AP@50-95 | Test P (`0.475`) | Test R (`0.475`) | Test F1 (`0.475`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **All (6 classes)** | **97.44%** | **74.28%** | **96.16%** | **73.34%** | **92.94%** | **93.06%** | **93.00%** |
| `pin-hole` | 97.86% | 82.77% | 99.02% | 84.99% | 82.19% | 99.15% | 89.87% |
| `mousebite` | 98.73% | 73.74% | 98.13% | 73.95% | 95.40% | 95.56% | 95.48% |
| `open` | 98.52% | 68.82% | 97.51% | 65.61% | 96.59% | 94.54% | 95.55% |
| `copper` | 97.25% | 83.62% | 97.16% | 84.42% | 98.63% | 92.89% | 95.67% |
| `spur` | 96.99% | 71.99% | 94.74% | 70.00% | 99.30% | 88.61% | 93.65% |
| `short` | 95.31% | 64.72% | 90.39% | 61.11% | 86.79% | 86.61% | 86.70% |

### 3.2 Operating Points (Selected Strictly on Validation)

Confidence thresholds were swept from `0.05` to `0.95` (step `0.025`, saved in `threshold_sweep_val.csv` and `threshold_sweep_test.csv`) and locked on `val` before reading `test`:

| Operating Point | Conf | Val P / R / F1 | Held-Out Test P / R / F1 | Test TP / FP / FN | Use Case |
| :--- | ---: | :---: | :---: | :---: | :--- |
| `val_best_f1` | `0.475` | 96.77 / 92.80 / 94.74% | **92.94 / 93.06 / 93.00%** | 2,922 / 222 / 218 | Balanced default |
| `val_high_recall` (Val P≥90%) | `0.200` | 90.49 / 95.97 / 93.15% | 85.28 / **95.57** / 90.13% | 3,001 / 518 / **139** | Safety-critical escape minimization |
| `val_high_precision` (Val P≥98%) | `0.600` | 98.05 / 90.63 / 94.20% | **94.91** / 90.86 / 92.84% | 2,853 / **153** / 287 | Low-scrap / low-triage line |
| `demo_v3_conf_0.55` | `0.550` | 97.56 / 92.00 / 94.70% | 94.13 / 91.94 / **93.02%** | 2,887 / 180 / 253 | Visualizer operating point |

**Per-class threshold calibration:** Tuning thresholds per class on `val` raises `pin-hole` held-out test precision from **82.19% → 87.21%** and F1 from **89.87% → 91.95%** (`conf = 0.675`), because `pin-hole` is high-recall (`99.15%`) and over-triggers on trace background at `0.475`.

![Threshold Calibration](charts/threshold_calibration.png)

---

## 4. Failure Analysis & Error Taxonomy (`conf = 0.475`)

Across 500 held-out test boards (`3,140` GT boxes):

* **False Positives (`222` total):**
  * `background_fp`: **160 (72.1%)** — dominated by `pin-hole` (`92`) and `short` (`45`)
  * `class_confusion`: **29 (13.1%)** — top pairs: `mousebite → pin-hole` (`5`), `mousebite → open` (`5`), `spur → short` (`5`), `open → mousebite` (`3`)
  * `localization_error` (correct class, `0.10 ≤ IoU < 0.50`): **16 (7.2%)**
  * `duplicate_detection`: **9 (4.1%)**
  * `class_and_loc_error`: **8 (3.6%)**
* **False Negatives (`218` total):**
  * Concentrated in `short` (`64`), `spur` (`55`), `open` (`36`), `copper` (`33`), `mousebite` (`26`), and only `4` in `pin-hole`.
  * **144 / 218 FNs (66.1%)** have a matching same-class prediction below `conf = 0.475` (calibration/confidence margin issue rather than total visual miss).
  * Median FN box area (`1,295.5 px²`) is slightly larger than median TP box area (`1,176.0 px²`), confirming misses are driven by ambiguous trace geometry rather than sub-pixel defect size.

![Failure Breakdown](charts/failure_breakdown.png)

### Visual Contact Sheets (Green = Ground Truth, Red = Prediction)

![False Positive Gallery](charts/fp_gallery.png)
![False Negative Gallery](charts/fn_gallery.png)

---

## 5. Zero-Defect Clean Template False-Alarm Audit

To measure real-world over-rejection on defect-free boards, `best.pt` was evaluated on all **500 held-out clean `_temp` template boards** paired with the test split:

| Conf Threshold | Clean Boards Flagged (≥1 FP) | Mean FP Boxes / Clean Board |
| ---: | ---: | ---: |
| `0.250` | 33.0% | 0.784 |
| `0.350` | 26.2% | 0.570 |
| `0.475` (`val_best_f1`) | **19.4%** | 0.404 |
| `0.500` | 18.2% | 0.374 |
| `0.550` (`demo_v3`) | **16.0%** | 0.330 |
| `0.650` | 11.6% | 0.254 |
| `0.750` | 7.6% | 0.154 |
| `0.850` | 1.4% | 0.018 |

Because DeepPCB's `train` split contains **0 defect-free boards**, the detector has no negative background supervision. Adding clean `_temp` boards (and synthetic hard-negative trace patches) to training is the single highest-leverage next step for production AOI.

![Clean Template False-Alarm Curve](charts/clean_template_fp_curve.png)

---

## 6. Robustness Stress Suite (12 Perturbations on Held-Out Test)

| Perturbation | Test mAP@50 | Δ mAP@50 | Test mAP@50-95 | Micro F1 (`0.475`) | Δ F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Clean Test (Baseline)** | **96.16%** | — | **73.34%** | **93.00%** | — |
| Grayscale (3-ch Luminance) | 96.10% | -0.06 pp | 73.30% | 92.95% | -0.05 pp |
| Grayscale Low-Contrast | 95.79% | -0.37 pp | 71.14% | 92.62% | -0.38 pp |
| Lighting: Dark (-35%) | 95.76% | -0.40 pp | 71.41% | 92.58% | -0.42 pp |
| Lighting: Bright (+20%) | 96.17% | +0.01 pp | 71.74% | 92.97% | -0.03 pp |
| Lighting: Uneven Gradient | 96.29% | +0.13 pp | 73.46% | 93.33% | +0.33 pp |
| Rotation (180°) | 96.24% | +0.08 pp | 70.17% | 92.49% | -0.51 pp |
| Rotation (90°) | 94.89% | -1.27 pp | 73.90% | 90.51% | -2.49 pp |
| Rotation (+5°) | 92.68% | -3.48 pp | 69.56% | 87.31% | -5.69 pp |
| Gaussian Blur (`σ=1.0`) | 93.39% | -2.77 pp | **36.41%** | 89.45% | -3.55 pp |
| Gaussian Blur (`σ=2.0`) | 85.45% | -10.71 pp | **24.28%** | 81.82% | -11.18 pp |
| Rotation (+15°) | 78.47% | -17.69 pp | **23.25%** | 76.23% | -16.77 pp |
| Gaussian Blur (`σ=3.5`) | 55.53% | -40.63 pp | **13.74%** | 51.26% | -41.74 pp |

**Key takeaway:** Photometric variation (contrast, brightness, vignetting) has negligible impact, whereas optical defocus (`σ ≥ 1.0`) and skew (`≥ 5°`) severely degrade box tightness (`mAP@50-95`). A production AOI cell must enforce rigid camera focus locks and fiducial-based deskewing prior to inference.

![Robustness Stress Profile](charts/robustness_stress.png)

---

## 7. Existing-Artifact & Inference-Time Ablations (No Retraining)

All ablations reuse existing local checkpoints (`best.pt`, `last.pt`, `smoke_yolo11n_e1/best.pt`) evaluated at `conf = 0.475` on held-out test (`n = 500`):

| Configuration | Checkpoint | `imgsz` | `nms_iou` | mAP@50 | mAP@50-95 | Micro P | Micro R | Micro F1 | Latency |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11s `best.pt` (ep33, default)** | `best.pt` (19.2 MB) | 640 | 0.70 | 96.16% | **73.34%** | 92.94% | 93.06% | 93.00% | 3.02 ms |
| YOLO11s `best.pt` (`nms_iou=0.45`) | `best.pt` | 640 | 0.45 | 96.19% | 73.22% | **93.23%** | 93.03% | 93.13% | 3.03 ms |
| YOLO11s `best.pt` (`nms_iou=0.60`) | `best.pt` | 640 | 0.60 | 96.19% | 73.26% | 93.14% | 93.03% | 93.08% | 2.66 ms |
| YOLO11s `best.pt` (`imgsz=768`) | `best.pt` | 768 | 0.70 | 96.62% | 64.26% | 92.77% | 93.12% | 92.94% | 9.90 ms |
| YOLO11s `best.pt` (`imgsz=512`) | `best.pt` | 512 | 0.70 | 94.54% | 46.67% | 90.12% | 90.32% | 90.22% | 6.84 ms |
| YOLO11s `last.pt` (ep58) | `last.pt` (19.2 MB) | 640 | 0.70 | **97.03%** | 58.22% | 92.14% | **95.51%** | **93.79%** | 1.54 ms |
| YOLO11n smoke (ep1) | `smoke/best.pt` (5.5 MB) | 640 | 0.70 | 4.08% | 2.09% | 2.06% | 2.04% | 2.05% | 6.78 ms |

**Ablation findings:**
1. **`best.pt` (ep33) vs `last.pt` (ep58):** Continuing training 25 epochs past best validation slightly raised coarse recall (`mAP@50 +0.87 pp`, `F1 +0.79 pp`) at the cost of a **`-15.12 pp` drop in `mAP@50-95`**, confirming box-regression overfitting and validating Ultralytics' early-best selection.
2. **Input resolution:** Native `640×640` strongly outperforms both `512` (`-26.67 pp` mAP@50-95) and `768` (`-9.08 pp` mAP@50-95, 3.3× slower) without retraining.
3. **NMS IoU:** Tightening `nms_iou` from `0.70` to `0.45–0.60` yields a free `+0.08–0.13 pp` Micro F1 bump by suppressing duplicate detections on overlapping trace defects.

![Existing-Artifact & Inference-Time Ablations](charts/artifact_ablation.png)

---

## 8. Recommended Next Steps for Production AOI

1. **Negative-sample retraining:** Mix held-out-free clean `_temp` boards (15–25% of training batches) to drive clean-board false alarms from `16.0–19.4%` down toward `<1%`.
2. **Per-class confidence thresholds:** Raise `pin-hole` threshold (`~0.675`) while keeping `short`/`spur` lower (`0.40–0.475`) to curb background FPs without sacrificing recall.
3. **Template-difference / Siamese input:** When golden reference templates are registered on an inline SMT machine, feeding `(test, template, |test - template|)` as a 3-channel input directly resolves `short` vs normal tight-pitch trace ambiguity.
4. **Optical & mechanical guardrails:** Enforce fiducial deskewing (`<2°` residual angle) and focus-sharpness checks (Laplacian variance gate) before running inference.
