# Model Card: PCB-AOI Vision QC (`YOLO11s-DeepPCB`)

## Model Details

* **Model Name:** `YOLO11s-DeepPCB` (`runs/train_yolo11s_e100/weights/best.pt`)
* **Architecture:** Ultralytics YOLO11s (~9.4M parameters, 19.18 MB FP16/FP32 checkpoint)
* **Checkpoint SHA-256:** `13fe29d7ddf54cf7907154e7b43dc290e43005ace442e912710f9b44911057c5`
* **Task:** 6-class printed circuit board (PCB) trace defect detection (`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`)
* **Input:** `640×640` raw grayscale PCB board image (3-channel stacked grayscale; no color shader applied to model input)
* **Training Regime:** Early-stopped at epoch 58 (best validation checkpoint at epoch 33), FP16 AMP on NVIDIA GeForce RTX 5070 Ti (`PyTorch 2.11.0+cu128`, seed `42`)
* **License:** Code under MIT License; weights trained on [DeepPCB](https://github.com/tangsanli5201/DeepPCB) (research-purpose benchmark — verify dataset licensing before commercial deployment)

---

## Intended Use & Out-of-Scope Uses

### Intended Use
* Portfolio and research demonstration of real-time Automated Optical Inspection (AOI) for bare-board PCB trace defects.
* Baseline detector for prototyping inline SMT panel inspection pipelines (`fiducial alignment → grid slicing → batched GPU inference → per-slot bad-mark mapping`).

### Out-of-Scope Uses
* **Drop-in safety-critical factory deployment without retraining:** Trained with zero defect-free background boards; requires negative-sample retraining and site-specific calibration before production use.
* **Unaligned or out-of-focus camera feeds:** Performance degrades significantly under defocus blur (`σ ≥ 1.0`) and non-orthogonal rotation (`≥ 5°`).
* **Assembled PCBA / solder-joint / component-placement inspection:** DeepPCB covers bare copper trace defects only, not populated SMD components or X-ray BGA voids.

---

## Training & Evaluation Data

* **Source:** DeepPCB (`1,500` defective boards, `10,013` labeled defect boxes, `640×640` grayscale).
* **Deterministic Split (seed `42`, verified 0-overlap in `reports/pcb_research/split_manifest.json`):**
  * `train`: 800 boards / 5,485 boxes (`0` empty boards)
  * `val`: 200 boards / 1,388 boxes (`0` empty boards)
  * `test` (strictly held-out): 500 boards / 3,140 boxes (`0` empty boards)
* **Zero-Defect Audit Set:** 500 held-out clean `_temp` template boards paired with the official test split.

---

## Evaluation Summary

All metrics below are reproduced by `scripts/eval_pcb_research.py` (`seed=42`) and archived in [`reports/pcb_research/research_eval_summary.json`](reports/pcb_research/research_eval_summary.json).

### Overall Detection Metrics (`640×640`, `nms_iou=0.70`)

| Split | Boards | Boxes | mAP@50 | mAP@50-95 | Latency (RTX 5070 Ti, batch=16) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Validation (`val`) | 200 | 1,388 | 97.44% | 74.28% | — |
| **Held-Out Test (`test`)** | **500** | **3,140** | **96.16%** | **73.34%** | **3.02 ms/board** |

### Val-Calibrated Operating Points (Zero Test Leakage)

| Profile | Conf | Held-Out Test Precision | Held-Out Test Recall | Held-Out Test Micro F1 | Clean `_temp` Board False-Alarm Rate (`n=500`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `val_best_f1` | `0.475` | 92.94% | 93.06% | 93.00% | 19.4% (0.404 FP/board) |
| `demo_v3_conf_0.55` | `0.550` | 94.13% | 91.94% | 93.02% | 16.0% (0.330 FP/board) |
| `val_high_recall` | `0.200` | 85.28% | 95.57% | 90.13% | ~33%+ |
| `val_high_precision` | `0.600` | 94.91% | 90.86% | 92.84% | ~12–16% |

### Per-Class Held-Out Test Performance (`conf = 0.475`)

| Class | GT Boxes | AP@50 | AP@50-95 | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pin-hole` | 470 | 99.02% | 84.99% | 82.19% | 99.15% | 89.87% |
| `mousebite` | 586 | 98.13% | 73.95% | 95.40% | 95.56% | 95.48% |
| `open` | 659 | 97.51% | 65.61% | 96.59% | 94.54% | 95.55% |
| `copper` | 464 | 97.16% | 84.42% | 98.63% | 92.89% | 95.67% |
| `spur` | 483 | 94.74% | 70.00% | 99.30% | 88.61% | 93.65% |
| `short` | 478 | 90.39% | 61.11% | 86.79% | 86.61% | 86.70% |

### Key Stress & Ablation Findings

* **Robustness:** Invariant to luminance/contrast/exposure shifts and 180° flips (`|ΔmAP@50| ≤ 0.40 pp`). Degrades under Gaussian blur (`σ=1.0`: `mAP@50-95` drops `73.34% → 36.41%`; `σ=2.0`: `mAP@50` drops `-10.71 pp`) and non-orthogonal rotation (`+15°`: `mAP@50` drops `-17.69 pp`).
* **Checkpoint Ablation:** `last.pt` (ep58) increases `mAP@50` to `97.03%` but collapses `mAP@50-95` to `58.22%` (`-15.12 pp`), confirming `best.pt` (ep33) is the superior localization checkpoint.
* **Inference Ablation:** Native `640×640` outperforms `512` (`mAP@50-95` `46.67%`) and `768` (`64.26%`, 3.3× slower); tightening `nms_iou` to `0.45–0.60` adds `+0.08–0.13 pp` Micro F1 with no localization loss.

---

## Limitations, Failure Modes & Mitigations

1. **Background False Positives on Clean Boards:** `72.1%` (`160/222`) of held-out test FPs are background triggers (mostly `pin-hole` `92` and `short` `45`), and `16.0–19.4%` of clean `_temp` boards receive ≥1 false alarm. *Mitigation:* Add clean `_temp` boards as negative training examples and apply per-class thresholds (`pin-hole` `conf=0.675` raises test F1 `89.87% → 91.95%`).
2. **Sub-Threshold Misses on `short` / `spur`:** `66.1%` (`144/218`) of held-out test FNs are already localized below `conf=0.475`. *Mitigation:* Use template-difference inputs `(test, template, |test - template|)` when golden references are available.
3. **Optical Sensitivity:** Defocus blur and board skew rapidly degrade IoU tightness. *Mitigation:* Gate inference with focus-sharpness checks and fiducial deskewing (`<2°`).

---

## Reproducibility

```bash
uv run python scripts/eval_pcb_research.py
```

Full analysis and visual failure galleries: [`reports/pcb_research/TECHNICAL_REPORT.md`](reports/pcb_research/TECHNICAL_REPORT.md).
