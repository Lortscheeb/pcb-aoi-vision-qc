# PCB-AOI Vision QC

Real-time **Automated Optical Inspection (AOI)** for printed circuit boards using **YOLO11s** trained locally on an RTX 5070 Ti, paired with a whole-board simulated conveyor visualizer, 3.2× macro defect magnifier, and board-map radar.

![PCB-AOI Vision QC Demo](assets/demo_preview.gif)

---

## Why This Project
Industrial AOI machines cost tens of thousands of dollars, yet many core trace defects (`open`, `short`, `mousebite`, `spur`, `copper`, `pin-hole`) can be localized in **~4.3 ms per board (~230 FPS)** using a lightweight 9.4M-parameter detector.

Instead of stopping at raw bounding boxes, this pipeline turns model detections into an operator-ready inspection reel:
* **Whole-board conveyor framing** showing every defect in full-board context
* **Raw-to-annotated optical scan wipe** revealing detections as each board is inspected
* **3.2× macro magnifier inset + leader line** isolating the primary defect on rejected boards
* **Board-map radar inset** plotting every detected fault across the entire PCB

---

## Validation Scorecard (`YOLO11s` on DeepPCB)

Trained on **800** training boards, validated on **200** boards, with **500** official test boards strictly held out for final demo visualization (zero train/val overlap).

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
| :--- | ---: | ---: | ---: | ---: |
| **All (6 classes)** | **96.5%** | **94.8%** | **97.4%** | **74.1%** |
| `mousebite` | 96.1% | 96.3% | 98.5% | 74.1% |
| `open` | 94.7% | 98.3% | 98.3% | 68.9% |
| `pin-hole` | 96.2% | 96.1% | 98.3% | 83.8% |
| `copper` | 99.5% | 92.4% | 97.4% | 82.0% |
| `spur` | 97.7% | 93.1% | 97.1% | 70.8% |
| `short` | 94.6% | 92.4% | 95.2% | 65.4% |

* **Hardware:** NVIDIA GeForce RTX 5070 Ti (16 GB VRAM, `sm_120`, PyTorch `cu128`, FP16 AMP)
* **Training time:** 7 min 33 sec (early-stopped at epoch 58; best checkpoint saved at epoch 33)
* **Pure GPU inference speed:** **4.3 ms / board** (~233 FPS at `640×640`, single-board) / **3.02 ms / board** (batched `batch=16`)

---

## Research Evaluation & Technical Deep Dive

To go beyond a single validation table, [`scripts/eval_pcb_research.py`](scripts/eval_pcb_research.py) runs a deterministic (`seed=42`), leakage-free evaluation suite across all **500 held-out test boards** (`3,140` defects) and **500 paired clean `_temp` templates**. Full tables, galleries, and methodology live in [`reports/pcb_research/TECHNICAL_REPORT.md`](reports/pcb_research/TECHNICAL_REPORT.md), [`MODEL_CARD.md`](MODEL_CARD.md), and [`reports/pcb_research/research_eval_summary.json`](reports/pcb_research/research_eval_summary.json).

| Evaluation Dimension | Key Measured Result (`YOLO11s best.pt`, Held-Out Test `n=500`) | Artifact |
| :--- | :--- | :--- |
| **Held-Out Generalization** | **96.16% mAP@50** / **73.34% mAP@50-95** (`-1.28 pp` vs val, 0 split overlap) | [`split_manifest.json`](reports/pcb_research/split_manifest.json) |
| **Val-Calibrated Operating Point** | `conf=0.475` (selected on val) → **92.94% P / 93.06% R / 93.00% F1** (`2,922 TP`, `222 FP`, `218 FN`) | [`threshold_calibration.png`](reports/pcb_research/charts/threshold_calibration.png) |
| **Failure Taxonomy** | **72.1% of FPs** (`160/222`) are background triggers (`pin-hole` 92, `short` 45); **66.1% of FNs** (`144/218`) are sub-threshold | [`failure_breakdown.png`](reports/pcb_research/charts/failure_breakdown.png) |
| **Zero-Defect Clean-Board Audit** | **19.4%** of 500 clean `_temp` boards flagged at `conf=0.475` (**16.0%** at demo `0.55`, **1.4%** at `0.85`) | [`clean_template_fp_curve.png`](reports/pcb_research/charts/clean_template_fp_curve.png) |
| **Robustness Stress (12 Tests)** | Lighting/contrast/180° flip invariant (`\|ΔmAP@50\| ≤ 0.40 pp`); blur `σ=2.0` (`-10.71 pp`) & `+15°` skew (`-17.69 pp`) degrade sharply | [`robustness_stress.png`](reports/pcb_research/charts/robustness_stress.png) |
| **No-Retrain Artifact Ablations** | `best.pt` (ep33, `640`) beats `last.pt` (ep58) by **+15.12 pp mAP@50-95** (`73.34%` vs `58.22%`); `nms_iou=0.45` adds `+0.13 pp` F1 | [`artifact_ablation.png`](reports/pcb_research/charts/artifact_ablation.png) |

![Threshold Calibration](reports/pcb_research/charts/threshold_calibration.png)
![Existing-Artifact & Inference-Time Ablations](reports/pcb_research/charts/artifact_ablation.png)

---

## Pipeline Architecture

```text
Held-Out DeepPCB 640×640 Test Board (Raw Grayscale Pixels)
   ↓
YOLO11s (best.pt, FP16 GPU Inference — ~4.3 ms/board)
   ↓
Pass / Reject Verdict + Defect Coordinates & Confidence
   ↓
Editorial Whole-Board Visualizer (OpenCV + Pillow)
   ├── FR-4 Emerald / ENIG Gold Display Shader (visual layer only)
   ├── Raw-to-Annotated Optical Scan Wipe + Attached Defect Callouts
   ├── 3.2× Macro Magnifier Inset + Obstacle-Free Leader Line
   └── 220×220 Board-Map Radar + 1080p H.264 / GIF Export
```

---

## Repository Structure

```text
pcb-vision-qc/
├── assets/
│   └── demo_preview.gif              # 8s README preview loop
├── reports/
│   └── pcb_research/
│       ├── TECHNICAL_REPORT.md       # Full held-out evaluation, failure, stress & ablation report
│       ├── research_eval_summary.json# Machine-readable metrics for all 7 evaluation stages
│       ├── split_manifest.json       # Zero-leakage split counts & SHA-256 manifest
│       ├── threshold_sweep_*.csv     # Val & test confidence sweeps (0.05..0.95)
│       └── charts/                   # 7 publication PNGs (calibration, galleries, stress, ablations)
├── scripts/
│   ├── verify_gpu.py                 # Verifies RTX / CUDA + disables Ultralytics telemetry
│   ├── convert_deeppcb.py            # Converts DeepPCB annotations to YOLO format (800/200/500)
│   ├── smoke_train.py                # 1-epoch GPU pipeline smoke test
│   ├── train_pcb.py                  # Full YOLO11s training + validation scorecard
│   ├── build_demo_v3.py              # Renders 1080p whole-board hybrid AOI demo + GIF
│   └── eval_pcb_research.py          # Reproducible 7-stage research evaluation & ablation suite
├── MODEL_CARD.md                     # Model card (intended use, metrics, risks, limitations)
├── pyproject.toml                    # Pinned Python 3.12 + PyTorch cu128 dependencies
└── uv.lock                           # Reproducible lockfile
```

---

## Quickstart

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/). Scripts automatically select **CUDA**, **Apple Silicon (MPS)**, or **CPU** and fall back gracefully across Windows, macOS, and Linux fonts.

```bash
# 1. Clone repo & install pinned dependencies into an isolated .venv
git clone https://github.com/Lortscheeb/pcb-aoi-vision-qc.git
cd pcb-aoi-vision-qc
uv sync --no-build

# 2. Verify accelerator (CUDA / MPS / CPU) & disable Ultralytics telemetry
uv run python scripts/verify_gpu.py

# 3. Clone DeepPCB (public research benchmark) and convert to YOLO format
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/raw/DeepPCB
uv run python scripts/convert_deeppcb.py

# 4. Train YOLO11s locally (~8 min on RTX 5070 Ti)
uv run python scripts/train_pcb.py

# 5. Render the 1080p AOI demo MP4 + preview GIF from unseen held-out test boards
uv run python scripts/build_demo_v3.py
```

---

## Honest Engineering Notes & Limitations
* **Simulated AOI bench:** DeepPCB is a still-image benchmark, not live factory video. The conveyor reel composites strictly held-out `test` boards (mixing clean `_temp` templates and defective `_test` boards) to simulate an inline inspection stage.
* **Display-only PCB shader:** YOLO11s runs strictly on the untouched raw `640×640` grayscale DeepPCB pixels. The FR-4 emerald solder-mask and ENIG gold-copper shading is applied solely to the display layer for visual clarity.
* **Zero negative training examples:** DeepPCB's `train` split contains no defect-free background boards (`empty_label_files = 0`), which causes **16.0%** of the 500 held-out clean `_temp` templates to trigger a false positive at `conf=0.55` (**19.4%** at `conf=0.475`, measured in [`clean_template_fp_curve.png`](reports/pcb_research/charts/clean_template_fp_curve.png)). Adding clean template boards as negative background samples during training is the clear next step for production deployment.
* **Scaling to multi-board panels (production path):** Real SMT lines inspect panelized sheets (4–36+ boards/panel) rather than single cutouts. Because `YOLO11s` runs at ~4.3 ms/board, this pipeline extends naturally to full panels via **fiducial alignment → grid slicing into per-board crops → batched GPU inference (tens of ms per panel, estimated) → per-slot bad-mark mapping** (so downstream depaneling rejects only faulty slots instead of scrapping the whole sheet).
* **Dataset license:** Uses [DeepPCB](https://github.com/tangsanli5201/DeepPCB) (repository includes an MIT `LICENSE`; its README notes research-purpose use—verify licensing before any commercial deployment).

---

## License
MIT License — Copyright (c) 2026 Aidan Lortscher. See [LICENSE](LICENSE).
