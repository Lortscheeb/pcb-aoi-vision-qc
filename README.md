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
* **Pure GPU inference speed:** **4.3 ms / board** (~233 FPS at `640×640`)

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
│   └── demo_preview.gif        # 8s README preview loop
├── scripts/
│   ├── verify_gpu.py           # Verifies RTX / CUDA + disables Ultralytics telemetry
│   ├── convert_deeppcb.py      # Converts DeepPCB annotations to YOLO format (800/200/500)
│   ├── smoke_train.py          # 1-epoch GPU pipeline smoke test
│   ├── train_pcb.py            # Full YOLO11s training + validation scorecard
│   └── build_demo_v3.py        # Renders 1080p whole-board hybrid AOI demo + GIF
├── pyproject.toml              # Pinned Python 3.12 + PyTorch cu128 dependencies
└── uv.lock                     # Reproducible lockfile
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
* **Zero negative training examples:** DeepPCB's `train` split contains no defect-free background boards, which causes ~25% of unseen clean `_temp` templates to trigger a false positive at `conf=0.55`. Adding clean template boards as negative background samples during training is the clear next step for production deployment.
* **Scaling to multi-board panels (production path):** Real SMT lines inspect panelized sheets (4–36+ boards/panel) rather than single cutouts. Because `YOLO11s` runs at ~4.3 ms/board, this pipeline extends naturally to full panels via **fiducial alignment → grid slicing into per-board crops → batched GPU inference (tens of ms per panel, estimated) → per-slot bad-mark mapping** (so downstream depaneling rejects only faulty slots instead of scrapping the whole sheet).
* **Dataset license:** Uses [DeepPCB](https://github.com/tangsanli5201/DeepPCB) (repository includes an MIT `LICENSE`; its README notes research-purpose use—verify licensing before any commercial deployment).
