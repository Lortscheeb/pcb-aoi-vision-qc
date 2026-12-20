"""YOLO-03: Train YOLO11s on DeepPCB using the local RTX 5070 Ti."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "data" / "yolo" / "dataset.yaml"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo11s.pt"
WEIGHTS_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt"
RUNS_DIR = PROJECT_ROOT / "runs"
RUN_NAME = "train_yolo11s_e100"


def ensure_weights() -> Path:
    """Download official pretrained yolo11s.pt once into weights/."""
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS_PATH.exists():
        print(f"Downloading {WEIGHTS_URL} -> {WEIGHTS_PATH} ...", flush=True)
        tmp = WEIGHTS_PATH.with_suffix(".pt.part")
        try:
            urllib.request.urlretrieve(WEIGHTS_URL, tmp)
            shutil.move(tmp, WEIGHTS_PATH)
        except Exception as exc:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download {WEIGHTS_URL}: {exc}") from exc
    sha256 = hashlib.sha256(WEIGHTS_PATH.read_bytes()).hexdigest()
    print(
        f"Weights ready: {WEIGHTS_PATH} ({WEIGHTS_PATH.stat().st_size:,} bytes, sha256={sha256[:12]}...)",
        flush=True,
    )
    return WEIGHTS_PATH


def select_device() -> int | str:
    """Auto-select best available accelerator: CUDA GPU -> Apple Silicon MPS -> CPU."""
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-only", action="store_true", help="Skip training and only evaluate existing best.pt")
    args = parser.parse_args()

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {DATA_YAML}")

    device = select_device()
    use_cuda = device == 0
    print(f"Using device: {device}", flush=True)

    save_dir = RUNS_DIR / RUN_NAME
    best_pt = save_dir / "weights" / "best.pt"
    wall_s = 0.0

    if not args.val_only:
        weights = ensure_weights()
        if use_cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        # 1. Load pretrained YOLO11s backbone
        model = YOLO(str(weights))

        # 2. Train on DeepPCB (800 train / 200 val; 500 test images stay untouched)
        t0 = time.perf_counter()
        results = model.train(
            data=str(DATA_YAML),
            epochs=100,
            patience=25,          # Stop early if val mAP doesn't improve for 25 epochs
            imgsz=640,            # Native DeepPCB crop resolution
            batch=16,
            workers=0,            # Safe on Windows
            device=device,
            amp=use_cuda,         # Fast FP16 mixed precision on CUDA GPUs
            cos_lr=True,          # Smooth cosine learning-rate decay
            seed=42,
            project=str(RUNS_DIR),
            name=RUN_NAME,
            exist_ok=True,
            plots=True,           # Generates results.svg, confusion_matrix.svg, val_batch*_pred.jpg
            verbose=True,
        )
        if use_cuda:
            torch.cuda.synchronize()
        wall_s = time.perf_counter() - t0
        save_dir = Path(results.save_dir)
        best_pt = save_dir / "weights" / "best.pt"

    # 3. Evaluate best checkpoint on val split for per-class breakdown
    if not best_pt.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {best_pt}")
    best_model = YOLO(str(best_pt))
    val_res = best_model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=16,
        workers=0,
        device=device,
        project=str(RUNS_DIR),
        name=f"{RUN_NAME}_val",
        exist_ok=True,
        plots=True,
    )

    names = val_res.names
    per_class = {}
    for idx, cls_name in names.items():
        p, r, ap50, ap50_95 = val_res.box.class_result(idx)
        per_class[cls_name] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap50_95), 4),
        }

    summary = {
        "model": "yolo11s.pt",
        "best_weights": str(best_pt),
        "best_weights_sha256": hashlib.sha256(best_pt.read_bytes()).hexdigest(),
        "run_dir": str(save_dir),
        "wall_time_s": round(wall_s, 2),
        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 1) if use_cuda else 0.0,
        "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 1) if use_cuda else 0.0,
        "overall": {
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
        },
        "per_class": per_class,
    }

    out_json = RUNS_DIR / "train_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TRAINING SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
