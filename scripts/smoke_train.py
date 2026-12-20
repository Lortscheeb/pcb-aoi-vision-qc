"""Step 6: 1-epoch YOLO11n smoke test on DeepPCB with automatic amp=False fallback on NaN."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_YAML = PROJECT_ROOT / "data" / "yolo" / "dataset.yaml"
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo11n.pt"
RUNS_DIR = PROJECT_ROOT / "runs"


def run_smoke(amp: bool, run_name: str) -> dict[str, object]:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = YOLO(str(WEIGHTS_PATH))
    t0 = time.perf_counter()
    results = model.train(
        data=str(DATA_YAML),
        epochs=1,
        imgsz=640,
        batch=16,
        workers=0,
        device=0,
        amp=amp,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        verbose=True,
        plots=False,
    )
    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t0

    peak_alloc_mib = torch.cuda.max_memory_allocated() / (1024**2)
    peak_reserved_mib = torch.cuda.max_memory_reserved() / (1024**2)

    metrics = getattr(results, "results_dict", {}) or {}
    precision = float(metrics.get("metrics/precision(B)", float("nan")))
    recall = float(metrics.get("metrics/recall(B)", float("nan")))
    map50 = float(metrics.get("metrics/mAP50(B)", float("nan")))
    map50_95 = float(metrics.get("metrics/mAP50-95(B)", float("nan")))

    has_nan = any(math.isnan(v) or math.isinf(v) for v in (precision, recall, map50, map50_95))

    return {
        "amp": amp,
        "run_dir": str(Path(results.save_dir)),
        "wall_time_s": round(wall_s, 2),
        "peak_vram_allocated_mib": round(peak_alloc_mib, 1),
        "peak_vram_reserved_mib": round(peak_reserved_mib, 1),
        "precision": round(precision, 4) if not math.isnan(precision) else None,
        "recall": round(recall, 4) if not math.isnan(recall) else None,
        "mAP50": round(map50, 4) if not math.isnan(map50) else None,
        "mAP50_95": round(map50_95, 4) if not math.isnan(map50_95) else None,
        "has_nan": has_nan,
    }


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing dataset YAML: {DATA_YAML}")
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(f"Missing staged weights: {WEIGHTS_PATH}")

    fallback_used = False
    summary = run_smoke(amp=True, run_name="smoke_yolo11n_e1")
    if summary["has_nan"]:
        print("Detected NaN/Inf metrics with amp=True; retrying with amp=False fallback...")
        fallback_used = True
        summary = run_smoke(amp=False, run_name="smoke_yolo11n_e1_noamp")
        if summary["has_nan"]:
            raise RuntimeError(f"Smoke test still produced NaN/Inf with amp=False: {summary}")

    summary["amp_fallback_used"] = fallback_used
    out_json = RUNS_DIR / "smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SMOKE TEST SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
