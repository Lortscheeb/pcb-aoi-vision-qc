"""Verify accelerator support (CUDA / MPS / CPU) and disable Ultralytics telemetry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import supervision as sv
import torch
import torchvision
import ultralytics
from ultralytics import settings as yolo_settings


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} (CUDA build: {torch.version.cuda})")
    print(f"TorchVision: {torchvision.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}")
    print(f"Supervision: {sv.__version__}")
    print(f"OpenCV: {cv2.__version__}")
    print(f"imageio-ffmpeg: {imageio_ffmpeg.__version__}")

    if torch.cuda.is_available():
        device_idx = 0
        props = torch.cuda.get_device_properties(device_idx)
        cap = torch.cuda.get_device_capability(device_idx)
        arch_list = torch.cuda.get_arch_list()
        print(f"GPU: {props.name}")
        print(f"Compute capability: sm_{cap[0]}{cap[1]} (supported: {', '.join(arch_list)})")
        print(f"Total VRAM: {props.total_memory / (1024**3):.2f} GiB")

        # Smoke-test actual CUDA kernel execution on the GPU (catches arch mismatch)
        a = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        b = torch.randn((1024, 1024), device="cuda", dtype=torch.float16)
        c = a @ b
        torch.cuda.synchronize()
        print(f"CUDA FP16 matmul OK: shape={tuple(c.shape)}, mean={c.float().mean().item():.4f}")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        a = torch.randn((512, 512), device="mps")
        b = torch.randn((512, 512), device="mps")
        c = a @ b
        print(f"Apple Silicon MPS matmul OK: shape={tuple(c.shape)}, mean={c.mean().item():.4f}")
    else:
        print("Accelerator: CPU only (training will be slower; inference still works cleanly)")

    # Disable Ultralytics telemetry (sync=False) using cross-platform settings path
    yolo_settings.update({"sync": False})
    settings_path = Path(yolo_settings.file)
    if not settings_path.exists():
        raise RuntimeError(f"Expected Ultralytics settings file not found at {settings_path}")
    try:
        persisted = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Failed to read Ultralytics settings at {settings_path}: {exc}") from exc
    if persisted.get("sync") is not False:
        raise RuntimeError(f"Ultralytics telemetry sync is not False: {persisted.get('sync')!r}")
    print(f"Ultralytics telemetry sync: {persisted['sync']} (verified at {settings_path})")


if __name__ == "__main__":
    main()
