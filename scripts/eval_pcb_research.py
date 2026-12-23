"""Reproducible research evaluation suite for PCB-AOI Vision QC (YOLO11 on DeepPCB).

Generates:
  1. Reproducible split manifest with exact counts, per-class distributions, and SHA-256 digests.
  2. Threshold calibration sweep (Precision / Recall / F1 vs confidence) on val and held-out test,
     selecting operating points strictly on val to prevent test leakage.
  3. Failure analysis on held-out test: per-class TP/FP/FN breakdown, error taxonomy
     (background FP, class confusion, localization error, duplicate, missed FN),
     and visual FP/FN contact-sheet galleries.
  4. Zero-defect false-alarm audit on held-out clean `_temp` template boards (if present).
  5. Robustness stress suite on held-out test: grayscale/contrast compression, Gaussian blur,
     lighting/exposure/vignette shifts, and exact box-transformed rotations.
  6. Existing-artifact & inference-time ablations (no retraining): checkpoint comparison
     (`best.pt`, `last.pt`, `smoke_yolo11n_e1/best.pt`), input resolution (`512`, `640`, `768`),
     and NMS IoU (`0.45`, `0.60`, `0.70`).
  7. Publication-ready PNG charts and machine-readable JSON/CSV summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_YAML = PROJECT_ROOT / "data" / "yolo" / "dataset.yaml"
DEFAULT_YOLO_ROOT = PROJECT_ROOT / "data" / "yolo"
DEFAULT_RAW_PCB_ROOT = PROJECT_ROOT / "data" / "raw" / "DeepPCB" / "PCBData"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "runs" / "train_yolo11s_e100" / "weights" / "best.pt"
DEFAULT_LAST_CHECKPOINT = PROJECT_ROOT / "runs" / "train_yolo11s_e100" / "weights" / "last.pt"
DEFAULT_SMOKE_CHECKPOINT = PROJECT_ROOT / "runs" / "smoke_yolo11n_e1" / "weights" / "best.pt"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "reports" / "pcb_research"

CLASS_NAMES: dict[int, str] = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole",
}
NUM_CLASSES = len(CLASS_NAMES)


def set_deterministic_seed(seed_value: int) -> None:
    """Fix all RNG seeds for reproducible evaluation."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_compute_device() -> int | str:
    """Select best available accelerator: CUDA -> MPS -> CPU."""
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def compute_file_sha256(file_path: Path) -> str:
    """Return hex SHA-256 digest for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_commit_sha(repo_root: Path) -> str:
    """Return current HEAD commit SHA, or 'unknown' if unavailable."""
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


@dataclass
class GroundTruthBox:
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class PredictedBox:
    class_id: int
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class ImageRecord:
    stem: str
    image_path: Path
    label_path: Path
    width: int
    height: int
    ground_truth_boxes: list[GroundTruthBox]


def load_yolo_split(yolo_root: Path, split_name: str) -> list[ImageRecord]:
    """Load all image paths and pixel-space ground truth boxes for a YOLO split."""
    img_dir = yolo_root / "images" / split_name
    lbl_dir = yolo_root / "labels" / split_name
    image_files = sorted(img_dir.glob("*.jpg"))
    records: list[ImageRecord] = []

    for img_path in image_files:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            raise FileNotFoundError(f"Missing label file for {img_path}: {lbl_path}")
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to read image: {img_path}")
        height, width = img.shape[:2]

        gt_boxes: list[GroundTruthBox] = []
        for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            cls_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:5])
            x1 = max(0.0, (cx - bw / 2.0) * width)
            y1 = max(0.0, (cy - bh / 2.0) * height)
            x2 = min(float(width), (cx + bw / 2.0) * width)
            y2 = min(float(height), (cy + bh / 2.0) * height)
            gt_boxes.append(GroundTruthBox(cls_id, x1, y1, x2, y2))

        records.append(
            ImageRecord(
                stem=img_path.stem,
                image_path=img_path,
                label_path=lbl_path,
                width=width,
                height=height,
                ground_truth_boxes=gt_boxes,
            )
        )
    return records


def build_split_manifest(
    yolo_root: Path,
    data_yaml_path: Path,
    checkpoint_path: Path,
    seed_value: int,
) -> dict[str, Any]:
    """Generate a reproducible split manifest with exact counts and SHA-256 digests."""
    splits_summary: dict[str, Any] = {}
    stems_by_split: dict[str, set[str]] = {}

    for split_name in ("train", "val", "test"):
        img_dir = yolo_root / "images" / split_name
        lbl_dir = yolo_root / "labels" / split_name
        img_files = sorted(img_dir.glob("*.jpg"))
        lbl_files = sorted(lbl_dir.glob("*.txt"))
        img_stems = {p.stem for p in img_files}
        lbl_stems = {p.stem for p in lbl_files}
        if img_stems != lbl_stems:
            raise AssertionError(f"Image/label stem mismatch in {split_name}")
        stems_by_split[split_name] = img_stems

        split_hasher = hashlib.sha256()
        per_class_boxes: Counter[int] = Counter()
        empty_label_files = 0
        total_boxes = 0
        dimensions_counter: Counter[str] = Counter()

        for img_path in img_files:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            img_sha = compute_file_sha256(img_path)
            lbl_sha = compute_file_sha256(lbl_path)
            split_hasher.update(f"{img_path.stem}:{img_sha}:{lbl_sha}\n".encode("utf-8"))

            img = cv2.imread(str(img_path))
            if img is not None:
                dimensions_counter[f"{img.shape[1]}x{img.shape[0]}"] += 1

            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_label_files += 1
            for ln in lines:
                cls_id = int(ln.split()[0])
                per_class_boxes[cls_id] += 1
                total_boxes += 1

        splits_summary[split_name] = {
            "image_count": len(img_files),
            "label_count": len(lbl_files),
            "empty_label_files": empty_label_files,
            "total_boxes": total_boxes,
            "mean_boxes_per_image": round(total_boxes / max(1, len(img_files)), 3),
            "image_dimensions": dict(dimensions_counter),
            "per_class_boxes": {CLASS_NAMES[cid]: per_class_boxes[cid] for cid in range(NUM_CLASSES)},
            "split_manifest_sha256": split_hasher.hexdigest(),
            "first_5_stems": [p.stem for p in img_files[:5]],
            "last_5_stems": [p.stem for p in img_files[-5:]],
        }

    overlap_train_val = len(stems_by_split["train"] & stems_by_split["val"])
    overlap_train_test = len(stems_by_split["train"] & stems_by_split["test"])
    overlap_val_test = len(stems_by_split["val"] & stems_by_split["test"])
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise AssertionError("Non-zero split overlap detected!")

    manifest = {
        "schema_version": "1.0.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_sha": get_git_commit_sha(PROJECT_ROOT),
        "evaluation_seed": seed_value,
        "split_conversion_seed": 42,
        "dataset_yaml_path": str(data_yaml_path),
        "dataset_yaml_sha256": compute_file_sha256(data_yaml_path),
        "primary_checkpoint_path": str(checkpoint_path),
        "primary_checkpoint_bytes": checkpoint_path.stat().st_size,
        "primary_checkpoint_sha256": compute_file_sha256(checkpoint_path),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "opencv": cv2.__version__,
        },
        "leakage_checks": {
            "train_val_overlap": overlap_train_val,
            "train_test_overlap": overlap_train_test,
            "val_test_overlap": overlap_val_test,
            "passed": True,
        },
        "totals": {
            "total_images": sum(s["image_count"] for s in splits_summary.values()),
            "total_boxes": sum(s["total_boxes"] for s in splits_summary.values()),
        },
        "splits": splits_summary,
    }
    return manifest


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes_a [N, 4] and boxes_b [M, 4] in xyxy format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def run_batched_inference(
    model: YOLO,
    images_bgr: list[np.ndarray],
    device: int | str,
    imgsz: int = 640,
    conf_floor: float = 0.01,
    nms_iou: float = 0.70,
    batch_size: int = 16,
    augment: bool = False,
) -> tuple[list[list[PredictedBox]], float]:
    """Run batched YOLO inference and return predictions per image plus mean ms/image."""
    all_preds: list[list[PredictedBox]] = []
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for start_idx in range(0, len(images_bgr), batch_size):
        batch_imgs = images_bgr[start_idx : start_idx + batch_size]
        results = model.predict(
            source=batch_imgs,
            imgsz=imgsz,
            conf=conf_floor,
            iou=nms_iou,
            device=device,
            half=bool(device == 0),
            augment=augment,
            verbose=False,
        )
        for res in results:
            boxes_out: list[PredictedBox] = []
            if res.boxes is not None and len(res.boxes) > 0:
                xyxy = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                clss = res.boxes.cls.cpu().numpy().astype(int)
                for box, conf, cls_id in zip(xyxy, confs, clss):
                    boxes_out.append(
                        PredictedBox(
                            class_id=int(cls_id),
                            confidence=float(conf),
                            x1=float(box[0]),
                            y1=float(box[1]),
                            x2=float(box[2]),
                            y2=float(box[3]),
                        )
                    )
            all_preds.append(boxes_out)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_image = elapsed_ms / max(1, len(images_bgr))
    return all_preds, ms_per_image


def evaluate_predictions_at_threshold(
    gt_boxes_per_image: list[list[GroundTruthBox]],
    preds_per_image: list[list[PredictedBox]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Compute exact global and per-class TP/FP/FN/P/R/F1 at a confidence threshold."""
    tp_by_class = Counter()
    fp_by_class = Counter()
    fn_by_class = Counter()
    gt_by_class = Counter()

    for gt_list, pred_list in zip(gt_boxes_per_image, preds_per_image):
        filtered_preds = [p for p in pred_list if p.confidence >= conf_threshold]
        filtered_preds.sort(key=lambda p: p.confidence, reverse=True)

        for gt in gt_list:
            gt_by_class[gt.class_id] += 1

        matched_gt_indices: set[int] = set()
        if gt_list and filtered_preds:
            gt_arr = np.array([[g.x1, g.y1, g.x2, g.y2] for g in gt_list], dtype=np.float32)
            pred_arr = np.array([[p.x1, p.y1, p.x2, p.y2] for p in filtered_preds], dtype=np.float32)
            iou_mat = compute_iou_matrix(pred_arr, gt_arr)

            for p_idx, pred in enumerate(filtered_preds):
                best_iou = 0.0
                best_g_idx = -1
                for g_idx, gt in enumerate(gt_list):
                    if gt.class_id != pred.class_id or g_idx in matched_gt_indices:
                        continue
                    iou_val = float(iou_mat[p_idx, g_idx])
                    if iou_val >= iou_threshold and iou_val > best_iou:
                        best_iou = iou_val
                        best_g_idx = g_idx
                if best_g_idx >= 0:
                    matched_gt_indices.add(best_g_idx)
                    tp_by_class[pred.class_id] += 1
                else:
                    fp_by_class[pred.class_id] += 1
        else:
            for pred in filtered_preds:
                fp_by_class[pred.class_id] += 1

        for g_idx, gt in enumerate(gt_list):
            if g_idx not in matched_gt_indices:
                fn_by_class[gt.class_id] += 1

    per_class_metrics: dict[str, Any] = {}
    macro_p_list: list[float] = []
    macro_r_list: list[float] = []
    macro_f1_list: list[float] = []

    for cid in range(NUM_CLASSES):
        tp = tp_by_class[cid]
        fp = fp_by_class[cid]
        fn = fn_by_class[cid]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        macro_p_list.append(prec)
        macro_r_list.append(rec)
        macro_f1_list.append(f1)
        per_class_metrics[CLASS_NAMES[cid]] = {
            "gt_count": gt_by_class[cid],
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    total_tp = sum(tp_by_class.values())
    total_fp = sum(fp_by_class.values())
    total_fn = sum(fn_by_class.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2.0 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    return {
        "conf_threshold": round(conf_threshold, 4),
        "iou_threshold": iou_threshold,
        "total_gt": sum(gt_by_class.values()),
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(float(np.mean(macro_p_list)), 4),
        "macro_recall": round(float(np.mean(macro_r_list)), 4),
        "macro_f1": round(float(np.mean(macro_f1_list)), 4),
        "per_class": per_class_metrics,
    }


def compute_map_metrics(
    gt_boxes_per_image: list[list[GroundTruthBox]],
    preds_per_image: list[list[PredictedBox]],
) -> dict[str, Any]:
    """Compute COCO-style all-point interpolated AP@50 and AP@50:95 across all classes."""
    iou_thresholds = np.linspace(0.50, 0.95, 10)
    ap_table = np.zeros((NUM_CLASSES, len(iou_thresholds)), dtype=np.float64)

    for cid in range(NUM_CLASSES):
        # Collect all predictions and GTs for this class
        class_preds: list[tuple[float, int, np.ndarray]] = []
        gt_by_img: dict[int, np.ndarray] = {}
        total_gt = 0

        for img_idx, (gt_list, pred_list) in enumerate(zip(gt_boxes_per_image, preds_per_image)):
            c_gts = [g for g in gt_list if g.class_id == cid]
            if c_gts:
                gt_by_img[img_idx] = np.array([[g.x1, g.y1, g.x2, g.y2] for g in c_gts], dtype=np.float32)
                total_gt += len(c_gts)
            for p in pred_list:
                if p.class_id == cid:
                    class_preds.append((p.confidence, img_idx, np.array([p.x1, p.y1, p.x2, p.y2], dtype=np.float32)))

        if total_gt == 0 or not class_preds:
            continue

        class_preds.sort(key=lambda item: item[0], reverse=True)
        num_preds = len(class_preds)

        for t_idx, iou_thr in enumerate(iou_thresholds):
            matched_flags: dict[int, np.ndarray] = {
                img_idx: np.zeros(len(arr), dtype=bool) for img_idx, arr in gt_by_img.items()
            }
            tp = np.zeros(num_preds, dtype=np.float64)
            fp = np.zeros(num_preds, dtype=np.float64)

            for p_i, (_, img_idx, p_box) in enumerate(class_preds):
                if img_idx not in gt_by_img:
                    fp[p_i] = 1.0
                    continue
                ious = compute_iou_matrix(p_box[None, :], gt_by_img[img_idx])[0]
                best_g = int(np.argmax(ious))
                if ious[best_g] >= iou_thr and not matched_flags[img_idx][best_g]:
                    matched_flags[img_idx][best_g] = True
                    tp[p_i] = 1.0
                else:
                    fp[p_i] = 1.0

            tp_cum = np.cumsum(tp)
            fp_cum = np.cumsum(fp)
            recalls = tp_cum / total_gt
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-12)

            # All-point interpolation (COCO / Ultralytics style)
            mrec = np.concatenate(([0.0], recalls, [1.0]))
            mpre = np.concatenate(([1.0], precisions, [0.0]))
            mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
            idx = np.where(mrec[1:] != mrec[:-1])[0]
            ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
            ap_table[cid, t_idx] = ap

    per_class_ap = {
        CLASS_NAMES[cid]: {
            "AP50": round(float(ap_table[cid, 0]), 4),
            "AP50_95": round(float(np.mean(ap_table[cid])), 4),
        }
        for cid in range(NUM_CLASSES)
    }
    return {
        "mAP50": round(float(np.mean(ap_table[:, 0])), 4),
        "mAP50_95": round(float(np.mean(ap_table)), 4),
        "per_class": per_class_ap,
    }


def analyze_failure_taxonomy(
    records: list[ImageRecord],
    preds_per_image: list[list[PredictedBox]],
    conf_threshold: float,
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Detailed FP/FN taxonomy + ranked examples for visual galleries."""
    fp_records: list[dict[str, Any]] = []
    fn_records: list[dict[str, Any]] = []
    fp_type_counts: Counter[str] = Counter()
    fp_type_by_class: dict[str, Counter[str]] = {CLASS_NAMES[c]: Counter() for c in range(NUM_CLASSES)}
    confusion_pairs: Counter[str] = Counter()
    fn_by_class: Counter[str] = Counter()
    fn_sub_threshold_rescued = 0
    fn_area_pixels: list[float] = []
    tp_area_pixels: list[float] = []

    for img_idx, (rec, pred_list) in enumerate(zip(records, preds_per_image)):
        gt_list = rec.ground_truth_boxes
        filtered_preds = [p for p in pred_list if p.confidence >= conf_threshold]
        filtered_preds.sort(key=lambda p: p.confidence, reverse=True)

        gt_arr = (
            np.array([[g.x1, g.y1, g.x2, g.y2] for g in gt_list], dtype=np.float32)
            if gt_list
            else np.zeros((0, 4), dtype=np.float32)
        )
        pred_arr = (
            np.array([[p.x1, p.y1, p.x2, p.y2] for p in filtered_preds], dtype=np.float32)
            if filtered_preds
            else np.zeros((0, 4), dtype=np.float32)
        )
        iou_mat = compute_iou_matrix(pred_arr, gt_arr) if len(filtered_preds) and len(gt_list) else np.zeros((len(filtered_preds), len(gt_list)), dtype=np.float32)

        matched_gt_indices: set[int] = set()
        for p_idx, pred in enumerate(filtered_preds):
            best_same_iou = 0.0
            best_same_g = -1
            for g_idx, gt in enumerate(gt_list):
                if gt.class_id != pred.class_id or g_idx in matched_gt_indices:
                    continue
                iou_val = float(iou_mat[p_idx, g_idx])
                if iou_val >= iou_threshold and iou_val > best_same_iou:
                    best_same_iou = iou_val
                    best_same_g = g_idx

            if best_same_g >= 0:
                matched_gt_indices.add(best_same_g)
                g_box = gt_list[best_same_g]
                tp_area_pixels.append((g_box.x2 - g_box.x1) * (g_box.y2 - g_box.y1))
                continue

            # Classify FP error type
            fp_type = "background_fp"
            best_any_iou = float(np.max(iou_mat[p_idx])) if len(gt_list) > 0 else 0.0
            best_any_g = int(np.argmax(iou_mat[p_idx])) if len(gt_list) > 0 else -1
            related_gt_class = None

            if best_any_g >= 0 and best_any_iou >= 0.10:
                gt_hit = gt_list[best_any_g]
                related_gt_class = CLASS_NAMES[gt_hit.class_id]
                if gt_hit.class_id == pred.class_id:
                    if best_any_iou >= iou_threshold and best_any_g in matched_gt_indices:
                        fp_type = "duplicate_detection"
                    else:
                        fp_type = "localization_error"
                else:
                    if best_any_iou >= iou_threshold:
                        fp_type = "class_confusion"
                        confusion_pairs[f"{CLASS_NAMES[gt_hit.class_id]}->{CLASS_NAMES[pred.class_id]}"] += 1
                    else:
                        fp_type = "class_and_loc_error"

            fp_type_counts[fp_type] += 1
            fp_type_by_class[CLASS_NAMES[pred.class_id]][fp_type] += 1
            fp_records.append(
                {
                    "image_index": img_idx,
                    "stem": rec.stem,
                    "image_path": str(rec.image_path),
                    "pred_class": CLASS_NAMES[pred.class_id],
                    "confidence": round(pred.confidence, 4),
                    "pred_box": [round(pred.x1, 1), round(pred.y1, 1), round(pred.x2, 1), round(pred.y2, 1)],
                    "fp_type": fp_type,
                    "best_gt_iou": round(best_any_iou, 3),
                    "related_gt_class": related_gt_class,
                }
            )

        # Analyze unmatched GTs (False Negatives)
        all_pred_arr = (
            np.array([[p.x1, p.y1, p.x2, p.y2] for p in pred_list], dtype=np.float32)
            if pred_list
            else np.zeros((0, 4), dtype=np.float32)
        )
        all_iou_mat = compute_iou_matrix(all_pred_arr, gt_arr) if len(pred_list) and len(gt_list) else np.zeros((len(pred_list), len(gt_list)), dtype=np.float32)

        for g_idx, gt in enumerate(gt_list):
            if g_idx in matched_gt_indices:
                continue
            fn_by_class[CLASS_NAMES[gt.class_id]] += 1
            box_area = (gt.x2 - gt.x1) * (gt.y2 - gt.y1)
            fn_area_pixels.append(box_area)

            # Check if a sub-threshold prediction existed at IoU >= 0.50 with same class
            best_sub_conf = 0.0
            best_sub_iou = 0.0
            best_other_cls = None
            best_other_conf = 0.0
            for p_i, p in enumerate(pred_list):
                iou_val = float(all_iou_mat[p_i, g_idx])
                if p.class_id == gt.class_id and iou_val >= iou_threshold:
                    if p.confidence > best_sub_conf:
                        best_sub_conf = p.confidence
                        best_sub_iou = iou_val
                elif p.class_id != gt.class_id and iou_val >= iou_threshold and p.confidence >= conf_threshold:
                    if p.confidence > best_other_conf:
                        best_other_conf = p.confidence
                        best_other_cls = CLASS_NAMES[p.class_id]

            if best_sub_conf > 0.0:
                fn_sub_threshold_rescued += 1
                fn_reason = "sub_threshold_score"
            elif best_other_cls is not None:
                fn_reason = f"misclassified_as_{best_other_cls}"
            else:
                fn_reason = "completely_missed"

            fn_records.append(
                {
                    "image_index": img_idx,
                    "stem": rec.stem,
                    "image_path": str(rec.image_path),
                    "gt_class": CLASS_NAMES[gt.class_id],
                    "gt_box": [round(gt.x1, 1), round(gt.y1, 1), round(gt.x2, 1), round(gt.y2, 1)],
                    "box_area_px": round(box_area, 1),
                    "fn_reason": fn_reason,
                    "best_same_class_sub_conf": round(best_sub_conf, 4),
                    "best_same_class_sub_iou": round(best_sub_iou, 3),
                    "conflicting_pred_class": best_other_cls,
                }
            )

    fp_records.sort(key=lambda r: r["confidence"], reverse=True)
    fn_records.sort(key=lambda r: (r["fn_reason"] != "completely_missed", r["box_area_px"]))

    return {
        "conf_threshold": round(conf_threshold, 4),
        "total_fp": len(fp_records),
        "total_fn": len(fn_records),
        "fp_type_counts": dict(fp_type_counts),
        "fp_type_by_class": {k: dict(v) for k, v in fp_type_by_class.items()},
        "top_confusion_pairs": dict(confusion_pairs.most_common(12)),
        "fn_by_class": dict(fn_by_class),
        "fn_sub_threshold_count": fn_sub_threshold_rescued,
        "median_tp_box_area_px": round(float(np.median(tp_area_pixels)), 1) if tp_area_pixels else 0.0,
        "median_fn_box_area_px": round(float(np.median(fn_area_pixels)), 1) if fn_area_pixels else 0.0,
        "top_fp_examples": fp_records[:24],
        "top_fn_examples": fn_records[:24],
    }


def apply_rotation_with_boxes(
    image_bgr: np.ndarray,
    gt_boxes: list[GroundTruthBox],
    angle_degrees: float,
) -> tuple[np.ndarray, list[GroundTruthBox]]:
    """Rotate image around its center and compute exact tight AABBs for rotated GT boxes."""
    height, width = image_bgr.shape[:2]
    if angle_degrees % 360 == 0:
        return image_bgr.copy(), list(gt_boxes)

    if angle_degrees == 90.0:
        rot_img = cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
        # (x, y) -> (height - 1 - y, x)
        rot_boxes = []
        for g in gt_boxes:
            nx1 = max(0.0, height - g.y2)
            ny1 = max(0.0, g.x1)
            nx2 = min(float(height), height - g.y1)
            ny2 = min(float(width), g.x2)
            rot_boxes.append(GroundTruthBox(g.class_id, nx1, ny1, nx2, ny2))
        return rot_img, rot_boxes

    if angle_degrees == 180.0:
        rot_img = cv2.rotate(image_bgr, cv2.ROTATE_180)
        rot_boxes = []
        for g in gt_boxes:
            nx1 = max(0.0, width - g.x2)
            ny1 = max(0.0, height - g.y2)
            nx2 = min(float(width), width - g.x1)
            ny2 = min(float(height), height - g.y1)
            rot_boxes.append(GroundTruthBox(g.class_id, nx1, ny1, nx2, ny2))
        return rot_img, rot_boxes

    center = (width / 2.0, height / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_degrees, 1.0)
    rot_img = cv2.warpAffine(
        image_bgr,
        rot_mat,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    rot_boxes = []
    for g in gt_boxes:
        corners = np.array(
            [
                [g.x1, g.y1, 1.0],
                [g.x2, g.y1, 1.0],
                [g.x2, g.y2, 1.0],
                [g.x1, g.y2, 1.0],
            ],
            dtype=np.float32,
        )
        transformed = corners @ rot_mat.T
        nx1 = float(np.clip(np.min(transformed[:, 0]), 0.0, width))
        ny1 = float(np.clip(np.min(transformed[:, 1]), 0.0, height))
        nx2 = float(np.clip(np.max(transformed[:, 0]), 0.0, width))
        ny2 = float(np.clip(np.max(transformed[:, 1]), 0.0, height))
        if (nx2 - nx1) >= 2.0 and (ny2 - ny1) >= 2.0:
            rot_boxes.append(GroundTruthBox(g.class_id, nx1, ny1, nx2, ny2))
    return rot_img, rot_boxes


def apply_uneven_lighting(image_bgr: np.ndarray) -> np.ndarray:
    """Simulate off-axis optical vignette / directional lighting gradient."""
    h, w = image_bgr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Smooth gradient from top-left (1.15x) to bottom-right (0.60x)
    grad = 1.15 - 0.55 * ((xx / max(1, w - 1)) * 0.65 + (yy / max(1, h - 1)) * 0.35)
    shaded = np.clip(image_bgr.astype(np.float32) * grad[:, :, None], 0, 255).astype(np.uint8)
    return shaded


def build_robustness_perturbations() -> list[tuple[str, str, Callable[[np.ndarray, list[GroundTruthBox]], tuple[np.ndarray, list[GroundTruthBox]]]]]:
    """Return ordered list of (id, display_label, transform_fn) perturbations."""
    def tf_grayscale_3ch(img: np.ndarray, boxes: list[GroundTruthBox]):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), boxes

    def tf_grayscale_soft_contrast(img: np.ndarray, boxes: list[GroundTruthBox]):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        soft = np.clip(gray * 0.55 + 58.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(soft, cv2.COLOR_GRAY2BGR), boxes

    def tf_blur_mild(img: np.ndarray, boxes: list[GroundTruthBox]):
        return cv2.GaussianBlur(img, (3, 3), sigmaX=1.0), boxes

    def tf_blur_moderate(img: np.ndarray, boxes: list[GroundTruthBox]):
        return cv2.GaussianBlur(img, (5, 5), sigmaX=2.0), boxes

    def tf_blur_severe(img: np.ndarray, boxes: list[GroundTruthBox]):
        return cv2.GaussianBlur(img, (9, 9), sigmaX=3.5), boxes

    def tf_lighting_dark(img: np.ndarray, boxes: list[GroundTruthBox]):
        return cv2.convertScaleAbs(img, alpha=0.65, beta=-25), boxes

    def tf_lighting_bright(img: np.ndarray, boxes: list[GroundTruthBox]):
        return cv2.convertScaleAbs(img, alpha=1.20, beta=30), boxes

    def tf_lighting_uneven(img: np.ndarray, boxes: list[GroundTruthBox]):
        return apply_uneven_lighting(img), boxes

    def tf_rot_5(img: np.ndarray, boxes: list[GroundTruthBox]):
        return apply_rotation_with_boxes(img, boxes, 5.0)

    def tf_rot_15(img: np.ndarray, boxes: list[GroundTruthBox]):
        return apply_rotation_with_boxes(img, boxes, 15.0)

    def tf_rot_90(img: np.ndarray, boxes: list[GroundTruthBox]):
        return apply_rotation_with_boxes(img, boxes, 90.0)

    def tf_rot_180(img: np.ndarray, boxes: list[GroundTruthBox]):
        return apply_rotation_with_boxes(img, boxes, 180.0)

    return [
        ("grayscale_3ch", "Grayscale (3-ch Lum)", tf_grayscale_3ch),
        ("grayscale_low_contrast", "Grayscale Low-Contrast", tf_grayscale_soft_contrast),
        ("blur_mild_s1", "Gaussian Blur (s=1.0)", tf_blur_mild),
        ("blur_mod_s2", "Gaussian Blur (s=2.0)", tf_blur_moderate),
        ("blur_sev_s3.5", "Gaussian Blur (s=3.5)", tf_blur_severe),
        ("lighting_dark", "Lighting: Dark (-35%)", tf_lighting_dark),
        ("lighting_bright", "Lighting: Bright (+20%)", tf_lighting_bright),
        ("lighting_uneven", "Lighting: Uneven Grad", tf_lighting_uneven),
        ("rotation_5deg", "Rotation (+5 deg)", tf_rot_5),
        ("rotation_15deg", "Rotation (+15 deg)", tf_rot_15),
        ("rotation_90deg", "Rotation (90 deg)", tf_rot_90),
        ("rotation_180deg", "Rotation (180 deg)", tf_rot_180),
    ]


def evaluate_clean_template_false_alarms(
    model: YOLO,
    test_records: list[ImageRecord],
    raw_pcb_root: Path,
    device: int | str,
    conf_thresholds: list[float],
) -> dict[str, Any]:
    """Audit false-alarm rate on held-out defect-free `_temp.jpg` template boards."""
    if not raw_pcb_root.exists():
        return {"available": False, "reason": f"Raw DeepPCB root not found: {raw_pcb_root}"}

    temp_lookup: dict[str, Path] = {}
    for temp_path in raw_pcb_root.rglob("*_temp.jpg"):
        stem = temp_path.stem.replace("_temp", "")
        temp_lookup[stem] = temp_path

    matched_temp_paths: list[Path] = []
    for rec in test_records:
        if rec.stem in temp_lookup:
            matched_temp_paths.append(temp_lookup[rec.stem])

    if not matched_temp_paths:
        return {"available": False, "reason": "No matching _temp.jpg templates found for test stems"}

    temp_images = [cv2.imread(str(p)) for p in matched_temp_paths]
    temp_preds, ms_per_img = run_batched_inference(
        model=model,
        images_bgr=temp_images,
        device=device,
        imgsz=640,
        conf_floor=0.05,
        nms_iou=0.70,
    )

    curve: list[dict[str, Any]] = []
    for thr in conf_thresholds:
        boards_with_fp = 0
        total_fp_boxes = 0
        cls_counts: Counter[str] = Counter()
        for plist in temp_preds:
            kept = [p for p in plist if p.confidence >= thr]
            if kept:
                boards_with_fp += 1
                total_fp_boxes += len(kept)
                for p in kept:
                    cls_counts[CLASS_NAMES[p.class_id]] += 1
        curve.append(
            {
                "conf_threshold": round(thr, 4),
                "clean_boards_evaluated": len(matched_temp_paths),
                "boards_with_false_alarm": boards_with_fp,
                "board_false_alarm_rate": round(boards_with_fp / len(matched_temp_paths), 4),
                "total_fp_boxes": total_fp_boxes,
                "mean_fp_per_clean_board": round(total_fp_boxes / len(matched_temp_paths), 4),
                "fp_by_class": dict(cls_counts),
            }
        )

    return {
        "available": True,
        "clean_boards_evaluated": len(matched_temp_paths),
        "ms_per_image": round(ms_per_img, 2),
        "sweep": curve,
    }


# ---------------------------------------------------------------------------
# Plotting & Visual Gallery Generation
# ---------------------------------------------------------------------------

def configure_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def plot_threshold_calibration(
    val_sweep: list[dict[str, Any]],
    test_sweep: list[dict[str, Any]],
    operating_points: dict[str, Any],
    output_path: Path,
) -> None:
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    val_c = [r["conf_threshold"] for r in val_sweep]
    test_c = [r["conf_threshold"] for r in test_sweep]

    # Left: Validation sweep (used for operating point selection)
    ax = axes[0]
    ax.plot(val_c, [r["micro_precision"] for r in val_sweep], label="Precision (micro)", color="#0284C7", lw=2.2)
    ax.plot(val_c, [r["micro_recall"] for r in val_sweep], label="Recall (micro)", color="#EA580C", lw=2.2)
    ax.plot(val_c, [r["micro_f1"] for r in val_sweep], label="F1 (micro)", color="#0F766E", lw=2.6)

    best_f1_c = operating_points["val_best_f1"]["conf_threshold"]
    hr_c = operating_points["val_high_recall"]["conf_threshold"]
    ax.axvline(best_f1_c, color="#0F766E", ls=":", lw=1.6, label=f"Best-F1 op ({best_f1_c:.2f})")
    ax.axvline(hr_c, color="#7C3AED", ls="--", lw=1.4, label=f"High-Recall op ({hr_c:.2f})")
    ax.set_title("Validation Split (n=200 boards) — Calibration")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.50, 1.01)
    ax.legend(loc="lower left", fontsize=8.5)

    # Right: Held-out Test sweep (unbiased evaluation)
    ax = axes[1]
    ax.plot(test_c, [r["micro_precision"] for r in test_sweep], label="Precision (micro)", color="#0284C7", lw=2.2)
    ax.plot(test_c, [r["micro_recall"] for r in test_sweep], label="Recall (micro)", color="#EA580C", lw=2.2)
    ax.plot(test_c, [r["micro_f1"] for r in test_sweep], label="F1 (micro)", color="#0F766E", lw=2.6)
    ax.axvline(best_f1_c, color="#0F766E", ls=":", lw=1.6, label=f"Val Best-F1 ({best_f1_c:.2f})")
    ax.axvline(0.55, color="#64748B", ls="-.", lw=1.3, label="Demo conf (0.55)")
    ax.set_title("Held-Out Test Split (n=500 boards) — Unbiased Eval")
    ax.set_xlabel("Confidence Threshold")
    ax.set_ylabel("Score")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.50, 1.01)
    ax.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("YOLO11s Threshold Calibration & Operating Point Transfer (DeepPCB)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path)
    plt.close(fig)


def plot_failure_breakdown(
    test_eval_at_op: dict[str, Any],
    taxonomy: dict[str, Any],
    output_path: Path,
) -> None:
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)

    classes = [CLASS_NAMES[i] for i in range(NUM_CLASSES)]
    fps = [test_eval_at_op["per_class"][c]["fp"] for c in classes]
    fns = [test_eval_at_op["per_class"][c]["fn"] for c in classes]
    x = np.arange(len(classes))
    w = 0.36

    ax = axes[0]
    b1 = ax.bar(x - w / 2, fps, width=w, label="False Positives (FP)", color="#DC2626", alpha=0.88)
    b2 = ax.bar(x + w / 2, fns, width=w, label="False Negatives (FN)", color="#2563EB", alpha=0.88)
    ax.bar_label(b1, padding=2, fontsize=8.5)
    ax.bar_label(b2, padding=2, fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15)
    ax.set_ylabel("Count (Held-Out Test, 3,140 GT Boxes)")
    ax.set_title(f"Per-Class FP vs FN at conf={test_eval_at_op['conf_threshold']:.2f}")
    ax.legend()

    ax = axes[1]
    fp_types = ["background_fp", "localization_error", "class_confusion", "duplicate_detection", "class_and_loc_error"]
    fp_labels = ["Background FP", "Localization\n(0.1<=IoU<0.5)", "Class\nConfusion", "Duplicate\nBox", "Class + Loc\nError"]
    counts = [taxonomy["fp_type_counts"].get(t, 0) for t in fp_types]
    colors = ["#EF4444", "#F59E0B", "#8B5CF6", "#06B6D4", "#64748B"]
    bars = ax.bar(fp_labels, counts, color=colors, alpha=0.9)
    ax.bar_label(bars, padding=2, fontsize=9)
    ax.set_ylabel("False Positive Count")
    ax.set_title(f"False Positive Error Taxonomy (Total FP = {taxonomy['total_fp']})")
    ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle("Held-Out Test Failure Analysis Breakdown (YOLO11s)", fontsize=13, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path)
    plt.close(fig)


def plot_robustness_stress(
    baseline_metrics: dict[str, Any],
    robustness_results: list[dict[str, Any]],
    output_path: Path,
) -> None:
    configure_plot_style()
    labels = ["Clean Test\n(Baseline)"] + [r["label"] for r in robustness_results]
    f1_vals = [baseline_metrics["micro_f1"]] + [r["micro_f1"] for r in robustness_results]
    map50_vals = [baseline_metrics["mAP50"]] + [r["mAP50"] for r in robustness_results]

    y = np.arange(len(labels))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=180)
    b1 = ax.barh(y - h / 2, map50_vals, height=h, label="mAP@50", color="#0284C7", alpha=0.9)
    b2 = ax.barh(y + h / 2, f1_vals, height=h, label="Micro F1 (at val op)", color="#0F766E", alpha=0.9)
    ax.axvline(baseline_metrics["mAP50"], color="#0284C7", ls=":", lw=1.2, alpha=0.7)
    ax.axvline(baseline_metrics["micro_f1"], color="#0F766E", ls="--", lw=1.2, alpha=0.7)

    for bar in b1:
        val = bar.get_width()
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)
    for bar in b2:
        val = bar.get_width()
        ax.text(val + 0.008, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.09)
    ax.set_xlabel("Score on Held-Out Test Split (n=500 boards)")
    ax.set_title("Robustness Stress Profile: Grayscale, Blur, Lighting & Rotation (YOLO11s)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_artifact_ablation(ablation_rows: list[dict[str, Any]], output_path: Path) -> None:
    configure_plot_style()
    labels = [r["label"] for r in ablation_rows]
    map50 = [r["mAP50"] for r in ablation_rows]
    map50_95 = [r["mAP50_95"] for r in ablation_rows]
    f1 = [r["micro_f1"] for r in ablation_rows]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(12.5, 5.4), dpi=180)
    b1 = ax.bar(x - w, map50, width=w, label="mAP@50", color="#0284C7")
    b2 = ax.bar(x, map50_95, width=w, label="mAP@50-95", color="#7C3AED")
    b3 = ax.bar(x + w, f1, width=w, label="Micro F1", color="#0F766E")
    ax.bar_label(b1, fmt="%.3f", padding=2, fontsize=7.5, rotation=90)
    ax.bar_label(b2, fmt="%.3f", padding=2, fontsize=7.5, rotation=90)
    ax.bar_label(b3, fmt="%.3f", padding=2, fontsize=7.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.14)
    ax.set_ylabel("Held-Out Test Metric")
    ax.set_title("Existing-Artifact & Inference-Time Ablations (No Retraining)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_clean_template_fp_curve(clean_audit: dict[str, Any], output_path: Path) -> None:
    if not clean_audit.get("available"):
        return
    configure_plot_style()
    sweep = clean_audit["sweep"]
    confs = [r["conf_threshold"] for r in sweep]
    far = [r["board_false_alarm_rate"] * 100.0 for r in sweep]
    mean_fp = [r["mean_fp_per_clean_board"] for r in sweep]

    fig, ax1 = plt.subplots(figsize=(8.8, 4.8), dpi=180)
    l1 = ax1.plot(confs, far, marker="o", color="#DC2626", lw=2.2, label="Boards w/ >=1 False Alarm (%)")
    ax1.set_xlabel("Confidence Threshold")
    ax1.set_ylabel("Clean Board False-Alarm Rate (%)", color="#DC2626")
    ax1.tick_params(axis="y", labelcolor="#DC2626")
    ax1.set_ylim(0, max(105, max(far) + 8))

    ax2 = ax1.twinx()
    l2 = ax2.plot(confs, mean_fp, marker="s", ls="--", color="#1D4ED8", lw=2.0, label="Mean FP Boxes / Clean Board")
    ax2.set_ylabel("Mean False Positive Boxes / Board", color="#1D4ED8")
    ax2.tick_params(axis="y", labelcolor="#1D4ED8")

    lines = l1 + l2
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
    ax1.set_title(
        f"Zero-Defect False-Alarm Audit on Held-Out Clean `_temp` Boards (n={clean_audit['clean_boards_evaluated']})"
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def render_failure_gallery(
    examples: list[dict[str, Any]],
    records_by_stem: dict[str, ImageRecord],
    preds_by_stem: dict[str, list[PredictedBox]],
    conf_threshold: float,
    mode: str,
    output_path: Path,
    max_tiles: int = 12,
) -> int:
    """Render a 3x4 contact sheet of FP or FN cropped inspection tiles with GT (green) & Pred (red)."""
    selected = examples[:max_tiles]
    if not selected:
        return 0

    cols = 4
    rows = math.ceil(len(selected) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(14.0, 3.6 * rows), dpi=160)
    axes_flat = np.array(axes).reshape(-1)

    for idx, ax in enumerate(axes_flat):
        if idx >= len(selected):
            ax.axis("off")
            continue
        item = selected[idx]
        rec = records_by_stem[item["stem"]]
        img = cv2.imread(str(rec.image_path))
        h, w = img.shape[:2]

        # Focus box
        box = item["pred_box"] if mode == "fp" else item["gt_box"]
        bx1, by1, bx2, by2 = box
        cx, cy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        half_crop = 90
        crop_x1 = int(max(0, min(w - 2 * half_crop, cx - half_crop)))
        crop_y1 = int(max(0, min(h - 2 * half_crop, cy - half_crop)))
        crop_x2 = min(w, crop_x1 + 2 * half_crop)
        crop_y2 = min(h, crop_y1 + 2 * half_crop)

        canvas = img.copy()
        # Draw all GT boxes in green
        for g in rec.ground_truth_boxes:
            cv2.rectangle(canvas, (int(g.x1), int(g.y1)), (int(g.x2), int(g.y2)), (34, 197, 94), 2)
        # Draw all active predictions in red
        for p in preds_by_stem[rec.stem]:
            if p.confidence >= conf_threshold:
                cv2.rectangle(canvas, (int(p.x1), int(p.y1)), (int(p.x2), int(p.y2)), (239, 68, 68), 2)

        crop_rgb = cv2.cvtColor(canvas[crop_y1:crop_y2, crop_x1:crop_x2], cv2.COLOR_BGR2RGB)
        ax.imshow(crop_rgb)
        ax.set_xticks([])
        ax.set_yticks([])

        if mode == "fp":
            title = (
                f"#{idx+1} {item['stem']}\n"
                f"Pred: {item['pred_class']} ({item['confidence']:.2f}) | {item['fp_type']}"
            )
        else:
            sub_info = (
                f"sub={item['best_same_class_sub_conf']:.2f}"
                if item["best_same_class_sub_conf"] > 0
                else item["fn_reason"]
            )
            title = f"#{idx+1} {item['stem']}\nGT: {item['gt_class']} ({int(item['box_area_px'])}px²) | {sub_info}"
        ax.set_title(title, fontsize=8.5, fontweight="bold")

    legend_note = "Green = Ground Truth | Red = Model Prediction"
    heading = (
        f"Held-Out Test False Positive Gallery (Top {len(selected)} by Confidence, conf >= {conf_threshold:.2f}) — {legend_note}"
        if mode == "fp"
        else f"Held-Out Test False Negative Gallery ({len(selected)} Missed Defects, conf >= {conf_threshold:.2f}) — {legend_note}"
    )
    fig.suptitle(heading, fontsize=12, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.965])
    fig.savefig(output_path)
    plt.close(fig)
    return len(selected)


def write_sweep_csv(sweep_rows: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = [
        "conf_threshold",
        "total_gt",
        "tp",
        "fp",
        "fn",
        "micro_precision",
        "micro_recall",
        "micro_f1",
        "macro_precision",
        "macro_recall",
        "macro_f1",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in sweep_rows:
            writer.writerow({k: row[k] for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible PCB-AOI research evaluation suite.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-yaml", type=Path, default=DEFAULT_DATA_YAML)
    parser.add_argument("--yolo-root", type=Path, default=DEFAULT_YOLO_ROOT)
    parser.add_argument("--raw-pcb-root", type=Path, default=DEFAULT_RAW_PCB_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iou-thresh", type=float, default=0.50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--skip-robustness", action="store_true")
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()

    set_deterministic_seed(args.seed)
    device = select_compute_device()
    out_dir: Path = args.output_dir
    charts_dir = out_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Building reproducible split manifest (seed={args.seed}, device={device})...", flush=True)
    manifest = build_split_manifest(
        yolo_root=args.yolo_root,
        data_yaml_path=args.data_yaml,
        checkpoint_path=args.checkpoint,
        seed_value=args.seed,
    )
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("[2/7] Loading val (200) and held-out test (500) splits + primary checkpoint...", flush=True)
    val_records = load_yolo_split(args.yolo_root, "val")
    test_records = load_yolo_split(args.yolo_root, "test")
    val_images = [cv2.imread(str(r.image_path)) for r in val_records]
    test_images = [cv2.imread(str(r.image_path)) for r in test_records]
    val_gt = [r.ground_truth_boxes for r in val_records]
    test_gt = [r.ground_truth_boxes for r in test_records]

    primary_model = YOLO(str(args.checkpoint))
    val_preds, val_ms = run_batched_inference(primary_model, val_images, device=device, imgsz=640, conf_floor=0.005, nms_iou=0.70, batch_size=args.batch_size)
    test_preds, test_ms = run_batched_inference(primary_model, test_images, device=device, imgsz=640, conf_floor=0.005, nms_iou=0.70, batch_size=args.batch_size)

    val_map = compute_map_metrics(val_gt, val_preds)
    test_map = compute_map_metrics(test_gt, test_preds)
    print(
        f"  Val  mAP@50={val_map['mAP50']:.4f}, mAP@50-95={val_map['mAP50_95']:.4f} ({val_ms:.2f} ms/img)\n"
        f"  Test mAP@50={test_map['mAP50']:.4f}, mAP@50-95={test_map['mAP50_95']:.4f} ({test_ms:.2f} ms/img)",
        flush=True,
    )

    print("[3/7] Running threshold calibration sweep (0.05..0.95 step 0.025)...", flush=True)
    sweep_thresholds = [round(0.05 + 0.025 * i, 4) for i in range(37)]
    val_sweep = [evaluate_predictions_at_threshold(val_gt, val_preds, thr, args.iou_thresh) for thr in sweep_thresholds]
    test_sweep = [evaluate_predictions_at_threshold(test_gt, test_preds, thr, args.iou_thresh) for thr in sweep_thresholds]
    write_sweep_csv(val_sweep, out_dir / "threshold_sweep_val.csv")
    write_sweep_csv(test_sweep, out_dir / "threshold_sweep_test.csv")

    # Select operating points strictly on validation split
    val_best_f1 = max(val_sweep, key=lambda r: (r["micro_f1"], r["micro_precision"]))
    high_recall_candidates = [r for r in val_sweep if r["micro_precision"] >= 0.90]
    val_high_recall = max(high_recall_candidates or val_sweep, key=lambda r: (r["micro_recall"], r["micro_f1"]))
    high_prec_candidates = [r for r in val_sweep if r["micro_precision"] >= 0.98]
    val_high_prec = max(high_prec_candidates or val_sweep, key=lambda r: (r["micro_recall"], r["micro_f1"]))

    # Per-class optimal thresholds on val
    per_class_val_best: dict[str, Any] = {}
    for cid in range(NUM_CLASSES):
        cname = CLASS_NAMES[cid]
        best_row = max(val_sweep, key=lambda r: (r["per_class"][cname]["f1"], r["per_class"][cname]["precision"]))
        test_match = next(r for r in test_sweep if r["conf_threshold"] == best_row["conf_threshold"])
        per_class_val_best[cname] = {
            "val_optimal_conf": best_row["conf_threshold"],
            "val_f1": best_row["per_class"][cname]["f1"],
            "test_precision_at_val_opt": test_match["per_class"][cname]["precision"],
            "test_recall_at_val_opt": test_match["per_class"][cname]["recall"],
            "test_f1_at_val_opt": test_match["per_class"][cname]["f1"],
        }

    def lookup_test_at(conf_val: float) -> dict[str, Any]:
        for row in test_sweep:
            if abs(row["conf_threshold"] - conf_val) < 1e-6:
                return row
        return evaluate_predictions_at_threshold(test_gt, test_preds, conf_val, args.iou_thresh)

    operating_points = {
        "val_best_f1": {
            "conf_threshold": val_best_f1["conf_threshold"],
            "val_metrics": val_best_f1,
            "test_metrics": lookup_test_at(val_best_f1["conf_threshold"]),
        },
        "val_high_recall": {
            "conf_threshold": val_high_recall["conf_threshold"],
            "val_metrics": val_high_recall,
            "test_metrics": lookup_test_at(val_high_recall["conf_threshold"]),
        },
        "val_high_precision": {
            "conf_threshold": val_high_prec["conf_threshold"],
            "val_metrics": val_high_prec,
            "test_metrics": lookup_test_at(val_high_prec["conf_threshold"]),
        },
        "demo_v3_conf_0.55": {
            "conf_threshold": 0.55,
            "val_metrics": lookup_test_at(0.55) if False else evaluate_predictions_at_threshold(val_gt, val_preds, 0.55, args.iou_thresh),
            "test_metrics": lookup_test_at(0.55),
        },
        "per_class_val_calibrated": per_class_val_best,
    }
    best_op_conf = operating_points["val_best_f1"]["conf_threshold"]
    test_eval_at_best_op = operating_points["val_best_f1"]["test_metrics"]

    plot_threshold_calibration(val_sweep, test_sweep, operating_points, charts_dir / "threshold_calibration.png")

    print(f"[4/7] Running failure analysis & generating FP/FN galleries at conf={best_op_conf:.2f}...", flush=True)
    failure_taxonomy = analyze_failure_taxonomy(test_records, test_preds, conf_threshold=best_op_conf, iou_threshold=args.iou_thresh)
    plot_failure_breakdown(test_eval_at_best_op, failure_taxonomy, charts_dir / "failure_breakdown.png")

    records_by_stem = {r.stem: r for r in test_records}
    preds_by_stem = {r.stem: p for r, p in zip(test_records, test_preds)}
    fp_gallery_tiles = render_failure_gallery(
        failure_taxonomy["top_fp_examples"],
        records_by_stem,
        preds_by_stem,
        conf_threshold=best_op_conf,
        mode="fp",
        output_path=charts_dir / "fp_gallery.png",
        max_tiles=12,
    )
    fn_gallery_tiles = render_failure_gallery(
        failure_taxonomy["top_fn_examples"],
        records_by_stem,
        preds_by_stem,
        conf_threshold=best_op_conf,
        mode="fn",
        output_path=charts_dir / "fn_gallery.png",
        max_tiles=12,
    )

    print("[5/7] Auditing zero-defect false alarms on held-out clean `_temp` templates...", flush=True)
    clean_template_audit = evaluate_clean_template_false_alarms(
        model=primary_model,
        test_records=test_records,
        raw_pcb_root=args.raw_pcb_root,
        device=device,
        conf_thresholds=[0.25, 0.35, round(best_op_conf, 3), 0.50, 0.55, 0.65, 0.75, 0.85],
    )
    plot_clean_template_fp_curve(clean_template_audit, charts_dir / "clean_template_fp_curve.png")

    robustness_results: list[dict[str, Any]] = []
    if not args.skip_robustness:
        print("[6/7] Running robustness stress suite on held-out test (12 perturbations)...", flush=True)
        for pert_id, pert_label, pert_fn in build_robustness_perturbations():
            pert_imgs: list[np.ndarray] = []
            pert_gts: list[list[GroundTruthBox]] = []
            for img, gt_list in zip(test_images, test_gt):
                t_img, t_boxes = pert_fn(img, gt_list)
                pert_imgs.append(t_img)
                pert_gts.append(t_boxes)

            p_preds, p_ms = run_batched_inference(
                primary_model, pert_imgs, device=device, imgsz=640, conf_floor=0.005, nms_iou=0.70, batch_size=args.batch_size
            )
            p_map = compute_map_metrics(pert_gts, p_preds)
            p_at_op = evaluate_predictions_at_threshold(pert_gts, p_preds, conf_threshold=best_op_conf, iou_threshold=args.iou_thresh)
            row = {
                "id": pert_id,
                "label": pert_label,
                "mAP50": p_map["mAP50"],
                "mAP50_95": p_map["mAP50_95"],
                "micro_precision": p_at_op["micro_precision"],
                "micro_recall": p_at_op["micro_recall"],
                "micro_f1": p_at_op["micro_f1"],
                "delta_mAP50": round(p_map["mAP50"] - test_map["mAP50"], 4),
                "delta_micro_f1": round(p_at_op["micro_f1"] - test_eval_at_best_op["micro_f1"], 4),
                "ms_per_image": round(p_ms, 2),
            }
            robustness_results.append(row)
            print(f"  {pert_label:<26} mAP@50={row['mAP50']:.4f} (Δ{row['delta_mAP50']:+.4f})  F1={row['micro_f1']:.4f}", flush=True)

        baseline_for_plot = {
            "mAP50": test_map["mAP50"],
            "micro_f1": test_eval_at_best_op["micro_f1"],
        }
        plot_robustness_stress(baseline_for_plot, robustness_results, charts_dir / "robustness_stress.png")

    ablation_results: list[dict[str, Any]] = []
    if not args.skip_ablations:
        print("[7/7] Running existing-artifact & inference-time ablations (no retraining)...", flush=True)
        ablation_configs: list[tuple[str, Path, int, float, bool]] = [
            ("YOLO11s best.pt (ep33, 640)", args.checkpoint, 640, 0.70, False),
            ("YOLO11s best.pt (imgsz=512)", args.checkpoint, 512, 0.70, False),
            ("YOLO11s best.pt (imgsz=768)", args.checkpoint, 768, 0.70, False),
            ("YOLO11s best.pt (nms_iou=0.45)", args.checkpoint, 640, 0.45, False),
            ("YOLO11s best.pt (nms_iou=0.60)", args.checkpoint, 640, 0.60, False),
        ]
        if DEFAULT_LAST_CHECKPOINT.exists():
            ablation_configs.append(("YOLO11s last.pt (ep58, 640)", DEFAULT_LAST_CHECKPOINT, 640, 0.70, False))
        if DEFAULT_SMOKE_CHECKPOINT.exists():
            ablation_configs.append(("YOLO11n smoke (ep1, 640)", DEFAULT_SMOKE_CHECKPOINT, 640, 0.70, False))

        loaded_models: dict[Path, YOLO] = {args.checkpoint: primary_model}
        for label, ckpt_path, imgsz_val, nms_val, aug_val in ablation_configs:
            if ckpt_path not in loaded_models:
                loaded_models[ckpt_path] = YOLO(str(ckpt_path))
            mdl = loaded_models[ckpt_path]
            a_preds, a_ms = run_batched_inference(
                mdl, test_images, device=device, imgsz=imgsz_val, conf_floor=0.005, nms_iou=nms_val, batch_size=args.batch_size, augment=aug_val
            )
            a_map = compute_map_metrics(test_gt, a_preds)
            a_at_op = evaluate_predictions_at_threshold(test_gt, a_preds, conf_threshold=best_op_conf, iou_threshold=args.iou_thresh)
            ablation_row = {
                "label": label,
                "checkpoint": str(ckpt_path.relative_to(PROJECT_ROOT)),
                "checkpoint_bytes": ckpt_path.stat().st_size,
                "imgsz": imgsz_val,
                "nms_iou": nms_val,
                "mAP50": a_map["mAP50"],
                "mAP50_95": a_map["mAP50_95"],
                "micro_precision": a_at_op["micro_precision"],
                "micro_recall": a_at_op["micro_recall"],
                "micro_f1": a_at_op["micro_f1"],
                "ms_per_image": round(a_ms, 2),
            }
            ablation_results.append(ablation_row)
            print(
                f"  {label:<32} mAP@50={ablation_row['mAP50']:.4f}  mAP@50-95={ablation_row['mAP50_95']:.4f}  "
                f"F1={ablation_row['micro_f1']:.4f}  ({ablation_row['ms_per_image']:.2f} ms/img)",
                flush=True,
            )

        plot_artifact_ablation(ablation_results, charts_dir / "artifact_ablation.png")

    full_report = {
        "schema_version": "1.0.0",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit_sha": manifest["git_commit_sha"],
        "seed": args.seed,
        "iou_threshold": args.iou_thresh,
        "checkpoint": {
            "path": str(args.checkpoint),
            "bytes": args.checkpoint.stat().st_size,
            "sha256": manifest["primary_checkpoint_sha256"],
        },
        "validation_summary": {
            "image_count": len(val_records),
            "box_count": sum(len(g) for g in val_gt),
            "ms_per_image": round(val_ms, 2),
            "map": val_map,
        },
        "test_summary": {
            "image_count": len(test_records),
            "box_count": sum(len(g) for g in test_gt),
            "ms_per_image": round(test_ms, 2),
            "map": test_map,
        },
        "operating_points": operating_points,
        "failure_analysis": failure_taxonomy,
        "gallery_tile_counts": {
            "fp_gallery_tiles": fp_gallery_tiles,
            "fn_gallery_tiles": fn_gallery_tiles,
        },
        "clean_template_audit": clean_template_audit,
        "robustness_stress": robustness_results,
        "existing_artifact_ablations": ablation_results,
    }
    (out_dir / "research_eval_summary.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nDONE. All research artifacts written to: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
