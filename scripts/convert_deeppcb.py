"""Step 5: Convert DeepPCB annotations to YOLO format and validate the dataset."""

from __future__ import annotations

import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_ROOT = PROJECT_ROOT / "data" / "raw" / "DeepPCB" / "PCBData"
YOLO_ROOT = PROJECT_ROOT / "data" / "yolo"

CLASS_NAMES: dict[int, str] = {
    0: "open",
    1: "short",
    2: "mousebite",
    3: "spur",
    4: "copper",
    5: "pin-hole",
}


def parse_list_file(list_path: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for raw_line in list_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        img_rel, ann_rel = line.split()
        img_stub = RAW_ROOT / img_rel
        # DeepPCB lists 20085000.jpg; the defective tested image is 20085000_test.jpg
        test_img = img_stub.with_name(f"{img_stub.stem}_test{img_stub.suffix}")
        ann_path = RAW_ROOT / ann_rel
        if not test_img.exists():
            raise FileNotFoundError(f"Missing tested image: {test_img}")
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing annotation file: {ann_path}")
        pairs.append((test_img, ann_path))
    return pairs


def convert_split(
    split_name: str,
    pairs: list[tuple[Path, Path]],
) -> tuple[int, int, Counter[int]]:
    img_dir = YOLO_ROOT / "images" / split_name
    lbl_dir = YOLO_ROOT / "labels" / split_name
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    img_count = 0
    box_count = 0
    class_counts: Counter[int] = Counter()

    for img_path, ann_path in pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Failed to decode image: {img_path}")
        height, width = img.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions ({width}x{height}): {img_path}")

        yolo_lines: list[str] = []
        for raw_line in ann_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) != 5:
                raise ValueError(f"Malformed annotation line in {ann_path}: {line!r}")
            x1, y1, x2, y2, cls_raw = map(float, parts)
            cls_id = int(cls_raw) - 1
            if cls_id not in CLASS_NAMES:
                raise ValueError(f"Unexpected class id {cls_raw} in {ann_path}")

            # Clamp box coordinates cleanly to image bounds
            x1 = max(0.0, min(float(width), x1))
            y1 = max(0.0, min(float(height), y1))
            x2 = max(0.0, min(float(width), x2))
            y2 = max(0.0, min(float(height), y2))
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                raise ValueError(f"Non-positive box in {ann_path}: {line!r}")

            cx = ((x1 + x2) / 2.0) / width
            cy = ((y1 + y2) / 2.0) / height
            nw = bw / width
            nh = bh / height

            yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
            box_count += 1
            class_counts[cls_id] += 1

        stem = ann_path.stem
        dst_img = img_dir / f"{stem}.jpg"
        dst_lbl = lbl_dir / f"{stem}.txt"
        shutil.copy2(img_path, dst_img)
        dst_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        img_count += 1

    return img_count, box_count, class_counts


def validate_yolo_dataset() -> None:
    stems_by_split: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        img_files = sorted((YOLO_ROOT / "images" / split).glob("*.jpg"))
        lbl_files = sorted((YOLO_ROOT / "labels" / split).glob("*.txt"))
        img_stems = {p.stem for p in img_files}
        lbl_stems = {p.stem for p in lbl_files}
        if img_stems != lbl_stems:
            raise AssertionError(f"Mismatch between images and labels in {split}")
        for lbl_path in lbl_files:
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                parts = line.split()
                if len(parts) != 5:
                    raise AssertionError(f"Bad YOLO label format in {lbl_path}: {line!r}")
                cls_id = int(parts[0])
                cx, cy, w, h = map(float, parts[1:])
                if cls_id not in CLASS_NAMES:
                    raise AssertionError(f"Bad class {cls_id} in {lbl_path}")
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                    raise AssertionError(f"Out-of-bounds box in {lbl_path}: {line!r}")
        stems_by_split[split] = img_stems

    if stems_by_split["train"] & stems_by_split["val"]:
        raise AssertionError("Data leakage between train and val!")
    if stems_by_split["train"] & stems_by_split["test"]:
        raise AssertionError("Data leakage between train and test!")
    if stems_by_split["val"] & stems_by_split["test"]:
        raise AssertionError("Data leakage between val and test!")


def main() -> None:
    if not RAW_ROOT.exists():
        raise FileNotFoundError(f"DeepPCB raw data not found at {RAW_ROOT}")

    # Clean previous output if re-running
    for sub in ("images", "labels"):
        target = YOLO_ROOT / sub
        if target.exists():
            try:
                shutil.rmtree(target)
            except OSError as exc:
                raise RuntimeError(f"Failed to clean {target}: {exc}") from exc

    trainval_pairs = parse_list_file(RAW_ROOT / "trainval.txt")
    test_pairs = parse_list_file(RAW_ROOT / "test.txt")

    rng = random.Random(42)
    shuffled = list(trainval_pairs)
    rng.shuffle(shuffled)
    val_size = int(len(shuffled) * 0.2)
    val_pairs = shuffled[:val_size]
    train_pairs = shuffled[val_size:]

    total_classes: Counter[int] = Counter()
    for split_name, pairs in (("train", train_pairs), ("val", val_pairs), ("test", test_pairs)):
        n_img, n_box, cls_counts = convert_split(split_name, pairs)
        total_classes.update(cls_counts)
        print(f"Split {split_name:>5}: {n_img:4d} images, {n_box:5d} boxes")

    dataset_yaml = {
        "path": str(YOLO_ROOT).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": CLASS_NAMES,
    }
    yaml_path = YOLO_ROOT / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")

    validate_yolo_dataset()
    print(f"Dataset YAML written to: {yaml_path}")
    print("Per-class total boxes:")
    for cid, cname in CLASS_NAMES.items():
        print(f"  {cid} ({cname}): {total_classes[cid]}")
    print("Validation PASSED: 1:1 image/label match, valid normalized boxes, zero split overlap.")


if __name__ == "__main__":
    main()
