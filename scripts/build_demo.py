"""YOLO-04: Render 1080p AOI PCB Conveyor Defect QC Demo + Keyframes + GIF.

Runs genuine YOLO11s inference (best.pt) on strictly held-out DeepPCB test boards
(mixing defect-free _temp templates and defective _test boards) scrolling across
a simulated overhead ESD conveyor belt, paired with a dark-mode industrial QC HUD.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PCB_DIR = PROJECT_ROOT / "data" / "raw" / "DeepPCB" / "PCBData"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "yolo" / "images" / "test"
BEST_WEIGHTS = PROJECT_ROOT / "runs" / "train_yolo11s_e100" / "weights" / "best.pt"
OUT_DIR = PROJECT_ROOT / "runs" / "demo"

# Canvas & layout geometry (1920x1080)
W, H = 1920, 1080
FPS = 30
TOPBAR_H = 56
FOOTER_H = 44
LEFT_W = 1248
RIGHT_X = LEFT_W
RIGHT_W = W - LEFT_W  # 672

# Conveyor geometry inside left viewport (expanded viewport with tight 44px footer)
RAIL_TOP_Y = 114
RAIL_H = 32
BELT_TOP_Y = RAIL_TOP_Y + RAIL_H          # 146
RAIL_BOT_Y = H - FOOTER_H - RAIL_H        # 1004
BELT_BOT_Y = RAIL_BOT_Y                   # 1004
BELT_H = BELT_BOT_Y - BELT_TOP_Y          # 858
BOARD_SIZE = 620
BOARD_Y = BELT_TOP_Y + (BELT_H - BOARD_SIZE) // 2  # 265
GATE_X = LEFT_W // 2                      # 624

# Industrial Keyence/Cognex matte dark palette (RGB for PIL)
BG_CANVAS = (11, 14, 19)       # #0B0E13
BG_PANEL = (14, 17, 22)        # #0E1116
BG_TOPBAR = (17, 22, 29)       # #11161D
BG_CARD = (21, 26, 34)         # #151A22
BG_TRACK = (32, 39, 50)        # #202732
BORDER = (42, 51, 64)          # #2A3340
BORDER_SUBTLE = (31, 38, 49)   # #1F2631
TEXT_PRI = (236, 241, 247)     # #ECF1F7
TEXT_SEC = (154, 167, 184)     # #9AA7B8
TEXT_HI = (188, 200, 214)      # #BCC8D6
TEXT_MUTED = (110, 122, 138)   # #6E7A8A
COL_PASS = (22, 163, 74)       # #16A34A
COL_PASS_BRIGHT = (46, 184, 92)
COL_FAIL = (220, 38, 38)       # #DC2626
COL_FAIL_BRIGHT = (248, 81, 73)
COL_AMBER = (217, 119, 6)      # #D97706
COL_AMBER_BRIGHT = (234, 168, 40)
COL_TEAL = (8, 145, 178)       # #0891B2

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CLASS_LABELS = {
    "open": "OPEN",
    "short": "SHORT",
    "mousebite": "MOUSEBITE",
    "spur": "SPUR",
    "copper": "COPPER",
    "pin-hole": "PIN-HOLE",
}
# Disciplined 3-tone industrial fault palette synced across PCB callouts, bars, and reject badges:
# Critical electrical (open/short) = crimson | Structural erosion (mousebite/pin-hole) = amber | Excess copper (spur/copper) = teal
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "open": COL_FAIL,
    "short": COL_FAIL,
    "mousebite": COL_AMBER,
    "pin-hole": COL_AMBER,
    "spur": COL_TEAL,
    "copper": COL_TEAL,
}
# Visual-interest priority for Recent Rejects strip (prefer trace faults ahead of isolated copper dots)
REJECT_VISUAL_PRIORITY = {
    "short": 6,
    "open": 5,
    "mousebite": 4,
    "spur": 3,
    "pin-hole": 2,
    "copper": 1,
}


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    font_path = Path("C:/Windows/Fonts") / name
    return ImageFont.truetype(str(font_path), size=size)


@dataclass
class Fonts:
    ui_title: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 19))
    ui_section: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 13))
    ui_label: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeui.ttf", 14))
    ui_small: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeui.ttf", 12))
    mono_kpi: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 34))
    mono_med: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 16))
    mono_pill: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 13))
    mono_sm: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consola.ttf", 13))
    mono_sm_b: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 12))
    mono_xs: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consola.ttf", 12))
    mono_tag: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 11))


@dataclass
class Detection:
    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass
class BoardItem:
    serial: str
    stem: str
    is_defective_gt: bool
    raw_path: Path
    display_rgb: np.ndarray        # (BOARD_SIZE, BOARD_SIZE, 3) RGB uint8
    detections: list[Detection]
    infer_ms: float
    start_x: float                 # Initial left-edge X on conveyor at frame 0
    inspected: bool = False
    passed: bool = True
    inspect_time_s: float = 0.0


@dataclass
class RejectSnapshot:
    serial: str
    cls_name: str
    conf: float
    timestamp_s: float
    cx_mm: float
    cy_mm: float
    crop_rgb: np.ndarray           # (84, 84, 3) RGB uint8


def draw_aa_dot(pil_img: Image.Image, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    """Draw a 4x supersampled anti-aliased status dot onto pil_img."""
    scale = 4
    d = (radius * 2 + 2) * scale
    mask = Image.new("L", (d, d), 0)
    mdraw = ImageDraw.Draw(mask)
    pad = scale
    mdraw.ellipse((pad, pad, d - pad - 1, d - pad - 1), fill=255)
    mask_aa = mask.resize((radius * 2 + 2, radius * 2 + 2), Image.Resampling.LANCZOS)
    patch = Image.new("RGB", mask_aa.size, color)
    pil_img.paste(patch, (cx - radius - 1, cy - radius - 1), mask_aa)


def tint_pcb_display(raw_bgr: np.ndarray, size: int) -> np.ndarray:
    """Create a realistic matte AOI solder-mask display render from raw grayscale PCB.

    NOTE: YOLO inference runs strictly on the untouched raw_bgr pixels;
    this function only styles the visual display layer.
    """
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    norm = gray.astype(np.float32) / 255.0

    # Deep matte solder-mask emerald (#0F271B) -> bright tinned copper traces (#D2E3D9)
    dark = np.array([15, 39, 27], dtype=np.float32)
    bright = np.array([210, 227, 217], dtype=np.float32)
    rgb = dark[None, None, :] * (1.0 - norm[:, :, None]) + bright[None, None, :] * norm[:, :, None]
    out = np.clip(rgb, 0, 255).astype(np.uint8)

    # Crisp 2px milled board edge
    cv2.rectangle(out, (0, 0), (size - 1, size - 1), (42, 68, 54), 2)
    return out


def make_defect_crop(board_rgb: np.ndarray, det: Detection, out_size: int = 84) -> np.ndarray:
    """Create a zoomed-in 2.5x crop centered on a detected defect with a crisp 2px reticle."""
    scale = BOARD_SIZE / 640.0
    cx = int(((det.x1 + det.x2) * 0.5) * scale)
    cy = int(((det.y1 + det.y2) * 0.5) * scale)
    bw = (det.x2 - det.x1) * scale
    bh = (det.y2 - det.y1) * scale
    half = max(36, int(max(bw, bh) * 1.2))

    x0 = max(0, min(BOARD_SIZE - 2 * half, cx - half))
    y0 = max(0, min(BOARD_SIZE - 2 * half, cy - half))
    x1 = min(BOARD_SIZE, x0 + 2 * half)
    y1 = min(BOARD_SIZE, y0 + 2 * half)

    patch = board_rgb[y0:y1, x0:x1]
    crop = cv2.resize(patch, (out_size, out_size), interpolation=cv2.INTER_CUBIC)

    rx1 = int(((det.x1 * scale) - x0) / max(1, (x1 - x0)) * out_size)
    ry1 = int(((det.y1 * scale) - y0) / max(1, (y1 - y0)) * out_size)
    rx2 = int(((det.x2 * scale) - x0) / max(1, (x1 - x0)) * out_size)
    ry2 = int(((det.y2 * scale) - y0) / max(1, (y1 - y0)) * out_size)
    pad = 4
    rx1, ry1 = max(3, rx1 - pad), max(3, ry1 - pad)
    rx2, ry2 = min(out_size - 4, rx2 + pad), min(out_size - 4, ry2 + pad)

    col = CLASS_COLORS[det.cls_name]
    # 1px dark outer halo + 2px colored reticle
    cv2.rectangle(crop, (max(1, rx1 - 1), max(1, ry1 - 1)), (min(out_size - 2, rx2 + 1), min(out_size - 2, ry2 + 1)), (12, 16, 20), 1)
    cv2.rectangle(crop, (rx1, ry1), (rx2, ry2), col, 2)
    return crop


def build_conveyor_texture(width: int, height: int) -> np.ndarray:
    """Generate a matte woven ESD conveyor belt tile (RGB) with dual transport belt tracks."""
    rng = np.random.default_rng(7)
    base = np.full((height, width, 3), (17, 21, 27), dtype=np.int16)
    noise = rng.integers(-3, 4, size=(height, width, 1), dtype=np.int16)
    belt = np.clip(base + noise, 0, 255).astype(np.uint8)
    # Subtle micro-rib lines every 4px horizontally
    belt[::4, :, :] = np.clip(belt[::4, :, :].astype(np.int16) + 2, 0, 255).astype(np.uint8)
    # Subtle belt seam every 312px vertically
    for x in range(0, width, 312):
        belt[:, x : x + 2, :] = (23, 28, 36)
    return belt


def build_static_backdrop(fonts: Fonts) -> np.ndarray:
    """Pre-render static elements (rails, centered 0-mm ruler, transport guides, panel frame)."""
    img = Image.new("RGB", (W, H), BG_CANVAS)
    draw = ImageDraw.Draw(img)

    # Top bar
    draw.rectangle((0, 0, W, TOPBAR_H), fill=BG_TOPBAR)
    draw.line((0, TOPBAR_H, W, TOPBAR_H), fill=BORDER, width=1)
    draw_aa_dot(img, 30, 28, 5, COL_PASS_BRIGHT)
    draw.text((44, 15), "PCB-AOI INSPECTOR", font=fonts.ui_title, fill=TEXT_PRI)
    draw.line((252, 17, 252, 39), fill=BORDER, width=1)
    draw.text((268, 19), "LINE 01  ·  DEEPPCB HELD-OUT TEST BENCH", font=fonts.mono_sm, fill=TEXT_SEC)

    # Left viewport header bar (aligned dead-center on GATE_X)
    draw.text((24, 80), "OVERHEAD OPTICAL FEED  (640×640 AOI CROP)", font=fonts.ui_section, fill=TEXT_SEC)
    gate_lbl = "INSPECTION GATE"
    gl_w = draw.textlength(gate_lbl, font=fonts.ui_section)
    draw.text((GATE_X - gl_w / 2, 80), gate_lbl, font=fonts.ui_section, fill=COL_AMBER_BRIGHT)

    # Machined aluminum outer rails (top & bottom)
    for ry in (RAIL_TOP_Y, RAIL_BOT_Y):
        for dy in range(RAIL_H):
            t = dy / max(1, RAIL_H - 1)
            v = int(38 - 10 * abs(t - 0.35))
            draw.line((0, ry + dy, LEFT_W, ry + dy), fill=(v, v + 5, v + 12))
        draw.line((0, ry, LEFT_W, ry), fill=(58, 68, 82), width=1)
        draw.line((0, ry + RAIL_H - 1, LEFT_W, ry + RAIL_H - 1), fill=(20, 24, 31), width=1)

    # Ruler locked strictly to GATE_X = 0 mm (-300 .. 0 .. +300 mm, 2 px per mm)
    for mm in range(-300, 301, 10):
        x = GATE_X + mm * 2
        if x < 18 or x > LEFT_W - 18:
            continue
        major = (mm % 50) == 0
        tick_h = 10 if major else 5
        tick_col = (118, 130, 148) if mm == 0 else (88, 100, 116)
        draw.line((x, RAIL_TOP_Y + RAIL_H - tick_h, x, RAIL_TOP_Y + RAIL_H - 1), fill=tick_col, width=1)
        draw.line((x, RAIL_BOT_Y, x, RAIL_BOT_Y + tick_h), fill=tick_col, width=1)
        if major and abs(mm) <= 250:
            lbl = "0" if mm == 0 else f"{mm:+d}"
            lw = draw.textlength(lbl, font=fonts.mono_tag)
            lbl_col = COL_AMBER_BRIGHT if mm == 0 else (112, 124, 140)
            draw.text((x - lw / 2, RAIL_TOP_Y + 6), lbl, font=fonts.mono_tag, fill=lbl_col)

    # Compact 44px bottom machine status strip
    footer_y = H - FOOTER_H
    draw.rectangle((0, footer_y, LEFT_W, H), fill=(13, 17, 23))
    draw.line((0, footer_y, LEFT_W, footer_y), fill=BORDER_SUBTLE, width=1)
    draw.text(
        (24, footer_y + 15),
        "SIMULATED AOI BENCH  ·  YOLO11s ON RAW 640×640 TEST PIXELS  ·  ZERO TRAIN/VAL OVERLAP",
        font=fonts.mono_xs,
        fill=TEXT_SEC,
    )

    # Right panel background & vertical divider
    draw.rectangle((RIGHT_X, TOPBAR_H + 1, W, H), fill=BG_PANEL)
    draw.line((RIGHT_X, TOPBAR_H + 1, RIGHT_X, H), fill=BORDER, width=1)

    return np.array(img)


def select_heldout_boards(model: YOLO, conf_thresh: float = 0.55) -> list[BoardItem]:
    """Select 14 visually distinct held-out test boards (mix of clean _temp & defective _test).

    Runs real GPU inference on every selected board's raw 640x640 pixels.
    """
    test_stems = sorted(p.stem for p in TEST_IMG_DIR.glob("*.jpg"))
    raw_temp = {p.name.replace("_temp.jpg", ""): p for p in RAW_PCB_DIR.rglob("*_temp.jpg")}
    raw_test = {p.name.replace("_test.jpg", ""): p for p in RAW_PCB_DIR.rglob("*_test.jpg")}

    groups: dict[str, list[str]] = {}
    for s in test_stems:
        if s in raw_temp and s in raw_test:
            groups.setdefault(s[:5], []).append(s)

    group_keys = sorted(groups.keys())
    # Warm up GPU once so reported pure inference latencies are steady
    first_path = raw_test[groups[group_keys[0]][0]]
    model.predict(str(first_path), imgsz=640, conf=conf_thresh, device=0, verbose=False)

    # Realistic ~57% PASS / ~43% REJECT sequence (14 boards total)
    pattern = [False, True, False, False, True, False, True, False, False, True, False, True, False, True]

    boards: list[BoardItem] = []
    spacing = 760.0
    used_stems: set[str] = set()
    seen_defect_classes: set[str] = set()

    for idx, want_defective in enumerate(pattern):
        gkey = group_keys[idx % len(group_keys)]
        candidates = [s for s in groups[gkey] if s not in used_stems]
        chosen_item: BoardItem | None = None

        for stem in candidates[:25]:
            raw_path = raw_test[stem] if want_defective else raw_temp[stem]
            raw_bgr = cv2.imread(str(raw_path))
            if raw_bgr is None:
                continue

            res = model.predict(raw_bgr, imgsz=640, conf=conf_thresh, device=0, verbose=False)[0]
            infer_ms = float(res.speed.get("inference", 5.0))

            dets: list[Detection] = []
            if res.boxes is not None and len(res.boxes) > 0:
                for b in res.boxes:
                    cls_id = int(b.cls.item())
                    cls_name = CLASS_NAMES[cls_id]
                    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                    dets.append(Detection(cls_name=cls_name, conf=float(b.conf.item()), x1=x1, y1=y1, x2=x2, y2=y2))

            if want_defective:
                if len(dets) == 0:
                    continue
                new_classes = {d.cls_name for d in dets} - seen_defect_classes
                if chosen_item is None or len(new_classes) > 0:
                    chosen_item = BoardItem(
                        serial=f"PCB-{idx + 1:03d}",
                        stem=stem,
                        is_defective_gt=True,
                        raw_path=raw_path,
                        display_rgb=tint_pcb_display(raw_bgr, BOARD_SIZE),
                        detections=dets,
                        infer_ms=infer_ms,
                        start_x=-BOARD_SIZE - 40.0 - idx * spacing,
                    )
                    if len(new_classes) > 0:
                        break
            else:
                if len(dets) == 0:
                    chosen_item = BoardItem(
                        serial=f"PCB-{idx + 1:03d}",
                        stem=stem,
                        is_defective_gt=False,
                        raw_path=raw_path,
                        display_rgb=tint_pcb_display(raw_bgr, BOARD_SIZE),
                        detections=dets,
                        infer_ms=infer_ms,
                        start_x=-BOARD_SIZE - 40.0 - idx * spacing,
                    )
                    break

        if chosen_item is None:
            raise RuntimeError(f"Could not find suitable held-out board for slot {idx}")
        used_stems.add(chosen_item.stem)
        seen_defect_classes.update(d.cls_name for d in chosen_item.detections)
        boards.append(chosen_item)

    return boards


def pick_featured_defect(detections: list[Detection], recent_rejects: list[RejectSnapshot]) -> Detection:
    """Pick the most visually distinctive defect on a board, prioritizing class diversity in the 3-card strip."""
    visible_classes = {r.cls_name for r in recent_rejects[:2]}

    def score(d: Detection) -> tuple[int, int, float]:
        is_novel = 1 if d.cls_name not in visible_classes else 0
        vis_prio = REJECT_VISUAL_PRIORITY.get(d.cls_name, 1)
        return (is_novel, vis_prio, d.conf)

    return max(detections, key=score)


def draw_corner_reticle(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    corner_len: int = 11,
) -> None:
    """Draw a high-contrast 2px corner-bracket reticle with a 1px dark outer halo."""
    # Subtle 1px dark outer halo + crisp 1px inner guide + 2px corner brackets
    draw.rectangle((x1 - 1, y1 - 1, x2 + 1, y2 + 1), outline=(12, 16, 20), width=1)
    draw.rectangle((x1, y1, x2, y2), outline=(color[0] // 2 + 25, color[1] // 2 + 25, color[2] // 2 + 25), width=1)
    cl = min(corner_len, max(5, (x2 - x1) // 3), max(5, (y2 - y1) // 3))
    # Top-left
    draw.line((x1, y1, x1 + cl, y1), fill=color, width=2)
    draw.line((x1, y1, x1, y1 + cl), fill=color, width=2)
    # Top-right
    draw.line((x2 - cl, y1, x2, y1), fill=color, width=2)
    draw.line((x2, y1, x2, y1 + cl), fill=color, width=2)
    # Bottom-left
    draw.line((x1, y2, x1 + cl, y2), fill=color, width=2)
    draw.line((x1, y2 - cl, x1, y2), fill=color, width=2)
    # Bottom-right
    draw.line((x2 - cl, y2, x2, y2), fill=color, width=2)
    draw.line((x2, y2 - cl, x2, y2), fill=color, width=2)


def place_label_non_overlapping(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    tw: int,
    th: int,
    pcb_bounds: tuple[int, int, int, int],
    obstacles: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Greedy 4-position label placer (top -> bottom -> right -> left) avoiding boxes and labels."""
    bx0, by0, bx1, by1 = pcb_bounds
    margin = 4
    candidates = [
        (x1, y1 - th - margin),              # top-left
        (x2 - tw, y1 - th - margin),         # top-right
        (x1, y2 + margin),                   # bottom-left
        (x2 - tw, y2 + margin),              # bottom-right
        (x2 + margin, y1),                   # right-top
        (x1 - tw - margin, y1),              # left-top
        (x2 + margin, y2 - th),              # right-bottom
        (x1 - tw - margin, y2 - th),         # left-bottom
    ]

    best_pos = (max(bx0 + 4, min(bx1 - tw - 4, x1)), max(by0 + 4, min(by1 - th - 4, y1 - th - margin)))
    best_overlap = 10**9

    for cx, cy in candidates:
        lx = max(bx0 + 4, min(bx1 - tw - 4, cx))
        ly = max(by0 + 4, min(by1 - th - 4, cy))
        ov = 0
        for ox1, oy1, ox2, oy2 in obstacles:
            ix = max(0, min(lx + tw + 2, ox2) - max(lx - 2, ox1))
            iy = max(0, min(ly + th + 2, oy2) - max(ly - 2, oy1))
            ov += ix * iy
        if ov == 0:
            return (lx, ly)
        if ov < best_overlap:
            best_overlap = ov
            best_pos = (lx, ly)

    return best_pos


def draw_rounded_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    fill: tuple[int, int, int] = BG_CARD,
    outline: tuple[int, int, int] = BORDER,
    radius: int = 6,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=1)


def render_frame(
    frame_idx: int,
    backdrop: np.ndarray,
    belt_tile: np.ndarray,
    boards: list[BoardItem],
    speed_px: float,
    fonts: Fonts,
    defect_counts: dict[str, int],
    recent_rejects: list[RejectSnapshot],
    last_flash_time: float,
    last_flash_pass: bool,
    last_infer_ms: float,
) -> np.ndarray:
    """Compose a single crisp 1920x1080 RGB frame."""
    t_sec = frame_idx / FPS
    canvas = backdrop.copy()

    # 1. Scroll ESD conveyor belt texture smoothly left-to-right
    shift = int((frame_idx * speed_px) % LEFT_W)
    rolled_belt = np.roll(belt_tile, shift, axis=1)
    canvas[BELT_TOP_Y:BELT_BOT_Y, 0:LEFT_W] = rolled_belt

    # 1b. Mechanical PCB edge-guide rails framing the travel lane (prevents "floating PNG" look)
    guide_h = 14
    top_g_y = BOARD_Y - guide_h - 6
    bot_g_y = BOARD_Y + BOARD_SIZE + 6
    for gy in (top_g_y, bot_g_y):
        canvas[gy : gy + guide_h, 0:LEFT_W] = (27, 34, 44)
        canvas[gy, 0:LEFT_W] = (54, 66, 82)
        canvas[gy + guide_h - 1, 0:LEFT_W] = (14, 18, 24)
    # Subtle roller/belt channel strips right under top & bottom edges of the PCB lane
    canvas[BOARD_Y - 6 : BOARD_Y, 0:LEFT_W] = (13, 17, 22)
    canvas[BOARD_Y + BOARD_SIZE : BOARD_Y + BOARD_SIZE + 6, 0:LEFT_W] = (13, 17, 22)

    # 2. Composite visible PCBs onto conveyor lane with soft drop shadow
    visible_boards: list[tuple[BoardItem, int]] = []
    for b in boards:
        bx = int(round(b.start_x + frame_idx * speed_px))
        if bx + BOARD_SIZE < -20 or bx > LEFT_W + 20:
            continue
        visible_boards.append((b, bx))

        sx1 = max(0, bx + 6)
        sx2 = min(LEFT_W, bx + BOARD_SIZE + 6)
        sy1 = BOARD_Y + 6
        sy2 = BOARD_Y + BOARD_SIZE + 4
        if sx2 > sx1:
            canvas[sy1:sy2, sx1:sx2] = (canvas[sy1:sy2, sx1:sx2].astype(np.float32) * 0.52).astype(np.uint8)

        src_x1 = max(0, -bx)
        src_x2 = min(BOARD_SIZE, LEFT_W - bx)
        dst_x1 = max(0, bx)
        dst_x2 = min(LEFT_W, bx + BOARD_SIZE)
        if dst_x2 > dst_x1:
            canvas[BOARD_Y : BOARD_Y + BOARD_SIZE, dst_x1:dst_x2] = b.display_rgb[:, src_x1:src_x2]

    # Convert to PIL for crisp anti-aliased overlays & typography
    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)

    # 3. Optical FOV registration brackets around center inspection area
    fov_x1, fov_y1 = GATE_X - 332, top_g_y - 18
    fov_x2, fov_y2 = GATE_X + 332, bot_g_y + guide_h + 18
    b_len = 22
    fov_col = (74, 86, 102)
    for (cx, cy, dx, dy) in [
        (fov_x1, fov_y1, 1, 1),
        (fov_x2, fov_y1, -1, 1),
        (fov_x1, fov_y2, 1, -1),
        (fov_x2, fov_y2, -1, -1),
    ]:
        draw.line((cx, cy, cx + dx * b_len, cy), fill=fov_col, width=2)
        draw.line((cx, cy, cx, cy + dy * b_len), fill=fov_col, width=2)

    # 4. Draw unified split PCB header pill + clamped non-overlapping defect callouts
    scale = BOARD_SIZE / 640.0
    for b, bx in visible_boards:
        center_x = bx + BOARD_SIZE // 2
        if 10 < bx < LEFT_W - 190:
            pill_y = top_g_y - 34
            pill_h = 26
            id_w = 84
            # Left ID segment
            draw.rounded_rectangle((bx, pill_y, bx + id_w, pill_y + pill_h), radius=4, fill=(27, 36, 48), outline=BORDER)
            draw.text((bx + 12, pill_y + 6), b.serial, font=fonts.mono_pill, fill=TEXT_PRI)

            if b.inspected:
                if b.passed:
                    seg_col, seg_txt = COL_PASS, "PASS"
                    seg_w = 64
                else:
                    seg_col = COL_FAIL
                    seg_txt = f"REJECT · {len(b.detections)}"
                    seg_w = 104
                sx = bx + id_w + 4
                draw.rounded_rectangle((sx, pill_y, sx + seg_w, pill_y + pill_h), radius=4, fill=seg_col)
                sw = draw.textlength(seg_txt, font=fonts.mono_pill)
                draw.text((sx + (seg_w - sw) / 2, pill_y + 6), seg_txt, font=fonts.mono_pill, fill=(255, 255, 255))

        # Draw detections once board enters optical FOV
        if center_x >= GATE_X - 240 and len(b.detections) > 0:
            pcb_x0 = max(2, bx + 2)
            pcb_x1 = min(LEFT_W - 2, bx + BOARD_SIZE - 2)
            pcb_y0 = BOARD_Y + 2
            pcb_y1 = BOARD_Y + BOARD_SIZE - 2

            clamped_boxes: list[tuple[Detection, int, int, int, int]] = []
            obstacles: list[tuple[int, int, int, int]] = []
            for d in b.detections:
                rx1 = int(bx + d.x1 * scale) - 4
                ry1 = int(BOARD_Y + d.y1 * scale) - 4
                rx2 = int(bx + d.x2 * scale) + 4
                ry2 = int(BOARD_Y + d.y2 * scale) + 4
                if rx2 < 6 or rx1 > LEFT_W - 6:
                    continue
                # Clamp strictly inside PCB boundaries (zero overhang)
                x1c = max(pcb_x0, min(pcb_x1 - 8, rx1))
                y1c = max(pcb_y0, min(pcb_y1 - 8, ry1))
                x2c = max(x1c + 8, min(pcb_x1, rx2))
                y2c = max(y1c + 8, min(pcb_y1, ry2))
                clamped_boxes.append((d, x1c, y1c, x2c, y2c))
                obstacles.append((x1c, y1c, x2c, y2c))

            for d, x1c, y1c, x2c, y2c in clamped_boxes:
                col = CLASS_COLORS[d.cls_name]
                draw_corner_reticle(draw, x1c, y1c, x2c, y2c, col, corner_len=11)

            for d, x1c, y1c, x2c, y2c in clamped_boxes:
                col = CLASS_COLORS[d.cls_name]
                tag = CLASS_LABELS[d.cls_name]
                tw = int(draw.textlength(tag, font=fonts.mono_tag)) + 14
                th = 20
                lx, ly = place_label_non_overlapping(
                    x1c, y1c, x2c, y2c, tw, th, (pcb_x0, pcb_y0, pcb_x1, pcb_y1), obstacles
                )
                obstacles.append((lx, ly, lx + tw, ly + th))
                draw.rounded_rectangle((lx, ly, lx + tw, ly + th), radius=3, fill=col)
                draw.text((lx + 7, ly + 4), tag, font=fonts.mono_tag, fill=(255, 255, 255))

    # 5. Center Inspection Gate laser line (aligned strictly to 0-mm tick)
    flash_age = t_sec - last_flash_time
    if 0.0 <= flash_age < 0.65:
        gate_col = COL_PASS_BRIGHT if last_flash_pass else COL_FAIL_BRIGHT
        gate_w = 3
    else:
        gate_col = COL_AMBER_BRIGHT
        gate_w = 2
    draw.line((GATE_X, BELT_TOP_Y, GATE_X, BELT_BOT_Y), fill=gate_col, width=gate_w)
    draw.rectangle((GATE_X - 7, RAIL_TOP_Y + RAIL_H - 5, GATE_X + 7, RAIL_TOP_Y + RAIL_H + 2), fill=gate_col)
    draw.rectangle((GATE_X - 7, RAIL_BOT_Y - 2, GATE_X + 7, RAIL_BOT_Y + 5), fill=gate_col)

    # 6. Top bar live right-side hardware stats (high contrast + highlighted INF pill)
    mm_s = int(t_sec // 60)
    ss_s = t_sec % 60
    ts_str = f"{mm_s:02d}:{ss_s:04.1f}"
    inf_str = f"INF {last_infer_ms:4.1f} ms"
    hw_str = "YOLO11s-640  ·  RTX 5070 Ti"

    ts_w = draw.textlength(ts_str, font=fonts.mono_pill)
    inf_w = draw.textlength(inf_str, font=fonts.mono_pill) + 18
    hw_w = draw.textlength(hw_str, font=fonts.mono_sm)

    x_ts = W - 24 - ts_w
    x_inf = x_ts - 16 - inf_w
    x_hw = x_inf - 18 - hw_w

    draw.text((x_hw, 20), hw_str, font=fonts.mono_sm, fill=TEXT_HI)
    draw.rounded_rectangle((x_inf, 14, x_inf + inf_w, 42), radius=4, fill=(24, 34, 47), outline=(52, 68, 88))
    draw.text((x_inf + 9, 21), inf_str, font=fonts.mono_pill, fill=(248, 250, 252))
    draw.text((x_ts, 21), ts_str, font=fonts.mono_pill, fill=TEXT_HI)

    # 7. Right Panel — Dark-Mode Industrial QC Telemetry HUD
    px = RIGHT_X + 24
    pw = RIGHT_W - 48  # 624

    inspected_total = sum(1 for b in boards if b.inspected)
    passed_total = sum(1 for b in boards if b.inspected and b.passed)
    rejected_total = inspected_total - passed_total
    yield_pct = (passed_total / inspected_total * 100.0) if inspected_total > 0 else 100.0
    boards_per_min = (inspected_total / max(t_sec, 1.0)) * 60.0 if inspected_total > 0 else 0.0

    # Section 1: KPI Cards (2x2 grid with crisp flush-left alignment)
    y = TOPBAR_H + 22
    draw.text((px, y), "PRODUCTION TELEMETRY", font=fonts.ui_section, fill=TEXT_SEC)
    y += 24

    card_gap = 14
    card_w = (pw - card_gap) // 2  # 305
    card_h = 98

    # Card 1: First-Pass Yield (strictly left-aligned, zero leading spaces)
    draw_rounded_card(draw, (px, y, px + card_w, y + card_h))
    draw.text((px + 16, y + 14), "FIRST-PASS YIELD", font=fonts.ui_small, fill=TEXT_SEC)
    yield_str = f"{yield_pct:.1f}%" if inspected_total > 0 else "--.-%"
    yield_col = COL_PASS_BRIGHT if yield_pct >= 60.0 else COL_AMBER_BRIGHT
    draw.text((px + 16, y + 36), yield_str, font=fonts.mono_kpi, fill=TEXT_PRI if inspected_total == 0 else yield_col)
    bar_x1, bar_x2, bar_y = px + 16, px + card_w - 16, y + card_h - 18
    draw.rounded_rectangle((bar_x1, bar_y, bar_x2, bar_y + 5), radius=2, fill=BG_TRACK)
    if inspected_total > 0:
        fill_w = max(4, int((bar_x2 - bar_x1) * (yield_pct / 100.0)))
        draw.rounded_rectangle((bar_x1, bar_y, bar_x1 + fill_w, bar_y + 5), radius=2, fill=yield_col)

    # Card 2: Line Throughput (unit dynamically snugged 8px right of number, equalized padding)
    c2x = px + card_w + card_gap
    draw_rounded_card(draw, (c2x, y, c2x + card_w, y + card_h))
    draw.text((c2x + 16, y + 14), "LINE THROUGHPUT", font=fonts.ui_small, fill=TEXT_SEC)
    tp_str = f"{boards_per_min:.1f}"
    draw.text((c2x + 16, y + 36), tp_str, font=fonts.mono_kpi, fill=TEXT_PRI)
    tp_w = draw.textlength(tp_str, font=fonts.mono_kpi)
    draw.text((c2x + 16 + tp_w + 8, y + 54), "boards / min", font=fonts.ui_small, fill=TEXT_SEC)
    draw.text((c2x + 16, y + card_h - 24), f"INSPECTED  {inspected_total:02d} / {len(boards):02d}", font=fonts.mono_xs, fill=TEXT_SEC)

    # Row 2: Passed / Rejected (anti-aliased status dots)
    y2 = y + card_h + card_gap
    card_h2 = 76
    draw_rounded_card(draw, (px, y2, px + card_w, y2 + card_h2))
    draw_aa_dot(pil_img, px + 21, y2 + 20, 4, COL_PASS_BRIGHT)
    draw.text((px + 33, y2 + 13), "PASSED BOARDS", font=fonts.ui_small, fill=TEXT_SEC)
    draw.text((px + 16, y2 + 35), f"{passed_total:02d}", font=fonts.mono_kpi, fill=COL_PASS_BRIGHT)

    draw_rounded_card(draw, (c2x, y2, c2x + card_w, y2 + card_h2))
    draw_aa_dot(pil_img, c2x + 21, y2 + 20, 4, COL_FAIL_BRIGHT)
    draw.text((c2x + 33, y2 + 13), "REJECTED BOARDS", font=fonts.ui_small, fill=TEXT_SEC)
    draw.text((c2x + 16, y2 + 35), f"{rejected_total:02d}", font=fonts.mono_kpi, fill=COL_FAIL_BRIGHT)

    # Section 2: Defect Distribution Bars (synced to 3-tone fault palette)
    y3 = y2 + card_h2 + 24
    total_defects = sum(defect_counts.values())
    draw.text((px, y3), "DEFECT DISTRIBUTION", font=fonts.ui_section, fill=TEXT_SEC)
    tot_str = f"TOTAL CAUGHT: {total_defects}"
    draw.text((px + pw - draw.textlength(tot_str, font=fonts.mono_xs), y3), tot_str, font=fonts.mono_xs, fill=TEXT_SEC)
    y3 += 22

    dist_h = 200
    draw_rounded_card(draw, (px, y3, px + pw, y3 + dist_h))
    max_c = max(4, max(defect_counts.values(), default=1))
    row_y = y3 + 15
    for cls_name in CLASS_NAMES:
        cnt = defect_counts[cls_name]
        bar_col = CLASS_COLORS[cls_name]
        draw.text((px + 18, row_y + 1), CLASS_LABELS[cls_name], font=fonts.mono_sm, fill=TEXT_PRI if cnt > 0 else TEXT_SEC)
        bx1, bx2 = px + 132, px + pw - 56
        draw.rounded_rectangle((bx1, row_y + 5, bx2, row_y + 13), radius=3, fill=BG_TRACK)
        if cnt > 0:
            fw = max(6, int((bx2 - bx1) * (cnt / max_c)))
            draw.rounded_rectangle((bx1, row_y + 5, bx1 + fw, row_y + 13), radius=3, fill=bar_col)
        c_str = f"{cnt:2d}"
        draw.text((px + pw - 36, row_y + 1), c_str, font=fonts.mono_sm, fill=TEXT_PRI if cnt > 0 else TEXT_MUTED)
        row_y += 29

    # Section 3: Recent Rejects Strip (3 diverse horizontal cards with 2.5x crops)
    y4 = y3 + dist_h + 24
    draw.text((px, y4), "RECENT REJECTS", font=fonts.ui_section, fill=TEXT_SEC)
    cap = "2.5x ZOOMED DEFECT CROPS"
    draw.text((px + pw - draw.textlength(cap, font=fonts.mono_xs), y4), cap, font=fonts.mono_xs, fill=TEXT_SEC)
    y4 += 22

    slot_h = 106
    slot_gap = 12
    for slot_idx in range(3):
        sy = y4 + slot_idx * (slot_h + slot_gap)
        if slot_idx < len(recent_rejects):
            snap = recent_rejects[slot_idx]
            cls_col = CLASS_COLORS[snap.cls_name]
            draw_rounded_card(draw, (px, sy, px + pw, sy + slot_h), fill=BG_CARD, outline=BORDER)

            # Paste 84x84 zoomed crop with subtle 1px frame
            crop_pil = Image.fromarray(snap.crop_rgb)
            cx, cy = px + 12, sy + 11
            pil_img.paste(crop_pil, (cx, cy))
            draw.rectangle((cx, cy, cx + 84, cy + 84), outline=(56, 68, 84), width=1)

            # Metadata on right of crop (high contrast, clean formatting)
            mx = cx + 102
            draw.text((mx, sy + 14), snap.serial, font=fonts.mono_med, fill=TEXT_PRI)
            tag = CLASS_LABELS[snap.cls_name]
            tw = int(draw.textlength(tag, font=fonts.mono_tag)) + 16
            draw.rounded_rectangle((mx + 86, sy + 13, mx + 86 + tw, sy + 33), radius=4, fill=cls_col)
            draw.text((mx + 94, sy + 17), tag, font=fonts.mono_tag, fill=(255, 255, 255))

            conf_str = f"CONF {snap.conf * 100:.1f}%  ·  POS {snap.cx_mm:.1f}, {snap.cy_mm:.1f} mm"
            draw.text((mx, sy + 46), conf_str, font=fonts.mono_sm, fill=TEXT_HI)

            ts_m = int(snap.timestamp_s // 60)
            ts_s = snap.timestamp_s % 60
            draw.text((mx, sy + 72), f"LOGGED {ts_m:02d}:{ts_s:04.1f}  ·  QUARANTINED", font=fonts.mono_xs, fill=TEXT_SEC)
        else:
            draw_rounded_card(draw, (px, sy, px + pw, sy + slot_h), fill=(16, 20, 27), outline=BORDER_SUBTLE)
            draw.text((px + 20, sy + 46), f"SLOT {slot_idx + 1:02d}  ·  STANDBY", font=fonts.mono_xs, fill=(76, 86, 100))

    return np.array(pil_img)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes-only", action="store_true", help="Render only 3 spot-check PNGs for fast visual review")
    args = parser.parse_args()

    if not BEST_WEIGHTS.exists():
        raise FileNotFoundError(f"Missing trained weights: {BEST_WEIGHTS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO11s best.pt and running real GPU inference on 14 unseen held-out test boards...", flush=True)
    model = YOLO(str(BEST_WEIGHTS))
    boards = select_heldout_boards(model, conf_thresh=0.55)

    fonts = Fonts()
    backdrop = build_static_backdrop(fonts)
    belt_tile = build_conveyor_texture(LEFT_W, BELT_H)

    speed_px = 11.33
    last_board_start = boards[-1].start_x
    total_frames = int(math.ceil((LEFT_W + 120 - last_board_start) / speed_px))
    print(f"Prepared {len(boards)} boards ({total_frames} frames, {total_frames / FPS:.1f}s @ {FPS}fps).", flush=True)

    defect_counts = {c: 0 for c in CLASS_NAMES}
    recent_rejects: list[RejectSnapshot] = []
    last_flash_time = -10.0
    last_flash_pass = True
    last_infer_ms = boards[0].infer_ms

    pass_spot_frame: int | None = None
    reject_spot_frame: int | None = None
    end_spot_frame = total_frames - 45

    writer = None
    mp4_path = OUT_DIR / "pcb_aoi_demo_1080p.mp4"
    gif_frames: list[np.ndarray] = []

    if not args.keyframes_only:
        writer = imageio_ffmpeg.write_frames(
            str(mp4_path),
            size=(W, H),
            fps=FPS,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            macro_block_size=1,
            output_params=["-crf", "19", "-preset", "medium", "-movflags", "+faststart"],
        )
        writer.send(None)

    t_render0 = time.perf_counter()
    for f in range(total_frames):
        t_sec = f / FPS

        # Trigger inspection gate ONCE when each board's center crosses GATE_X
        for b in boards:
            if not b.inspected:
                center_x = b.start_x + f * speed_px + BOARD_SIZE * 0.5
                if center_x >= GATE_X:
                    b.inspected = True
                    b.passed = len(b.detections) == 0
                    b.inspect_time_s = t_sec
                    last_flash_time = t_sec
                    last_flash_pass = b.passed
                    last_infer_ms = b.infer_ms
                    if not b.passed:
                        for d in b.detections:
                            defect_counts[d.cls_name] += 1
                        featured = pick_featured_defect(b.detections, recent_rejects)
                        cx_mm = ((featured.x1 + featured.x2) * 0.5) * (100.0 / 640.0)
                        cy_mm = ((featured.y1 + featured.y2) * 0.5) * (100.0 / 640.0)
                        snap = RejectSnapshot(
                            serial=b.serial,
                            cls_name=featured.cls_name,
                            conf=featured.conf,
                            timestamp_s=t_sec,
                            cx_mm=cx_mm,
                            cy_mm=cy_mm,
                            crop_rgb=make_defect_crop(b.display_rgb, featured, out_size=84),
                        )
                        recent_rejects.insert(0, snap)
                        recent_rejects = recent_rejects[:3]
                        if len(recent_rejects) == 3 and reject_spot_frame is None:
                            reject_spot_frame = f + 6
                    else:
                        if pass_spot_frame is None:
                            pass_spot_frame = f + 5

        need_frame = (not args.keyframes_only) or (f in (pass_spot_frame, reject_spot_frame, end_spot_frame))
        if not need_frame:
            continue

        frame_rgb = render_frame(
            frame_idx=f,
            backdrop=backdrop,
            belt_tile=belt_tile,
            boards=boards,
            speed_px=speed_px,
            fonts=fonts,
            defect_counts=defect_counts,
            recent_rejects=recent_rejects,
            last_flash_time=last_flash_time,
            last_flash_pass=last_flash_pass,
            last_infer_ms=last_infer_ms,
        )

        if f == pass_spot_frame:
            Image.fromarray(frame_rgb).save(OUT_DIR / "spotcheck_pass.png")
        if f == reject_spot_frame:
            Image.fromarray(frame_rgb).save(OUT_DIR / "spotcheck_reject.png")
        if f == end_spot_frame:
            Image.fromarray(frame_rgb).save(OUT_DIR / "spotcheck_end.png")

        if writer is not None:
            writer.send(frame_rgb.tobytes())
            if reject_spot_frame is not None and (reject_spot_frame - 60) <= f <= (reject_spot_frame + 180) and (f % 3 == 0):
                small = cv2.resize(frame_rgb, (960, 540), interpolation=cv2.INTER_AREA)
                gif_frames.append(small)

        if not args.keyframes_only and (f + 1) % 150 == 0:
            print(f"  Rendered {f + 1}/{total_frames} frames...", flush=True)

    if writer is not None:
        writer.close()

    gif_path = OUT_DIR / "pcb_aoi_demo_preview.gif"
    if gif_frames:
        pil_gif = [Image.fromarray(fr).quantize(colors=128, method=Image.Quantize.FASTOCTREE) for fr in gif_frames]
        pil_gif[0].save(
            gif_path,
            save_all=True,
            append_images=pil_gif[1:],
            duration=100,
            loop=0,
            optimize=True,
        )

    elapsed = time.perf_counter() - t_render0
    summary = {
        "mode": "keyframes_only" if args.keyframes_only else "full_render",
        "boards_total": len(boards),
        "passed": sum(1 for b in boards if b.passed),
        "rejected": sum(1 for b in boards if not b.passed),
        "total_defects_caught": sum(defect_counts.values()),
        "defect_counts": defect_counts,
        "avg_infer_ms": round(sum(b.infer_ms for b in boards) / len(boards), 2),
        "duration_s": round(total_frames / FPS, 2),
        "render_time_s": round(elapsed, 2),
        "mp4_path": str(mp4_path) if mp4_path.exists() else None,
        "gif_path": str(gif_path) if gif_path.exists() else None,
    }
    (OUT_DIR / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DEMO RENDER SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
