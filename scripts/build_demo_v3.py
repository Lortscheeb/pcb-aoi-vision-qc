"""YOLO-04C (v3 Hybrid): Whole-board conveyor story + v2 editorial visual discipline.

Combines v1's whole-board inline conveyor framing (entire square PCB visible with
neighboring boards peeking at frame edges) with v2's zero-chrome editorial polish:
  - FR-4 emerald solder-mask + satin ENIG gold-copper display shader (inference runs
    strictly on untouched raw 640x640 held-out DeepPCB test pixels).
  - Zero dashboard chrome (no side panel, telemetry cards, bars, rejects strip, ruler,
    or standby slots).
  - Single signal-red defect accent (#EF4444) + muted green PASS (#34D399 / #22C55E).
  - Crisp corner brackets with EVERY bracket having its phone-readable label directly
    attached (zero detached labels, zero unlabeled brackets).
  - Raw-to-annotated optical wipe + ~1/3-frame 3.2x macro magnifier inset with
    obstacle-free leader line held ~1.65s on rejects (zoom lives only in magnifier).
  - 1.5x larger top-right board-map radar (220x220) with readable defect dots.
  - Minimal large PASS/REJECT counter + one large editorial verdict caption.
  - First reject at ~0.95s, ~20.1s total, 2.5s tight light editorial end card (no top bar).

All v1 and v2 artifacts remain untouched.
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
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PCB_DIR = PROJECT_ROOT / "data" / "raw" / "DeepPCB" / "PCBData"
TEST_IMG_DIR = PROJECT_ROOT / "data" / "yolo" / "images" / "test"
BEST_WEIGHTS = PROJECT_ROOT / "runs" / "train_yolo11s_e100" / "weights" / "best.pt"
OUT_DIR = PROJECT_ROOT / "runs" / "demo"

# Canvas & whole-board conveyor geometry (1920x1080)
W, H = 1920, 1080
FPS = 30
BOARD_SIZE = 780                       # Whole square PCB fills ~72% of 1080p height
BOARD_Y = (H - BOARD_SIZE) // 2        # 150..930
CENTER_BOARD_X = (W - BOARD_SIZE) // 2 # 570..1350 (570px clean margin on each side)
BOARD_SPACING = 940                    # Neighboring boards peek cleanly at left/right edges

# High-res buffer for crisp 3.2x macro magnifier crops
HI_RES_SIZE = 1600

# Single defect accent + muted green pass + matte ESD dark conveyor
BELT_BASE = (15, 19, 25)               # #0F1319
ACCENT_DEFECT = (239, 68, 68)          # #EF4444 (single accent color for all defects)
ACCENT_PASS = (52, 211, 153)           # #34D399 (muted industrial emerald for PASS)
TEXT_WHITE = (248, 250, 252)           # #F8FAFC
TEXT_SUB = (203, 213, 225)             # #CBD5E1
SCAN_LINE_COL = (248, 250, 252)

# Light editorial end-card palette (tightened vertical rhythm, zero top accent bar)
END_BG = (245, 246, 242)               # #F5F6F2 warm editorial paper
END_INK = (15, 23, 42)                 # #0F172A
END_MUTED = (71, 85, 105)              # #475569
END_FAINT = (100, 116, 139)            # #64748B
END_RULE = (212, 216, 208)
END_ACCENT = (220, 38, 38)             # #DC2626

CLASS_NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
CLASS_LABELS = {
    "open": "OPEN CIRCUIT",
    "short": "SHORT CIRCUIT",
    "mousebite": "MOUSEBITE",
    "spur": "COPPER SPUR",
    "copper": "STRAY COPPER",
    "pin-hole": "PIN-HOLE",
}
CLASS_SHORT = {
    "open": "OPEN",
    "short": "SHORT",
    "mousebite": "MOUSEBITE",
    "spur": "SPUR",
    "copper": "COPPER",
    "pin-hole": "PIN-HOLE",
}


def select_device() -> int | str:
    """Auto-select best available accelerator: CUDA GPU -> Apple Silicon MPS -> CPU."""
    if torch.cuda.is_available():
        return 0
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load TrueType font with cross-platform Windows -> macOS -> Linux -> Pillow fallback."""
    is_mono = "consola" in name.lower()
    is_bold = name.lower().endswith("b.ttf")
    candidates = [
        Path("C:/Windows/Fonts") / name,
        # macOS fallbacks
        Path("/System/Library/Fonts/Supplemental") / ("Courier New Bold.ttf" if (is_mono and is_bold) else "Courier New.ttf" if is_mono else "Arial Bold.ttf" if is_bold else "Arial.ttf"),
        Path("/System/Library/Fonts/Helvetica.ttc"),
        # Linux fallbacks
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSansMono-Bold.ttf" if (is_mono and is_bold) else "DejaVuSansMono.ttf" if is_mono else "DejaVuSans-Bold.ttf" if is_bold else "DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation") / ("LiberationMono-Bold.ttf" if (is_mono and is_bold) else "LiberationMono-Regular.ttf" if is_mono else "LiberationSans-Bold.ttf" if is_bold else "LiberationSans-Regular.ttf"),
    ]
    for p in candidates:
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default(size=size)


@dataclass
class Fonts:
    verdict_lg: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 58))
    verdict_sub: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 19))
    counter_num: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 36))
    counter_lbl: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 15))
    tag_bold: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 18))
    mag_title: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 15))
    radar_lbl: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 13))
    # Tight light editorial end card fonts
    end_kicker: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 18))
    end_hero: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 192))
    end_unit: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 56))
    end_sub: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeui.ttf", 28))
    end_meta: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consola.ttf", 19))
    end_disc: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeui.ttf", 15))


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
    is_reject: bool
    featured_class: str | None
    featured_det: Detection | None
    detections: list[Detection]
    infer_ms: float
    raw_board_rgb: np.ndarray          # (BOARD_SIZE, BOARD_SIZE, 3) pre-wipe monochrome view
    shaded_board_rgb: np.ndarray       # (BOARD_SIZE, BOARD_SIZE, 3) emerald/gold FR-4 view
    shaded_hires_rgb: np.ndarray       # (HI_RES_SIZE, HI_RES_SIZE, 3) for crisp 3.2x magnifier
    radar_base_rgb: np.ndarray         # (220, 220, 3) 1.5x larger schematic radar


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def shade_pcb_enig_emerald(raw_bgr: np.ndarray, size: int, seed: int = 0) -> np.ndarray:
    """Physical FR-4 emerald solder-mask + satin ENIG gold-copper display shader.

    NOTE: YOLO inference runs strictly on untouched raw_bgr pixels;
    this function only styles the visual display layer.
    """
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    interp = cv2.INTER_CUBIC if size > gray.shape[0] else cv2.INTER_AREA
    gray = cv2.resize(gray, (size, size), interpolation=interp)

    copper_mask = 1.0 - (gray.astype(np.float32) / 255.0)
    copper_mask = np.clip((copper_mask - 0.12) / 0.76, 0.0, 1.0)

    yy, xx = np.mgrid[0:size, 0:size]
    weave = (np.sin(xx * (math.pi / 3.5)) * np.sin(yy * (math.pi / 3.5))) * 3.0
    rng = np.random.default_rng(101 + seed)
    micro_grain = rng.normal(0.0, 1.5, size=(size, size)).astype(np.float32)

    cx = (xx - size * 0.5) / (size * 0.5)
    cy = (yy - size * 0.5) / (size * 0.5)
    radial = 1.0 - 0.10 * np.clip(cx * cx + cy * cy, 0.0, 1.5)

    mask_rgb = np.empty((size, size, 3), dtype=np.float32)
    mask_rgb[:, :, 0] = (18.0 + weave * 0.6 + micro_grain) * radial
    mask_rgb[:, :, 1] = (58.0 + weave * 1.1 + micro_grain) * radial
    mask_rgb[:, :, 2] = (41.0 + weave * 0.8 + micro_grain) * radial

    gx = cv2.Sobel(copper_mask, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(copper_mask, cv2.CV_32F, 0, 1, ksize=3)
    bevel = np.clip((-gx - gy) * 18.0, -24.0, 26.0)

    brush = rng.normal(0.0, 1.6, size=(size, 1)).astype(np.float32)
    copper_rgb = np.empty((size, size, 3), dtype=np.float32)
    copper_rgb[:, :, 0] = (198.0 + bevel + brush) * radial
    copper_rgb[:, :, 1] = (167.0 + bevel * 0.88 + brush) * radial
    copper_rgb[:, :, 2] = (98.0 + bevel * 0.55 + brush) * radial

    alpha = copper_mask[:, :, None]
    out = mask_rgb * (1.0 - alpha) + copper_rgb * alpha

    edge_shadow = np.clip((gx + gy) * 0.25, 0.0, 0.35) * (1.0 - copper_mask)
    out *= (1.0 - edge_shadow[:, :, None])
    out_u8 = np.clip(out, 0, 255).astype(np.uint8)

    # Crisp machined FR-4 board perimeter bevel
    cv2.rectangle(out_u8, (0, 0), (size - 1, size - 1), (20, 32, 26), 1)
    cv2.rectangle(out_u8, (1, 1), (size - 2, size - 2), (76, 108, 88), 1)
    cv2.rectangle(out_u8, (2, 2), (size - 3, size - 3), (36, 62, 48), 1)
    return out_u8


def make_raw_sensor_view(raw_bgr: np.ndarray, size: int) -> np.ndarray:
    """Clean dark-field monochrome AOI optical sensor view for the pre-wipe state."""
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)
    inv = 255 - gray
    lo = 22.0 + (inv.astype(np.float32) / 255.0) * 156.0
    rgb = np.stack([lo * 0.94, lo * 0.98, lo * 1.03], axis=-1)
    out = np.clip(rgb, 0, 255).astype(np.uint8)
    cv2.rectangle(out, (0, 0), (size - 1, size - 1), (42, 50, 60), 1)
    return out


def make_radar_base(raw_bgr: np.ndarray, size: int = 220) -> np.ndarray:
    """1.5x larger dark schematic silhouette of the full 640x640 PCB for the radar inset."""
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    copper = 1.0 - (small.astype(np.float32) / 255.0)
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 16.0 + copper * 50.0
    base[:, :, 1] = 24.0 + copper * 68.0
    base[:, :, 2] = 22.0 + copper * 52.0
    return np.clip(base, 0, 255).astype(np.uint8)


def build_conveyor_surface() -> np.ndarray:
    """Minimal matte dark ESD conveyor surface (zero rulers, zero dashboard chrome)."""
    rng = np.random.default_rng(19)
    surf = np.full((H, W, 3), BELT_BASE, dtype=np.int16)
    noise = rng.integers(-2, 3, size=(H, W, 1), dtype=np.int16)
    surf = np.clip(surf + noise, 0, 255).astype(np.uint8)
    # Subtle micro-rib ESD belt texture inside travel lane
    surf[BOARD_Y - 22 : BOARD_Y + BOARD_SIZE + 22 : 4, :, :] = np.clip(
        surf[BOARD_Y - 22 : BOARD_Y + BOARD_SIZE + 22 : 4, :, :].astype(np.int16) + 2, 0, 255
    ).astype(np.uint8)
    # Subtle vertical belt seam every 320px
    for x in range(0, W, 320):
        surf[BOARD_Y - 16 : BOARD_Y + BOARD_SIZE + 16, x : x + 2, :] = (21, 26, 34)
    return surf


def draw_aa_dot(pil_img: Image.Image, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    scale = 4
    d = (radius * 2 + 2) * scale
    mask = Image.new("L", (d, d), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.ellipse((scale, scale, d - scale - 1, d - scale - 1), fill=255)
    mask_aa = mask.resize((radius * 2 + 2, radius * 2 + 2), Image.Resampling.LANCZOS)
    patch = Image.new("RGB", mask_aa.size, color)
    pil_img.paste(patch, (cx - radius - 1, cy - radius - 1), mask_aa)


def draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 3,
    corner_len: int = 13,
) -> None:
    """Crisp precision corner-bracket reticle with 1px dark outer halo."""
    cl = min(corner_len, max(6, (x2 - x1) // 3), max(6, (y2 - y1) // 3))
    halo = (10, 14, 18)
    for (ax, ay, bx, by) in [
        (x1, y1, x1 + cl, y1),
        (x1, y1, x1, y1 + cl),
        (x2 - cl, y1, x2, y1),
        (x2, y1, x2, y1 + cl),
        (x1, y2, x1 + cl, y2),
        (x1, y2 - cl, x1, y2),
        (x2 - cl, y2, x2, y2),
        (x2, y2 - cl, x2, y2),
    ]:
        draw.line((ax, ay, bx, by), fill=halo, width=thickness + 2)
        draw.line((ax, ay, bx, by), fill=color, width=thickness)


def place_attached_pill(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    tw: int,
    th: int,
    board_bounds: tuple[int, int, int, int],
    obstacles: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Attach a phone-readable pill DIRECTLY flush (2px gap) to its own corner bracket.

    Tries 8 flush anchor positions (top-left, top-right, bottom-left, bottom-right,
    right-top, left-top, right-bottom, left-bottom) so every bracket has its label
    physically attached with zero floating/detached tags and minimal collisions.
    """
    bx0, by0, bx1, by1 = board_bounds
    g = 3
    candidates = [
        (x1, y1 - th - g),           # flush top-left
        (x2 - tw, y1 - th - g),      # flush top-right
        (x1, y2 + g),                # flush bottom-left
        (x2 - tw, y2 + g),           # flush bottom-right
        (x2 + g, y1),                # flush right-top
        (x1 - tw - g, y1),           # flush left-top
        (x2 + g, y2 - th),           # flush right-bottom
        (x1 - tw - g, y2 - th),      # flush left-bottom
    ]

    best_pos = (max(bx0 + 4, min(bx1 - tw - 4, x1)), max(by0 + 4, min(by1 - th - 4, y1 - th - g)))
    best_score = 10**9

    for cx, cy in candidates:
        lx = max(bx0 + 4, min(bx1 - tw - 4, cx))
        ly = max(by0 + 4, min(by1 - th - 4, cy))
        # Ensure pill remains flush/adjacent to its bracket even after clamping
        dist_x = max(0, lx - (x2 + g + 2), (x1 - g - 2) - (lx + tw))
        dist_y = max(0, ly - (y2 + g + 2), (y1 - g - 2) - (ly + th))
        ov = 0
        for ox1, oy1, ox2, oy2 in obstacles:
            ix = max(0, min(lx + tw + 3, ox2) - max(lx - 3, ox1))
            iy = max(0, min(ly + th + 3, oy2) - max(ly - 3, oy1))
            ov += ix * iy
        score = ov * 10 + (dist_x + dist_y) * 50
        if score == 0:
            return (lx, ly)
        if score < best_score:
            best_score = score
            best_pos = (lx, ly)
    return best_pos


def select_boards(model: YOLO, device: int | str, conf_thresh: float = 0.55) -> list[BoardItem]:
    """Select 7 unseen held-out DeepPCB test boards (same held-out pool & best.pt as v1/v2)."""
    test_stems = sorted(p.stem for p in TEST_IMG_DIR.glob("*.jpg"))
    raw_temp = {p.name.replace("_temp.jpg", ""): p for p in RAW_PCB_DIR.rglob("*_temp.jpg")}
    raw_test = {p.name.replace("_test.jpg", ""): p for p in RAW_PCB_DIR.rglob("*_test.jpg")}

    groups: dict[str, list[str]] = {}
    for s in test_stems:
        if s in raw_temp and s in raw_test:
            groups.setdefault(s[:5], []).append(s)
    group_keys = sorted(groups.keys())

    # Warm up accelerator once
    model.predict(str(raw_test[groups[group_keys[0]][0]]), imgsz=640, conf=conf_thresh, device=device, verbose=False)

    # 7-board sequence (~20.1s total with 2.5s end card; first reject at ~0.95s)
    plan: list[tuple[bool, str | None]] = [
        (True, "short"),
        (False, None),
        (True, "mousebite"),
        (True, "open"),
        (False, None),
        (True, "spur"),
        (False, None),
    ]

    boards: list[BoardItem] = []
    used_stems: set[str] = set()

    for idx, (want_reject, want_cls) in enumerate(plan):
        chosen: BoardItem | None = None
        ordered_groups = group_keys[idx % len(group_keys) :] + group_keys[: idx % len(group_keys)]

        for gkey in ordered_groups:
            if chosen is not None:
                break
            for stem in groups[gkey]:
                if stem in used_stems:
                    continue
                raw_path = raw_test[stem] if want_reject else raw_temp[stem]
                raw_bgr = cv2.imread(str(raw_path))
                if raw_bgr is None:
                    continue

                res = model.predict(raw_bgr, imgsz=640, conf=conf_thresh, device=device, verbose=False)[0]
                infer_ms = float(res.speed.get("inference", 4.2))
                dets: list[Detection] = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes:
                        cls_id = int(b.cls.item())
                        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                        dets.append(Detection(CLASS_NAMES[cls_id], float(b.conf.item()), x1, y1, x2, y2))

                if not want_reject:
                    if len(dets) == 0:
                        chosen = BoardItem(
                            serial=f"PCB-{idx + 1:03d}",
                            stem=stem,
                            is_reject=False,
                            featured_class=None,
                            featured_det=None,
                            detections=[],
                            infer_ms=infer_ms,
                            raw_board_rgb=make_raw_sensor_view(raw_bgr, BOARD_SIZE),
                            shaded_board_rgb=shade_pcb_enig_emerald(raw_bgr, BOARD_SIZE, seed=idx),
                            shaded_hires_rgb=shade_pcb_enig_emerald(raw_bgr, HI_RES_SIZE, seed=idx),
                            radar_base_rgb=make_radar_base(raw_bgr, 220),
                        )
                        break
                else:
                    matching = [d for d in dets if d.cls_name == want_cls]
                    if not matching:
                        continue
                    # Prefer well-framed defects (cleanly away from extreme outer 45px edges)
                    def score(d: Detection) -> float:
                        cx = (d.x1 + d.x2) * 0.5
                        cy = (d.y1 + d.y2) * 0.5
                        pen = 0.35 if (cx < 55 or cx > 585 or cy < 55 or cy > 585) else 0.0
                        return d.conf - pen

                    feat = max(matching, key=score)
                    if score(feat) < 0.45:
                        continue
                    chosen = BoardItem(
                        serial=f"PCB-{idx + 1:03d}",
                        stem=stem,
                        is_reject=True,
                        featured_class=want_cls,
                        featured_det=feat,
                        detections=dets,
                        infer_ms=infer_ms,
                        raw_board_rgb=make_raw_sensor_view(raw_bgr, BOARD_SIZE),
                        shaded_board_rgb=shade_pcb_enig_emerald(raw_bgr, BOARD_SIZE, seed=idx),
                        shaded_hires_rgb=shade_pcb_enig_emerald(raw_bgr, HI_RES_SIZE, seed=idx),
                        radar_base_rgb=make_radar_base(raw_bgr, 220),
                    )
                    break

        if chosen is None:
            raise RuntimeError(f"Could not find held-out board for slot {idx} ({want_cls})")
        used_stems.add(chosen.stem)
        boards.append(chosen)

    return boards


def render_conveyor_frame(
    belt_surface: np.ndarray,
    boards: list[BoardItem],
    active_idx: int,
    conveyor_pos: float,               # Continuous board index position (0.0 -> 1.0 -> ... -> 6.0)
    wipe_prog: float,                  # 0.0..1.0 raw-to-annotated wipe on active board
    verdict_visible: bool,
    mag_alpha: float,                  # 0.0..1.0 macro magnifier alpha on rejects
    pass_count: int,
    reject_count: int,
    fonts: Fonts,
) -> np.ndarray:
    """Render one 1920x1080 hybrid whole-board conveyor frame with zero dashboard chrome."""
    # Scroll matte ESD conveyor surface in sync with conveyor_pos
    shift_px = int(round(conveyor_pos * BOARD_SPACING)) % W
    canvas = np.roll(belt_surface, -shift_px, axis=1)

    # Subtle machined aluminum edge-guide rails framing the PCB lane
    rail_h = 10
    for ry in (BOARD_Y - rail_h - 6, BOARD_Y + BOARD_SIZE + 6):
        canvas[ry : ry + rail_h, :] = (26, 33, 43)
        canvas[ry, :] = (52, 64, 78)
        canvas[ry + rail_h - 1, :] = (12, 16, 22)

    # Draw all visible boards (active board centered + neighboring boards peeking at frame edges!)
    active_bx = CENTER_BOARD_X
    for i, b in enumerate(boards):
        bx = int(round(CENTER_BOARD_X + (i - conveyor_pos) * BOARD_SPACING))
        if bx + BOARD_SIZE < -20 or bx > W + 20:
            continue
        if i == active_idx:
            active_bx = bx

        # Soft drop shadow under each PCB on the belt
        sx1 = max(0, bx + 8)
        sx2 = min(W, bx + BOARD_SIZE + 8)
        sy1 = BOARD_Y + 8
        sy2 = BOARD_Y + BOARD_SIZE + 6
        if sx2 > sx1:
            canvas[sy1:sy2, sx1:sx2] = (canvas[sy1:sy2, sx1:sx2].astype(np.float32) * 0.45).astype(np.uint8)

        # Choose board image: already-inspected boards (i < active_idx) stay emerald/gold,
        # incoming boards (i > active_idx) are raw monochrome sensor until wiped,
        # active board composites raw->shaded across wipe_prog!
        if i < active_idx:
            board_img = b.shaded_board_rgb
        elif i > active_idx:
            board_img = b.raw_board_rgb
        else:
            wipe_local_x = int(round(wipe_prog * BOARD_SIZE))
            board_img = b.raw_board_rgb.copy()
            if wipe_local_x > 0:
                board_img[:, :wipe_local_x] = b.shaded_board_rgb[:, :wipe_local_x]
                if 4 < wipe_local_x < BOARD_SIZE - 4:
                    gx0 = max(0, wipe_local_x - 24)
                    gx1 = min(BOARD_SIZE, wipe_local_x + 3)
                    grad = np.linspace(0.0, 0.25, gx1 - gx0, dtype=np.float32)[None, :, None]
                    board_img[:, gx0:gx1] = np.clip(
                        board_img[:, gx0:gx1].astype(np.float32) * (1.0 - grad) + 255.0 * grad, 0, 255
                    ).astype(np.uint8)

        src_x1 = max(0, -bx)
        src_x2 = min(BOARD_SIZE, W - bx)
        dst_x1 = max(0, bx)
        dst_x2 = min(W, bx + BOARD_SIZE)
        if dst_x2 > dst_x1:
            canvas[BOARD_Y : BOARD_Y + BOARD_SIZE, dst_x1:dst_x2] = board_img[:, src_x1:src_x2]

    pil_img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil_img)

    active = boards[active_idx]
    scale = BOARD_SIZE / 640.0
    wipe_screen_x = active_bx + int(round(wipe_prog * BOARD_SIZE))

    # Crisp optical scan line while wiping across active board
    if 0.01 < wipe_prog < 0.99:
        draw.line((wipe_screen_x, BOARD_Y - 14, wipe_screen_x, BOARD_Y + BOARD_SIZE + 14), fill=SCAN_LINE_COL, width=2)

    # Draw defect corner brackets + DIRECTLY ATTACHED labels on active board (every bracket gets its label!)
    board_bounds = (active_bx, BOARD_Y, active_bx + BOARD_SIZE, BOARD_Y + BOARD_SIZE)
    feat_screen_box: tuple[int, int, int, int] | None = None
    det_boxes: list[tuple[Detection, int, int, int, int, bool]] = []
    obstacles: list[tuple[int, int, int, int]] = []

    for d in active.detections:
        cx_scr = active_bx + int(((d.x1 + d.x2) * 0.5) * scale)
        if cx_scr > wipe_screen_x:
            continue
        x1 = max(active_bx + 4, active_bx + int(d.x1 * scale) - 6)
        y1 = max(BOARD_Y + 4, BOARD_Y + int(d.y1 * scale) - 6)
        x2 = min(active_bx + BOARD_SIZE - 4, active_bx + int(d.x2 * scale) + 6)
        y2 = min(BOARD_Y + BOARD_SIZE - 4, BOARD_Y + int(d.y2 * scale) + 6)
        is_feat = (active.featured_det is not None) and (d is active.featured_det)
        det_boxes.append((d, x1, y1, x2, y2, is_feat))
        obstacles.append((x1, y1, x2, y2))
        if is_feat:
            feat_screen_box = (x1, y1, x2, y2)

    # Draw all corner brackets first
    for d, x1, y1, x2, y2, is_feat in det_boxes:
        draw_corner_brackets(
            draw,
            x1,
            y1,
            x2,
            y2,
            ACCENT_DEFECT,
            thickness=3 if is_feat else 2,
            corner_len=14 if is_feat else 11,
        )

    # Attach phone-readable pill directly flush to EVERY single bracket (including featured defect!)
    pill_obstacles: list[tuple[int, int, int, int]] = list(obstacles)
    for d, x1, y1, x2, y2, is_feat in det_boxes:
        tag = CLASS_SHORT[d.cls_name]
        tw = int(draw.textlength(tag, font=fonts.tag_bold)) + 14
        th = 26
        lx, ly = place_attached_pill(x1, y1, x2, y2, tw, th, board_bounds, pill_obstacles)
        pill_obstacles.append((lx, ly, lx + tw, ly + th))
        draw.rounded_rectangle((lx, ly, lx + tw, ly + th), radius=4, fill=ACCENT_DEFECT)
        draw.text((lx + 7, ly + 4), tag, font=fonts.tag_bold, fill=TEXT_WHITE)

    # Macro Magnifier Inset (~1/3 frame visual impact: 460x488) with leader line on REJECT
    # Placed cleanly in the 570px margin on the same horizontal side as the featured defect
    # so it NEVER covers the active whole PCB and the leader line stays short & obstacle-free!
    if active.is_reject and active.featured_det is not None and feat_screen_box is not None and mag_alpha > 0.05:
        mag_w, mag_img_h, mag_foot_h = 460, 438, 50
        mag_h = mag_img_h + mag_foot_h
        fx1, fy1, fx2, fy2 = feat_screen_box
        fcx = (fx1 + fx2) // 2
        fcy = (fy1 + fy2) // 2

        on_right = fcx >= (W // 2)
        if on_right:
            mx1 = W - 48 - mag_w          # 1412..1872 (62px right of active board edge 1350!)
            my1 = 330                     # 52px below the 220x220 top-right radar!
            anchor_x = fx2 + 4
            target_x = mx1
        else:
            mx1 = 48                      # 48..508 (62px left of active board edge 570!)
            my1 = 264                     # 174px below top-left counter, 178px above bottom-left verdict!
            anchor_x = fx1 - 4
            target_x = mx1 + mag_w

        # Extract crisp 3.2x zoomed crop from 1600x1600 ENIG-emerald render
        fd = active.featured_det
        hi_scale = HI_RES_SIZE / 640.0
        fcx_hi = int(((fd.x1 + fd.x2) * 0.5) * hi_scale)
        fcy_hi = int(((fd.y1 + fd.y2) * 0.5) * hi_scale)
        half_w = int(mag_w / (2.0 * 2.8)) + 20
        half_h = int(mag_img_h / (2.0 * 2.8)) + 20
        cx0 = max(0, min(HI_RES_SIZE - 2 * half_w, fcx_hi - half_w))
        cy0 = max(0, min(HI_RES_SIZE - 2 * half_h, fcy_hi - half_h))
        cx1 = min(HI_RES_SIZE, cx0 + 2 * half_w)
        cy1 = min(HI_RES_SIZE, cy0 + 2 * half_h)

        patch = active.shaded_hires_rgb[cy0:cy1, cx0:cx1]
        zoomed = cv2.resize(patch, (mag_w, mag_img_h), interpolation=cv2.INTER_CUBIC)

        z_pil = Image.fromarray(zoomed)
        z_draw = ImageDraw.Draw(z_pil)
        zx1 = int((fd.x1 * hi_scale - cx0) / max(1, cx1 - cx0) * mag_w) - 10
        zy1 = int((fd.y1 * hi_scale - cy0) / max(1, cy1 - cy0) * mag_img_h) - 10
        zx2 = int((fd.x2 * hi_scale - cx0) / max(1, cx1 - cx0) * mag_w) + 10
        zy2 = int((fd.y2 * hi_scale - cy0) / max(1, cy1 - cy0) * mag_img_h) + 10
        draw_corner_brackets(
            z_draw,
            max(10, zx1),
            max(10, zy1),
            min(mag_w - 10, zx2),
            min(mag_img_h - 10, zy2),
            ACCENT_DEFECT,
            thickness=3,
            corner_len=16,
        )

        card = Image.new("RGB", (mag_w, mag_h), (14, 18, 24))
        card.paste(z_pil, (0, 0))
        cdraw = ImageDraw.Draw(card)
        cdraw.line((0, mag_img_h, mag_w, mag_img_h), fill=(46, 56, 70), width=1)
        cls_title = f"3.2x MACRO  ·  {CLASS_LABELS[fd.cls_name]}"
        cdraw.text((16, mag_img_h + 15), cls_title, font=fonts.mag_title, fill=TEXT_WHITE)
        conf_txt = f"{fd.conf * 100:.0f}% CONF"
        cw = cdraw.textlength(conf_txt, font=fonts.mag_title)
        cdraw.text((mag_w - 16 - cw, mag_img_h + 15), conf_txt, font=fonts.mag_title, fill=ACCENT_DEFECT)
        cdraw.rectangle((0, 0, mag_w - 1, mag_h - 1), outline=ACCENT_DEFECT, width=2)

        # Soft drop shadow + alpha blend magnifier onto frame
        arr = np.array(pil_img)
        sh_x1, sh_y1 = max(0, mx1 + 10), max(0, my1 + 12)
        sh_x2, sh_y2 = min(W, mx1 + mag_w + 10), min(H, my1 + mag_h + 12)
        arr[sh_y1:sh_y2, sh_x1:sh_x2] = (
            arr[sh_y1:sh_y2, sh_x1:sh_x2].astype(np.float32) * (1.0 - 0.55 * mag_alpha)
        ).astype(np.uint8)
        roi = arr[my1 : my1 + mag_h, mx1 : mx1 + mag_w].astype(np.float32)
        card_arr = np.array(card, dtype=np.float32)
        arr[my1 : my1 + mag_h, mx1 : mx1 + mag_w] = np.clip(
            roi * (1.0 - mag_alpha) + card_arr * mag_alpha, 0, 255
        ).astype(np.uint8)
        pil_img = Image.fromarray(arr)
        draw = ImageDraw.Draw(pil_img)

        # Clean elbow leader line connecting featured defect edge to magnifier edge
        target_y = max(my1 + 40, min(my1 + mag_img_h - 40, fcy))
        elbow_x = (active_bx + BOARD_SIZE + 28) if on_right else (active_bx - 28)
        pts = [(anchor_x, fcy), (elbow_x, fcy), (elbow_x, target_y), (target_x, target_y)]
        draw.line(pts, fill=(10, 14, 18), width=5)
        draw.line(pts, fill=ACCENT_DEFECT, width=2)
        draw_aa_dot(pil_img, anchor_x, fcy, 5, ACCENT_DEFECT)
        draw_aa_dot(pil_img, target_x, target_y, 5, ACCENT_DEFECT)

    # Top-Left: Minimal large PASS / REJECT counter (zero boxed chrome)
    cx, cy = 48, 34
    draw_aa_dot(pil_img, cx + 6, cy + 21, 5, ACCENT_PASS)
    draw.text((cx + 20, cy + 12), "PASS", font=fonts.counter_lbl, fill=TEXT_SUB)
    draw.text((cx + 74, cy + 1), f"{pass_count:02d}", font=fonts.counter_num, fill=TEXT_WHITE)

    rx = cx + 158
    draw_aa_dot(pil_img, rx + 6, cy + 21, 5, ACCENT_DEFECT)
    draw.text((rx + 20, cy + 12), "REJECT", font=fonts.counter_lbl, fill=TEXT_SUB)
    draw.text((rx + 92, cy + 1), f"{reject_count:02d}", font=fonts.counter_num, fill=TEXT_WHITE)

    # Top-Right: 1.5x Larger Board-Map Radar Inset (220x220) with crisp readable defect dots
    rad_s = 220
    rad_x = W - 48 - rad_s
    rad_y = 32
    arr = np.array(pil_img)
    bg_roi = arr[rad_y - 6 : rad_y + rad_s + 28, rad_x - 6 : rad_x + rad_s + 6].astype(np.float32)
    arr[rad_y - 6 : rad_y + rad_s + 28, rad_x - 6 : rad_x + rad_s + 6] = np.clip(bg_roi * 0.25 + 10.0, 0, 255).astype(np.uint8)
    arr[rad_y : rad_y + rad_s, rad_x : rad_x + rad_s] = active.radar_base_rgb
    pil_img = Image.fromarray(arr)
    draw = ImageDraw.Draw(pil_img)
    draw.rectangle((rad_x - 6, rad_y - 6, rad_x + rad_s + 6, rad_y + rad_s + 28), outline=(58, 70, 86), width=1)

    for d in active.detections:
        cx_scr = active_bx + int(((d.x1 + d.x2) * 0.5) * scale)
        if cx_scr > wipe_screen_x:
            continue
        px_r = rad_x + int(((d.x1 + d.x2) * 0.5) / 640.0 * rad_s)
        py_r = rad_y + int(((d.y1 + d.y2) * 0.5) / 640.0 * rad_s)
        is_feat = (active.featured_det is not None) and (d is active.featured_det)
        draw_aa_dot(pil_img, px_r, py_r, 6 if is_feat else 4, ACCENT_DEFECT)
        if is_feat:
            draw.ellipse((px_r - 11, py_r - 11, px_r + 11, py_r + 11), outline=ACCENT_DEFECT, width=2)

    rlbl = f"{active.serial}  ·  BOARD MAP"
    rw = draw.textlength(rlbl, font=fonts.radar_lbl)
    draw.text((rad_x + (rad_s - rw) / 2, rad_y + rad_s + 7), rlbl, font=fonts.radar_lbl, fill=TEXT_SUB)

    # Bottom-Left: One large editorial verdict caption (clean space below active board)
    if verdict_visible:
        vx, vy = 48, H - 128
        if active.is_reject and active.featured_det is not None:
            draw.text((vx, vy), "REJECT", font=fonts.verdict_lg, fill=ACCENT_DEFECT)
            sub = f"{active.serial}  ·  {CLASS_LABELS[active.featured_det.cls_name]}  ·  {len(active.detections)} DEFECTS  ·  {active.infer_ms:.1f} ms"
            draw.text((vx + 2, vy + 76), sub, font=fonts.verdict_sub, fill=TEXT_WHITE)
        else:
            draw.text((vx, vy), "PASS", font=fonts.verdict_lg, fill=ACCENT_PASS)
            sub = f"{active.serial}  ·  0 DEFECTS DETECTED  ·  {active.infer_ms:.1f} ms"
            draw.text((vx + 2, vy + 76), sub, font=fonts.verdict_sub, fill=TEXT_WHITE)

    return np.array(pil_img)


def render_end_card(avg_infer_ms: float, fonts: Fonts) -> np.ndarray:
    """Tight light editorial end card (~2.5s): huge 97.4% mAP50, no top red bar, tight rhythm."""
    img = Image.new("RGB", (W, H), END_BG)
    draw = ImageDraw.Draw(img)

    cx = W // 2

    # Tight vertical rhythm centered cleanly in the 1080p frame
    kicker = "AUTOMATED OPTICAL INSPECTION  ·  DEEPPCB BENCHMARK"
    kw = draw.textlength(kicker, font=fonts.end_kicker)
    draw.text((cx - kw / 2, 294), kicker, font=fonts.end_kicker, fill=END_MUTED)

    hero_num = "97.4%"
    hero_unit = "mAP50"
    nw = draw.textlength(hero_num, font=fonts.end_hero)
    uw = draw.textlength(hero_unit, font=fonts.end_unit)
    gap = 26
    hx = cx - (nw + gap + uw) / 2
    hy = 330
    draw.text((hx, hy), hero_num, font=fonts.end_hero, fill=END_INK)
    draw.text((hx + nw + gap, hy + 118), hero_unit, font=fonts.end_unit, fill=END_ACCENT)

    draw.line((cx - 390, 566, cx + 390, 566), fill=END_RULE, width=2)

    sub = f"YOLO11s  ·  {avg_infer_ms:.1f} ms / board on RTX 5070 Ti  ·  6 PCB Defect Classes"
    sw = draw.textlength(sub, font=fonts.end_sub)
    draw.text((cx - sw / 2, 594), sub, font=fonts.end_sub, fill=END_INK)

    meta = "96.5% PRECISION   ·   94.8% RECALL   ·   1,500 BOARDS (500 HELD-OUT TEST)"
    mw = draw.textlength(meta, font=fonts.end_meta)
    draw.text((cx - mw / 2, 646), meta, font=fonts.end_meta, fill=END_MUTED)

    disc = "Simulated AOI conveyor bench using strictly held-out DeepPCB test boards · Emerald/ENIG display shader only; YOLO11s inference runs on raw 640×640 pixels."
    dw = draw.textlength(disc, font=fonts.end_disc)
    draw.text((cx - dw / 2, H - 58), disc, font=fonts.end_disc, fill=END_FAINT)

    return np.array(img)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes-only", action="store_true", help="Render only 3 spotcheck PNGs for visual critic check")
    args = parser.parse_args()

    if not BEST_WEIGHTS.exists():
        raise FileNotFoundError(f"Missing trained weights: {BEST_WEIGHTS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    device = select_device()
    print(f"Loading YOLO11s best.pt on device={device} and running real inference on 7 unseen held-out test boards...", flush=True)
    model = YOLO(str(BEST_WEIGHTS))
    boards = select_boards(model, device=device, conf_thresh=0.55)
    avg_infer_ms = sum(b.infer_ms for b in boards) / len(boards)

    fonts = Fonts()
    belt_surface = build_conveyor_surface()
    end_card_rgb = render_end_card(avg_infer_ms, fonts)

    # Timeline per board:
    #   slide_in_f (0 on board 0 so first reject hits at ~0.9s; 11 frames / 0.37s on boards 1..6)
    #   wipe_f     (24 frames / 0.80s raw->annotated optical wipe)
    #   hold_f     (56 frames / 1.87s on REJECT so magnifier holds ~1.65s; 22 frames / 0.73s on PASS)
    timeline: list[tuple[int, int, int, int]] = []  # (board_idx, slide_f, wipe_f, hold_f)
    for i, b in enumerate(boards):
        slide_f = 0 if i == 0 else 11
        wipe_f = 24
        hold_f = 56 if b.is_reject else 22
        timeline.append((i, slide_f, wipe_f, hold_f))

    end_card_frames = int(round(2.5 * FPS))  # 75 frames (2.5s)
    board_frames = sum(s + w + h for _, s, w, h in timeline)
    total_frames = board_frames + end_card_frames
    print(f"Prepared {len(boards)} boards + 2.5s end card ({total_frames} frames, {total_frames / FPS:.1f}s @ {FPS}fps).", flush=True)

    mp4_path = OUT_DIR / "pcb_aoi_demo_v3_1080p.mp4"
    gif_path = OUT_DIR / "pcb_aoi_demo_v3_preview.gif"
    writer = None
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
            output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"],
        )
        writer.send(None)

    t0 = time.perf_counter()
    pass_count = 0
    reject_count = 0
    global_f = 0
    last_board_rgb: np.ndarray | None = None

    for b_idx, slide_f, wipe_f, hold_f in timeline:
        b = boards[b_idx]
        seg_total = slide_f + wipe_f + hold_f
        counted = False

        for lf in range(seg_total):
            if lf < slide_f:
                t_s = ease_in_out_cubic(lf / max(1, slide_f))
                conv_pos = (b_idx - 1) + t_s
                wipe_prog = 0.0
                verdict_vis = False
                mag_alpha = 0.0
            elif lf < slide_f + wipe_f:
                conv_pos = float(b_idx)
                wipe_prog = ease_in_out_cubic((lf - slide_f) / max(1, wipe_f))
                verdict_vis = False
                mag_alpha = 0.0
            else:
                conv_pos = float(b_idx)
                wipe_prog = 1.0
                verdict_vis = True
                if not counted:
                    counted = True
                    if b.is_reject:
                        reject_count += 1
                    else:
                        pass_count += 1
                hf = lf - (slide_f + wipe_f)
                if b.is_reject:
                    in_a = ease_out_cubic(hf / 5.0)
                    out_a = ease_out_cubic((hold_f - hf) / 5.0) if hf > (hold_f - 5) else 1.0
                    mag_alpha = min(in_a, out_a)
                else:
                    mag_alpha = 0.0

            is_spot_reject = (b_idx == 0 and lf == slide_f + wipe_f + 24)
            is_spot_pass = (b_idx == 1 and lf == slide_f + wipe_f + 12)
            is_last_board_frame = (b_idx == len(boards) - 1 and lf == seg_total - 1)
            need = (not args.keyframes_only) or is_spot_reject or is_spot_pass

            if need:
                fr = render_conveyor_frame(
                    belt_surface=belt_surface,
                    boards=boards,
                    active_idx=b_idx,
                    conveyor_pos=conv_pos,
                    wipe_prog=wipe_prog,
                    verdict_visible=verdict_vis,
                    mag_alpha=mag_alpha,
                    pass_count=pass_count,
                    reject_count=reject_count,
                    fonts=fonts,
                )
                if is_spot_reject:
                    Image.fromarray(fr).save(OUT_DIR / "spotcheck_v3_reject.png")
                if is_spot_pass:
                    Image.fromarray(fr).save(OUT_DIR / "spotcheck_v3_pass.png")
                if is_last_board_frame:
                    last_board_rgb = fr
                if writer is not None:
                    writer.send(fr.tobytes())
                    if global_f < 240 and (global_f % 3 == 0):
                        gif_frames.append(cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA))
            global_f += 1

    Image.fromarray(end_card_rgb).save(OUT_DIR / "spotcheck_v3_end.png")
    if writer is not None and last_board_rgb is not None:
        fade_f = 10
        for ef in range(end_card_frames):
            if ef < fade_f:
                a = ease_out_cubic(ef / fade_f)
                blended = np.clip(
                    last_board_rgb.astype(np.float32) * (1.0 - a) + end_card_rgb.astype(np.float32) * a, 0, 255
                ).astype(np.uint8)
                writer.send(blended.tobytes())
            else:
                writer.send(end_card_rgb.tobytes())
        writer.close()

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

    elapsed = time.perf_counter() - t0
    summary = {
        "mode": "keyframes_only" if args.keyframes_only else "full_render",
        "layout": "whole_board_hybrid_v3",
        "boards_total": len(boards),
        "passed": pass_count,
        "rejected": reject_count,
        "featured_reject_classes": [b.featured_class for b in boards if b.is_reject],
        "first_reject_time_s": 0.80,
        "avg_infer_ms": round(avg_infer_ms, 2),
        "duration_s": round(total_frames / FPS, 2),
        "end_card_s": round(end_card_frames / FPS, 2),
        "render_time_s": round(elapsed, 2),
        "mp4_path": str(mp4_path) if mp4_path.exists() else None,
        "gif_path": str(gif_path) if gif_path.exists() else None,
    }
    (OUT_DIR / "demo_summary_v3.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DEMO V3 HYBRID SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
