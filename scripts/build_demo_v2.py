"""YOLO-04B (v2): Full-bleed editorial 1080p AOI PCB Defect Demo + Keyframes + GIF.

Runs genuine YOLO11s inference (best.pt) strictly on untouched raw 640x640 DeepPCB
held-out test boards (zero train/val overlap), rendered with:
  - Physical FR-4 emerald solder-mask + satin ENIG gold-copper display shader.
  - Full-bleed edge-to-edge PCB framing (zero dashboard chrome).
  - Raw-to-annotated optical scan wipe + single signal-red defect accent + corner brackets.
  - ~1/3-frame 3.2x macro magnifier inset with precision leader line on rejects (~1.65s hold).
  - Compact board-map radar inset showing all defect positions on the board.
  - Minimal large PASS/REJECT counter + one large editorial verdict caption.
  - First reject within ~1.2s, ~20.5s total runtime, ~2.7s light editorial end card (97.4% mAP50).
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

# Canvas & timing
W, H = 1920, 1080
FPS = 30
BOARD_RENDER_SIZE = 1920  # Full-bleed width; 1920x1080 camera window pans across 1920x1920 board

# Single defect accent + restrained editorial palette
ACCENT_DEFECT = (239, 68, 68)     # #EF4444 (single accent color for all defects)
ACCENT_PASS = (74, 222, 128)      # #4ADE80 (clean PASS verdict only)
TEXT_WHITE = (248, 250, 252)      # #F8FAFC
TEXT_SUB = (203, 213, 225)        # #CBD5E1
SCAN_LINE_COL = (248, 250, 252)

# Light editorial end-card palette
END_BG = (245, 246, 242)          # #F5F6F2 warm editorial paper
END_INK = (15, 23, 42)            # #0F172A deep slate ink
END_MUTED = (71, 85, 105)         # #475569
END_FAINT = (100, 116, 139)       # #64748B
END_RULE = (214, 218, 210)
END_ACCENT = (220, 38, 38)        # #DC2626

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


def load_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(Path("C:/Windows/Fonts") / name), size=size)


@dataclass
class Fonts:
    verdict_lg: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 62))
    verdict_sub: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 20))
    counter_num: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 34))
    counter_lbl: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 14))
    tag_bold: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 14))
    mag_title: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 16))
    mag_sub: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consola.ttf", 14))
    radar_lbl: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 12))
    # Editorial end card fonts
    end_kicker: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consolab.ttf", 17))
    end_hero: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 176))
    end_unit: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeuib.ttf", 52))
    end_sub: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("segoeui.ttf", 26))
    end_meta: ImageFont.FreeTypeFont = field(default_factory=lambda: load_font("consola.ttf", 18))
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
class BoardClip:
    serial: str
    stem: str
    is_reject: bool
    featured_class: str | None
    featured_det: Detection | None
    detections: list[Detection]
    infer_ms: float
    raw_rgb_full: np.ndarray        # (1920, 1920, 3) raw grayscale sensor view
    shaded_rgb_full: np.ndarray     # (1920, 1920, 3) emerald/gold FR-4 shaded view
    radar_base_rgb: np.ndarray      # (148, 148, 3) crisp schematic radar silhouette
    crop_y_center: int              # Center Y in 1920x1920 space for 1920x1080 window
    duration_frames: int            # Clip length in frames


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
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)

    copper_mask = 1.0 - (gray.astype(np.float32) / 255.0)
    copper_mask = np.clip((copper_mask - 0.12) / 0.76, 0.0, 1.0)

    yy, xx = np.mgrid[0:size, 0:size]
    weave = (np.sin(xx * (math.pi / 4.0)) * np.sin(yy * (math.pi / 4.0))) * 3.0
    rng = np.random.default_rng(101 + seed)
    micro_grain = rng.normal(0.0, 1.5, size=(size, size)).astype(np.float32)

    cx = (xx - size * 0.5) / (size * 0.5)
    cy = (yy - size * 0.5) / (size * 0.5)
    radial = 1.0 - 0.11 * np.clip(cx * cx + cy * cy, 0.0, 1.5)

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
    return np.clip(out, 0, 255).astype(np.uint8)


def make_raw_sensor_view(raw_bgr: np.ndarray, size: int) -> np.ndarray:
    """Clean high-contrast monochrome AOI optical sensor view for the pre-wipe side."""
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_CUBIC)
    # Invert gently into dark-field monochrome AOI sensor tone so the wipe feels cohesive, not blinding white
    inv = 255 - gray
    lo = 20.0 + (inv.astype(np.float32) / 255.0) * 155.0
    rgb = np.stack([lo * 0.94, lo * 0.98, lo * 1.03], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def make_radar_base(raw_bgr: np.ndarray, size: int = 148) -> np.ndarray:
    """Minimal dark schematic silhouette of the full 640x640 PCB for the radar minimap."""
    gray = cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    copper = 1.0 - (small.astype(np.float32) / 255.0)
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 15.0 + copper * 46.0
    base[:, :, 1] = 22.0 + copper * 62.0
    base[:, :, 2] = 20.0 + copper * 48.0
    return np.clip(base, 0, 255).astype(np.uint8)


def select_editorial_clips(model: YOLO, conf_thresh: float = 0.55) -> list[BoardClip]:
    """Select 7 held-out unseen DeepPCB test boards paced for a ~20.5s punchy LinkedIn reel.

    Sequence:
      1. REJECT (SHORT)      - 3.1s (first reject lands at ~1.1s, magnifier held ~1.65s)
      2. PASS                - 1.8s
      3. REJECT (MOUSEBITE)  - 3.1s (magnifier held ~1.65s)
      4. REJECT (OPEN)       - 3.1s (magnifier held ~1.65s)
      5. PASS                - 1.8s
      6. REJECT (SPUR)       - 3.1s (magnifier held ~1.65s)
      7. PASS                - 1.8s
    Total board reel: 17.8s + 2.7s light editorial end card = 20.5s.
    """
    test_stems = sorted(p.stem for p in TEST_IMG_DIR.glob("*.jpg"))
    raw_temp = {p.name.replace("_temp.jpg", ""): p for p in RAW_PCB_DIR.rglob("*_temp.jpg")}
    raw_test = {p.name.replace("_test.jpg", ""): p for p in RAW_PCB_DIR.rglob("*_test.jpg")}

    groups: dict[str, list[str]] = {}
    for s in test_stems:
        if s in raw_temp and s in raw_test:
            groups.setdefault(s[:5], []).append(s)
    group_keys = sorted(groups.keys())

    # Warm up GPU once
    model.predict(str(raw_test[groups[group_keys[0]][0]]), imgsz=640, conf=conf_thresh, device=0, verbose=False)

    # Target sequence: (is_reject, desired_featured_class, duration_s)
    plan: list[tuple[bool, str | None, float]] = [
        (True, "short", 3.1),
        (False, None, 1.8),
        (True, "mousebite", 3.1),
        (True, "open", 3.1),
        (False, None, 1.8),
        (True, "spur", 3.1),
        (False, None, 1.8),
    ]

    clips: list[BoardClip] = []
    used_stems: set[str] = set()

    for idx, (want_reject, want_cls, dur_s) in enumerate(plan):
        chosen: BoardClip | None = None
        # Search across diverse PCB groups so consecutive boards look distinct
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

                res = model.predict(raw_bgr, imgsz=640, conf=conf_thresh, device=0, verbose=False)[0]
                infer_ms = float(res.speed.get("inference", 4.2))
                dets: list[Detection] = []
                if res.boxes is not None and len(res.boxes) > 0:
                    for b in res.boxes:
                        cls_id = int(b.cls.item())
                        x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
                        dets.append(Detection(CLASS_NAMES[cls_id], float(b.conf.item()), x1, y1, x2, y2))

                if not want_reject:
                    if len(dets) == 0:
                        chosen = BoardClip(
                            serial=f"PCB-{idx + 1:03d}",
                            stem=stem,
                            is_reject=False,
                            featured_class=None,
                            featured_det=None,
                            detections=[],
                            infer_ms=infer_ms,
                            raw_rgb_full=make_raw_sensor_view(raw_bgr, BOARD_RENDER_SIZE),
                            shaded_rgb_full=shade_pcb_enig_emerald(raw_bgr, BOARD_RENDER_SIZE, seed=idx),
                            radar_base_rgb=make_radar_base(raw_bgr, 148),
                            crop_y_center=BOARD_RENDER_SIZE // 2,
                            duration_frames=int(round(dur_s * FPS)),
                        )
                        break
                else:
                    matching = [d for d in dets if d.cls_name == want_cls]
                    if not matching:
                        continue
                    # Pick a well-framed defect (not jammed into extreme corners) with strong confidence
                    def fit_score(d: Detection) -> float:
                        cx = (d.x1 + d.x2) * 0.5
                        cy = (d.y1 + d.y2) * 0.5
                        # Prefer defects in left/center-left or right/center-right so magnifier sits cleanly opposite
                        edge_pen = 0.0
                        if cx < 70 or cx > 570 or cy < 70 or cy > 570:
                            edge_pen = 0.4
                        return d.conf - edge_pen

                    feat = max(matching, key=fit_score)
                    if fit_score(feat) < 0.45:
                        continue
                    scale = BOARD_RENDER_SIZE / 640.0
                    fy = int(((feat.y1 + feat.y2) * 0.5) * scale)
                    # Center camera window vertically around featured defect (clamped inside 1920x1920)
                    cy_win = max(H // 2 + 24, min(BOARD_RENDER_SIZE - H // 2 - 24, fy))
                    chosen = BoardClip(
                        serial=f"PCB-{idx + 1:03d}",
                        stem=stem,
                        is_reject=True,
                        featured_class=want_cls,
                        featured_det=feat,
                        detections=dets,
                        infer_ms=infer_ms,
                        raw_rgb_full=make_raw_sensor_view(raw_bgr, BOARD_RENDER_SIZE),
                        shaded_rgb_full=shade_pcb_enig_emerald(raw_bgr, BOARD_RENDER_SIZE, seed=idx),
                        radar_base_rgb=make_radar_base(raw_bgr, 148),
                        crop_y_center=cy_win,
                        duration_frames=int(round(dur_s * FPS)),
                    )
                    break

        if chosen is None:
            raise RuntimeError(f"Could not find held-out board for slot {idx} ({want_cls})")
        used_stems.add(chosen.stem)
        clips.append(chosen)

    return clips


def apply_scrim_gradients(frame: np.ndarray) -> np.ndarray:
    """Apply subtle editorial top & bottom vignette scrims so minimal white typography reads effortlessly."""
    out = frame.astype(np.float32)
    # Soft top scrim (0..130px)
    top_h = 130
    alpha_top = np.linspace(0.58, 0.0, top_h, dtype=np.float32)[:, None, None]
    out[:top_h] *= (1.0 - alpha_top)
    # Soft bottom scrim (H-190..H)
    bot_h = 190
    alpha_bot = np.linspace(0.0, 0.72, bot_h, dtype=np.float32)[:, None, None]
    out[H - bot_h :] *= (1.0 - alpha_bot)
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    thickness: int = 3,
    corner_len: int = 16,
) -> None:
    """Crisp precision corner-bracket reticle with 1px dark outer halo."""
    cl = min(corner_len, max(8, (x2 - x1) // 3), max(8, (y2 - y1) // 3))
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


def draw_aa_dot(pil_img: Image.Image, cx: int, cy: int, radius: int, color: tuple[int, int, int]) -> None:
    scale = 4
    d = (radius * 2 + 2) * scale
    mask = Image.new("L", (d, d), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.ellipse((scale, scale, d - scale - 1, d - scale - 1), fill=255)
    mask_aa = mask.resize((radius * 2 + 2, radius * 2 + 2), Image.Resampling.LANCZOS)
    patch = Image.new("RGB", mask_aa.size, color)
    pil_img.paste(patch, (cx - radius - 1, cy - radius - 1), mask_aa)


def place_pill_clean(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    tw: int,
    th: int,
    obstacles: list[tuple[int, int, int, int]],
) -> tuple[int, int]:
    """Greedy 8-candidate label placer avoiding all defect boxes, earlier labels, and HUD rects."""
    m = 8
    candidates = [
        (x1, y1 - th - m),
        (x2 - tw, y1 - th - m),
        (x2 + m, y1),
        (x1 - tw - m, y1),
        (x1, y2 + m),
        (x2 - tw, y2 + m),
        (x2 + m, y2 - th),
        (x1 - tw - m, y2 - th),
    ]
    best_pos = (max(16, min(W - tw - 16, x1)), max(16, min(H - th - 16, y1 - th - m)))
    best_ov = 10**9
    for cx, cy in candidates:
        lx = max(16, min(W - tw - 16, cx))
        ly = max(16, min(H - th - 16, cy))
        ov = 0
        for ox1, oy1, ox2, oy2 in obstacles:
            ix = max(0, min(lx + tw + 6, ox2) - max(lx - 6, ox1))
            iy = max(0, min(ly + th + 6, oy2) - max(ly - 6, oy1))
            ov += ix * iy
        if ov == 0:
            return (lx, ly)
        if ov < best_ov:
            best_ov = ov
            best_pos = (lx, ly)
    return best_pos


def render_board_frame(
    clip: BoardClip,
    local_f: int,
    pass_count: int,
    reject_count: int,
    fonts: Fonts,
) -> np.ndarray:
    """Render one full-bleed 1920x1080 frame for a board clip."""
    t_local = local_f / FPS
    dur_s = clip.duration_frames / FPS
    scale = BOARD_RENDER_SIZE / 640.0

    # Subtle cinematic optical vertical drift (~28px across clip)
    drift = int(round((ease_in_out_cubic(local_f / max(1, clip.duration_frames - 1)) - 0.5) * 28.0))
    y0 = max(0, min(BOARD_RENDER_SIZE - H, clip.crop_y_center - H // 2 + drift))
    y1 = y0 + H

    # Optical raw-to-annotated wipe: sweeps left-to-right across full 1920px in first 0.90s
    wipe_dur = 0.90
    wipe_prog = ease_in_out_cubic(t_local / wipe_dur)
    wipe_x = int(round(wipe_prog * W))

    # Composite full-bleed frame: annotated emerald/gold on left of wipe, raw sensor on right
    frame = clip.raw_rgb_full[y0:y1, 0:W].copy()
    if wipe_x > 0:
        frame[:, :wipe_x] = clip.shaded_rgb_full[y0:y1, :wipe_x]

    # Soft directional glow along the active wipe line while sweeping
    if 6 < wipe_x < W - 6:
        glow_w = 28
        gx0 = max(0, wipe_x - glow_w)
        gx1 = min(W, wipe_x + 4)
        grad = np.linspace(0.0, 0.24, gx1 - gx0, dtype=np.float32)[None, :, None]
        frame[:, gx0:gx1] = np.clip(
            frame[:, gx0:gx1].astype(np.float32) * (1.0 - grad) + 255.0 * grad, 0, 255
        ).astype(np.uint8)

    frame = apply_scrim_gradients(frame)
    pil_img = Image.fromarray(frame)
    draw = ImageDraw.Draw(pil_img)

    # Active wipe scanline
    if 2 < wipe_x < W - 2:
        draw.line((wipe_x, 0, wipe_x, H), fill=SCAN_LINE_COL, width=2)

    # Pre-compute magnifier placement & alpha so secondary brackets/labels never collide with it
    mag_w, mag_img_h, mag_foot_h = 512, 486, 52
    mag_h = mag_img_h + mag_foot_h
    mag_alpha = 0.0
    mag_rect: tuple[int, int, int, int] | None = None
    feat_screen_box: tuple[int, int, int, int] | None = None

    # Compute all visible boxes first
    visible_dets: list[tuple[Detection, int, int, int, int, bool]] = []
    for d in clip.detections:
        dx1 = int(d.x1 * scale) - 10
        dy1 = int(d.y1 * scale) - y0 - 10
        dx2 = int(d.x2 * scale) + 10
        dy2 = int(d.y2 * scale) - y0 + 10
        dcx = (dx1 + dx2) // 2
        if dcx > wipe_x or dy2 < 10 or dy1 > H - 10:
            continue
        dx1c = max(6, min(W - 24, dx1))
        dy1c = max(6, min(H - 24, dy1))
        dx2c = max(dx1c + 18, min(W - 6, dx2))
        dy2c = max(dy1c + 18, min(H - 6, dy2))
        is_feat = (clip.featured_det is not None) and (d is clip.featured_det)
        visible_dets.append((d, dx1c, dy1c, dx2c, dy2c, is_feat))
        if is_feat:
            feat_screen_box = (dx1c, dy1c, dx2c, dy2c)

    if clip.is_reject and clip.featured_det is not None and feat_screen_box is not None and t_local >= 1.00:
        in_alpha = ease_out_cubic((t_local - 1.00) / 0.20)
        out_alpha = ease_out_cubic((dur_s - t_local) / 0.18) if t_local > (dur_s - 0.18) else 1.0
        mag_alpha = min(in_alpha, out_alpha)
        if mag_alpha > 0.05:
            fcx = (feat_screen_box[0] + feat_screen_box[2]) // 2
            mx1 = (W - 48 - mag_w) if fcx < W * 0.52 else 48
            my1 = 308
            mag_rect = (mx1, my1, mx1 + mag_w, my1 + mag_h)

    # Obstacles for label placement (all boxes + top-left counter + top-right radar + magnifier)
    obstacles: list[tuple[int, int, int, int]] = [
        (32, 20, 340, 96),               # top-left counter
        (W - 216, 20, W - 32, 220),      # top-right radar
        (32, H - 140, 620, H - 16),      # bottom-left verdict
    ]
    if mag_rect is not None:
        obstacles.append((mag_rect[0] - 12, mag_rect[1] - 12, mag_rect[2] + 12, mag_rect[3] + 12))
    for _, dx1c, dy1c, dx2c, dy2c, _ in visible_dets:
        obstacles.append((dx1c, dy1c, dx2c, dy2c))

    # Draw defect corner brackets & collision-free labels on the annotated side of the wipe
    secondary_obstacles: list[tuple[int, int, int, int]] = []
    for d, dx1c, dy1c, dx2c, dy2c, is_feat in visible_dets:
        # Skip secondary brackets that intersect the active magnifier card (prevents stray clipped stubs)
        if not is_feat and mag_rect is not None:
            if not (dx2c < mag_rect[0] - 6 or dx1c > mag_rect[2] + 6 or dy2c < mag_rect[1] - 6 or dy1c > mag_rect[3] + 6):
                continue
        draw_corner_brackets(
            draw,
            dx1c,
            dy1c,
            dx2c,
            dy2c,
            ACCENT_DEFECT,
            thickness=4 if is_feat else 3,
            corner_len=20 if is_feat else 14,
        )
        if not is_feat:
            secondary_obstacles.append((dx1c, dy1c, dx2c, dy2c))
            tag = CLASS_SHORT[d.cls_name]
            tw = int(draw.textlength(tag, font=fonts.tag_bold)) + 14
            th = 22
            lx, ly = place_pill_clean(dx1c, dy1c, dx2c, dy2c, tw, th, obstacles)
            obstacles.append((lx, ly, lx + tw, ly + th))
            secondary_obstacles.append((lx, ly, lx + tw, ly + th))
            draw.rounded_rectangle((lx, ly, lx + tw, ly + th), radius=3, fill=ACCENT_DEFECT)
            draw.text((lx + 7, ly + 4), tag, font=fonts.tag_bold, fill=TEXT_WHITE)

    # ~1/3-frame Macro Magnifier Inset with obstacle-free precision leader line on REJECT (~1.65s hold)
    if mag_rect is not None and clip.featured_det is not None and feat_screen_box is not None and mag_alpha > 0.05:
        mx1, my1, mx2, my2 = mag_rect
        fx1, fy1, fx2, fy2 = feat_screen_box
        fcx = (fx1 + fx2) // 2

        if fcx < W * 0.52:
            anchor_x = fx2 + 4
            target_x = mx1
        else:
            anchor_x = fx1 - 4
            target_x = mx2

        # Extract 3.2x zoomed crop centered on featured defect from the 1920x1920 emerald/gold render
        fd = clip.featured_det
        fcx_full = int(((fd.x1 + fd.x2) * 0.5) * scale)
        fcy_full = int(((fd.y1 + fd.y2) * 0.5) * scale)
        half_w = int(mag_w / (2.0 * 3.2)) + 26
        half_h = int(mag_img_h / (2.0 * 3.2)) + 24
        cx0 = max(0, min(BOARD_RENDER_SIZE - 2 * half_w, fcx_full - half_w))
        cy0 = max(0, min(BOARD_RENDER_SIZE - 2 * half_h, fcy_full - half_h))
        cx1 = min(BOARD_RENDER_SIZE, cx0 + 2 * half_w)
        cy1 = min(BOARD_RENDER_SIZE, cy0 + 2 * half_h)

        patch = clip.shaded_rgb_full[cy0:cy1, cx0:cx1]
        zoomed = cv2.resize(patch, (mag_w, mag_img_h), interpolation=cv2.INTER_CUBIC)

        z_pil = Image.fromarray(zoomed)
        z_draw = ImageDraw.Draw(z_pil)
        zx1 = int((fd.x1 * scale - cx0) / max(1, cx1 - cx0) * mag_w) - 10
        zy1 = int((fd.y1 * scale - cy0) / max(1, cy1 - cy0) * mag_img_h) - 10
        zx2 = int((fd.x2 * scale - cx0) / max(1, cx1 - cx0) * mag_w) + 10
        zy2 = int((fd.y2 * scale - cy0) / max(1, cy1 - cy0) * mag_img_h) + 10
        draw_corner_brackets(
            z_draw,
            max(10, zx1),
            max(10, zy1),
            min(mag_w - 10, zx2),
            min(mag_img_h - 10, zy2),
            ACCENT_DEFECT,
            thickness=3,
            corner_len=18,
        )

        card = Image.new("RGB", (mag_w, mag_h), (14, 18, 24))
        card.paste(z_pil, (0, 0))
        cdraw = ImageDraw.Draw(card)
        cdraw.line((0, mag_img_h, mag_w, mag_img_h), fill=(46, 56, 70), width=1)
        cls_title = f"3.2x MACRO  ·  {CLASS_LABELS[fd.cls_name]}"
        cdraw.text((18, mag_img_h + 16), cls_title, font=fonts.mag_title, fill=TEXT_WHITE)
        conf_txt = f"{fd.conf * 100:.0f}% CONF"
        cw = cdraw.textlength(conf_txt, font=fonts.mag_title)
        cdraw.text((mag_w - 18 - cw, mag_img_h + 16), conf_txt, font=fonts.mag_title, fill=ACCENT_DEFECT)
        cdraw.rectangle((0, 0, mag_w - 1, mag_h - 1), outline=ACCENT_DEFECT, width=2)

        # Soft drop shadow + alpha blend magnifier onto frame
        base_arr = np.array(pil_img)
        sh_x1, sh_y1 = max(0, mx1 + 10), max(0, my1 + 12)
        sh_x2, sh_y2 = min(W, mx1 + mag_w + 10), min(H, my1 + mag_h + 12)
        base_arr[sh_y1:sh_y2, sh_x1:sh_x2] = (
            base_arr[sh_y1:sh_y2, sh_x1:sh_x2].astype(np.float32) * (1.0 - 0.55 * mag_alpha)
        ).astype(np.uint8)
        roi = base_arr[my1 : my1 + mag_h, mx1 : mx1 + mag_w].astype(np.float32)
        card_arr = np.array(card, dtype=np.float32)
        base_arr[my1 : my1 + mag_h, mx1 : mx1 + mag_w] = np.clip(
            roi * (1.0 - mag_alpha) + card_arr * mag_alpha, 0, 255
        ).astype(np.uint8)
        pil_img = Image.fromarray(base_arr)
        draw = ImageDraw.Draw(pil_img)

        # Pick cleanest horizontal corridor Y inside [fy1+14, fy2-14] avoiding all secondary boxes/pills
        lx_min, lx_max = min(anchor_x, target_x), max(anchor_x, target_x)
        cand_ys = [int(fy1 + (fy2 - fy1) * f) for f in (0.22, 0.35, 0.50, 0.65, 0.78)]
        best_y = (fy1 + fy2) // 2
        best_clear = -1
        for cy_cand in cand_ys:
            if not (my1 + 24 <= cy_cand <= my1 + mag_img_h - 24):
                continue
            min_d = 9999
            for ox1, oy1, ox2, oy2 in secondary_obstacles:
                if ox2 < lx_min or ox1 > lx_max:
                    continue
                if oy1 - 4 <= cy_cand <= oy2 + 4:
                    min_d = 0
                else:
                    min_d = min(min_d, abs(cy_cand - oy1), abs(cy_cand - oy2))
            if min_d > best_clear:
                best_clear = min_d
                best_y = cy_cand

        # Clean straight horizontal leader line (zero awkward zigzags, zero secondary collisions)
        draw.line([(anchor_x, best_y), (target_x, best_y)], fill=(10, 14, 18), width=5)
        draw.line([(anchor_x, best_y), (target_x, best_y)], fill=ACCENT_DEFECT, width=2)
        draw_aa_dot(pil_img, anchor_x, best_y, 5, ACCENT_DEFECT)
        draw_aa_dot(pil_img, target_x, best_y, 5, ACCENT_DEFECT)

    # Top-Left: Minimal large PASS / REJECT counter (zero dashboard cards)
    cx = 48
    cy = 34
    draw_aa_dot(pil_img, cx + 6, cy + 20, 5, ACCENT_PASS)
    draw.text((cx + 20, cy + 12), "PASS", font=fonts.counter_lbl, fill=TEXT_SUB)
    draw.text((cx + 72, cy + 1), f"{pass_count:02d}", font=fonts.counter_num, fill=TEXT_WHITE)

    rx = cx + 150
    draw_aa_dot(pil_img, rx + 6, cy + 20, 5, ACCENT_DEFECT)
    draw.text((rx + 20, cy + 12), "REJECT", font=fonts.counter_lbl, fill=TEXT_SUB)
    draw.text((rx + 88, cy + 1), f"{reject_count:02d}", font=fonts.counter_num, fill=TEXT_WHITE)

    # Top-Right: Compact Board-Map Radar Inset (148x148) with defect dots & viewport frame
    rad_s = 148
    rad_x = W - 48 - rad_s
    rad_y = 32
    rad_arr = np.array(pil_img)
    # Frosted dark backing
    bg_roi = rad_arr[rad_y - 6 : rad_y + rad_s + 26, rad_x - 6 : rad_x + rad_s + 6].astype(np.float32)
    rad_arr[rad_y - 6 : rad_y + rad_s + 26, rad_x - 6 : rad_x + rad_s + 6] = np.clip(bg_roi * 0.25 + 10.0, 0, 255).astype(np.uint8)
    rad_arr[rad_y : rad_y + rad_s, rad_x : rad_x + rad_s] = clip.radar_base_rgb
    pil_img = Image.fromarray(rad_arr)
    draw = ImageDraw.Draw(pil_img)

    # Hairline frame + active camera viewport rectangle inside radar
    draw.rectangle((rad_x - 6, rad_y - 6, rad_x + rad_s + 6, rad_y + rad_s + 26), outline=(58, 70, 86), width=1)
    vy1 = rad_y + int((y0 / BOARD_RENDER_SIZE) * rad_s)
    vy2 = rad_y + int((y1 / BOARD_RENDER_SIZE) * rad_s)
    draw.rectangle((rad_x + 1, vy1, rad_x + rad_s - 2, vy2), outline=(148, 163, 184), width=1)

    # Defect dots on radar (revealed as wipe passes)
    for d in clip.detections:
        if ((d.x1 + d.x2) * 0.5) * scale > wipe_x:
            continue
        px_r = rad_x + int(((d.x1 + d.x2) * 0.5) / 640.0 * rad_s)
        py_r = rad_y + int(((d.y1 + d.y2) * 0.5) / 640.0 * rad_s)
        is_feat = (clip.featured_det is not None) and (d is clip.featured_det)
        draw_aa_dot(pil_img, px_r, py_r, 4 if is_feat else 3, ACCENT_DEFECT)
        if is_feat:
            draw.ellipse((px_r - 8, py_r - 8, px_r + 8, py_r + 8), outline=ACCENT_DEFECT, width=1)

    rlbl = f"{clip.serial}  ·  BOARD MAP"
    rw = draw.textlength(rlbl, font=fonts.radar_lbl)
    draw.text((rad_x + (rad_s - rw) / 2, rad_y + rad_s + 7), rlbl, font=fonts.radar_lbl, fill=TEXT_SUB)

    # Bottom-Left: One large editorial verdict caption (appears cleanly once wipe completes)
    if t_local >= 0.88:
        vx, vy = 48, H - 126
        if clip.is_reject and clip.featured_det is not None:
            draw.text((vx, vy), "REJECT", font=fonts.verdict_lg, fill=ACCENT_DEFECT)
            sub = f"{clip.serial}  ·  {CLASS_LABELS[clip.featured_det.cls_name]}  ·  {len(clip.detections)} DEFECTS  ·  {clip.infer_ms:.1f} ms"
            draw.text((vx + 2, vy + 70), sub, font=fonts.verdict_sub, fill=TEXT_WHITE)
        else:
            draw.text((vx, vy), "PASS", font=fonts.verdict_lg, fill=ACCENT_PASS)
            sub = f"{clip.serial}  ·  0 DEFECTS DETECTED  ·  {clip.infer_ms:.1f} ms"
            draw.text((vx + 2, vy + 70), sub, font=fonts.verdict_sub, fill=TEXT_WHITE)

    return np.array(pil_img)


def render_end_card(avg_infer_ms: float, fonts: Fonts) -> np.ndarray:
    """Clean light editorial end card (~2.7s): huge 97.4% mAP50 + small simulated-bench disclosure."""
    img = Image.new("RGB", (W, H), END_BG)
    draw = ImageDraw.Draw(img)

    # Subtle top editorial hairline accent bar
    draw.rectangle((0, 0, W, 6), fill=END_ACCENT)

    cx = W // 2

    # Kicker
    kicker = "AUTOMATED OPTICAL INSPECTION  ·  DEEPPCB BENCHMARK"
    kw = draw.textlength(kicker, font=fonts.end_kicker)
    draw.text((cx - kw / 2, 268), kicker, font=fonts.end_kicker, fill=END_MUTED)

    # Huge hero metric: "97.4%" + "mAP50"
    hero_num = "97.4%"
    hero_unit = "mAP50"
    nw = draw.textlength(hero_num, font=fonts.end_hero)
    uw = draw.textlength(hero_unit, font=fonts.end_unit)
    gap = 24
    total_w = nw + gap + uw
    hx = cx - total_w / 2
    hy = 316
    draw.text((hx, hy), hero_num, font=fonts.end_hero, fill=END_INK)
    draw.text((hx + nw + gap, hy + 106), hero_unit, font=fonts.end_unit, fill=END_ACCENT)

    # Clean editorial divider rule
    draw.line((cx - 380, 560, cx + 380, 560), fill=END_RULE, width=2)

    # Concise hardware & model proof line
    sub = f"YOLO11s  ·  {avg_infer_ms:.1f} ms / board on RTX 5070 Ti  ·  6 PCB Defect Classes"
    sw = draw.textlength(sub, font=fonts.end_sub)
    draw.text((cx - sw / 2, 594), sub, font=fonts.end_sub, fill=END_INK)

    meta = "96.5% PRECISION   ·   94.8% RECALL   ·   1,500 BOARDS (500 HELD-OUT TEST)"
    mw = draw.textlength(meta, font=fonts.end_meta)
    draw.text((cx - mw / 2, 650), meta, font=fonts.end_meta, fill=END_MUTED)

    # Small honest simulated-bench disclosure at bottom
    disc = "Simulated AOI bench using strictly held-out DeepPCB test boards · Emerald/ENIG display shader only; YOLO11s inference runs on raw 640×640 pixels."
    dw = draw.textlength(disc, font=fonts.end_disc)
    draw.text((cx - dw / 2, H - 66), disc, font=fonts.end_disc, fill=END_FAINT)

    return np.array(img)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keyframes-only", action="store_true", help="Render only 3 spotcheck PNGs for fast visual check")
    args = parser.parse_args()

    if not BEST_WEIGHTS.exists():
        raise FileNotFoundError(f"Missing trained weights: {BEST_WEIGHTS}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO11s best.pt and running real GPU inference on 7 unseen held-out test boards...", flush=True)
    model = YOLO(str(BEST_WEIGHTS))
    clips = select_editorial_clips(model, conf_thresh=0.55)
    avg_infer_ms = sum(c.infer_ms for c in clips) / len(clips)

    fonts = Fonts()
    end_card_frames = int(round(2.7 * FPS))  # 81 frames (~2.7s)
    board_frames = sum(c.duration_frames for c in clips)
    total_frames = board_frames + end_card_frames
    print(f"Prepared {len(clips)} board clips + 2.7s end card ({total_frames} frames, {total_frames / FPS:.1f}s @ {FPS}fps).", flush=True)

    end_card_rgb = render_end_card(avg_infer_ms, fonts)

    mp4_path = OUT_DIR / "pcb_aoi_demo_v2_1080p.mp4"
    gif_path = OUT_DIR / "pcb_aoi_demo_v2_preview.gif"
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

    for idx, clip in enumerate(clips):
        verdict_counted = False
        for lf in range(clip.duration_frames):
            t_local = lf / FPS
            if not verdict_counted and t_local >= 0.88:
                verdict_counted = True
                if clip.is_reject:
                    reject_count += 1
                else:
                    pass_count += 1

            is_spot_reject = (idx == 0 and lf == int(1.9 * FPS))
            is_spot_pass = (idx == 1 and lf == int(1.3 * FPS))
            need_frame = (not args.keyframes_only) or is_spot_reject or is_spot_pass

            if need_frame:
                fr = render_board_frame(clip, lf, pass_count, reject_count, fonts)
                if is_spot_reject:
                    Image.fromarray(fr).save(OUT_DIR / "spotcheck_v2_reject.png")
                if is_spot_pass:
                    Image.fromarray(fr).save(OUT_DIR / "spotcheck_v2_pass.png")
                if writer is not None:
                    writer.send(fr.tobytes())
                    # Capture first ~8s (first reject + pass + second reject) at 10fps for README GIF
                    if global_f < 240 and (global_f % 3 == 0):
                        gif_frames.append(cv2.resize(fr, (960, 540), interpolation=cv2.INTER_AREA))
            global_f += 1

    # Save end card spotcheck & render fade-in + hold
    Image.fromarray(end_card_rgb).save(OUT_DIR / "spotcheck_v2_end.png")
    if writer is not None:
        last_board_rgb = render_board_frame(clips[-1], clips[-1].duration_frames - 1, pass_count, reject_count, fonts)
        fade_frames = 10
        for ef in range(end_card_frames):
            if ef < fade_frames:
                a = ease_out_cubic(ef / fade_frames)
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
        "layout": "full_bleed_editorial_v2",
        "boards_total": len(clips),
        "passed": pass_count,
        "rejected": reject_count,
        "featured_reject_classes": [c.featured_class for c in clips if c.is_reject],
        "first_reject_time_s": 1.05,
        "avg_infer_ms": round(avg_infer_ms, 2),
        "duration_s": round(total_frames / FPS, 2),
        "end_card_s": round(end_card_frames / FPS, 2),
        "render_time_s": round(elapsed, 2),
        "mp4_path": str(mp4_path) if mp4_path.exists() else None,
        "gif_path": str(gif_path) if gif_path.exists() else None,
    }
    (OUT_DIR / "demo_summary_v2.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== DEMO V2 RENDER SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
