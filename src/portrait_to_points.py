"""Phase 2 deterministic portrait-to-points and name-to-points conversion.

Converts an uploaded portrait image and an entered name string into a stable,
aspect-ratio-preserving 2D formation of glowing light points and renders a
static night-sky preview. Animation and video export are deferred to Phase 3.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps


MODE_FULL_PHOTO = "Full Photo Pixel Mode"
MODE_PORTRAIT_CUTOUT = "Portrait Cutout Mode"


@dataclass(frozen=True)
class LightPoint:
    """Single simulated drone light point in normalized 3D visualization space."""

    point_id: str
    group: str
    x: float
    y: float
    r: int
    g: int
    b: int
    z: float = 0.0
    intensity: float = 1.0


@dataclass(frozen=True)
class FormationConfig:
    """User-configurable parameters for Phase 2/3 formation generation."""

    formation_mode: str = MODE_FULL_PHOTO
    point_count: int = 2400
    contrast: float = 1.10
    contrast_threshold: int = 110
    invert_brightness: bool = False
    portrait_size: float = 0.68
    point_spacing: float = 0.012
    name_gap: float = 0.08
    color_mode: str = "Original Photo Colors"
    resolution: str = "1080x1920 (9:16 Vertical Full HD)"
    zoom: float = 1.0
    crop_x: float = 0.5
    crop_y: float = 0.5
    light_brightness: float = 1.35
    shadow_lift: float = 1.45
    glow_strength: float = 1.0
    sky_darkness: float = 1.0


@dataclass(frozen=True)
class FormationResult:
    """Deterministic formation output and layout metadata."""

    points: tuple[LightPoint, ...]
    portrait_point_count: int
    name_point_count: int
    has_transparent_background: bool
    portrait_aspect: float
    canvas_aspect: float
    canvas_width_px: int
    canvas_height_px: int
    exact_name: str
    formation_mode: str = MODE_FULL_PHOTO
    grid_cols: int = 0
    grid_rows: int = 0
    color_mode: str = "Original Photo Colors"
    glow_strength: float = 1.0
    sky_darkness: float = 1.0


def parse_resolution(resolution: str) -> tuple[int, int]:
    """Parse UI resolution option into pixel (width, height)."""
    if "1080x1920" in resolution:
        return 1080, 1920
    if "720x1280" in resolution:
        return 720, 1280
    if "1920x1080" in resolution:
        return 1920, 1080
    if "1280x720" in resolution:
        return 1280, 720
    return 720, 1280


def load_and_inspect_portrait(image_bytes: bytes) -> tuple[Image.Image, bool]:
    """Load portrait image locally, apply EXIF rotation, and detect transparency."""
    with Image.open(io.BytesIO(image_bytes)) as raw:
        img = ImageOps.exif_transpose(raw)
        has_alpha_band = "A" in img.getbands()
        rgba = img.convert("RGBA")

    if not has_alpha_band:
        return rgba, False

    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    has_transparent_bg = bool((alpha < 245).any() and (alpha >= 20).any())
    return rgba, has_transparent_bg


def crop_rgba_image(
    rgba: Image.Image,
    zoom: float = 1.0,
    crop_x: float = 0.5,
    crop_y: float = 0.5,
) -> Image.Image:
    """Crop an RGBA image around (crop_x, crop_y) at zoom >= 1.0 preserving aspect ratio."""
    if zoom <= 1.01:
        return rgba
    src_w, src_h = rgba.size
    crop_w = max(8, min(src_w, round(src_w / zoom)))
    crop_h = max(8, min(src_h, round(src_h / zoom)))
    max_left = max(0, src_w - crop_w)
    max_top = max(0, src_h - crop_h)
    left = round(float(np.clip(crop_x, 0.0, 1.0)) * max_left)
    top = round(float(np.clip(crop_y, 0.0, 1.0)) * max_top)
    return rgba.crop((left, top, left + crop_w, top + crop_h))


def render_cropped_source_preview(
    image_bytes: bytes,
    zoom: float = 1.0,
    crop_x: float = 0.5,
    crop_y: float = 0.5,
) -> bytes:
    """Return PNG bytes of the cropped source photo for side-by-side UI preview."""
    rgba, _ = load_and_inspect_portrait(image_bytes)
    cropped = crop_rgba_image(rgba, zoom=zoom, crop_x=crop_x, crop_y=crop_y).convert("RGB")
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def _compute_edge_map(gray: np.ndarray) -> np.ndarray:
    """Return normalized [0, 1] gradient magnitude for feature emphasis."""
    gy, gx = np.gradient(gray)
    mag = np.hypot(gx, gy)
    peak = float(np.percentile(mag, 99.5)) if mag.size else 1.0
    if peak <= 1e-6:
        return np.zeros_like(gray)
    return np.clip(mag / peak, 0.0, 1.0)


def _sample_with_min_spacing(
    coords_xy: np.ndarray,
    priorities: np.ndarray,
    target_count: int,
    min_dist: float,
) -> np.ndarray:
    """Deterministically select up to target_count points respecting min_dist."""
    if len(coords_xy) == 0 or target_count <= 0:
        return np.empty(0, dtype=np.int64)

    order = np.argsort(-priorities, kind="mergesort")
    if min_dist <= 1e-6:
        return order[:target_count]

    cell_size = float(min_dist)
    min_dist_sq = cell_size * cell_size
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    selected: list[int] = []

    for idx in order:
        x = float(coords_xy[idx, 0])
        y = float(coords_xy[idx, 1])
        cx = math.floor(x / cell_size)
        cy = math.floor(y / cell_size)

        too_close = False
        for nx in (cx - 1, cx, cx + 1):
            for ny in (cy - 1, cy, cy + 1):
                for ox, oy in grid.get((nx, ny), ()):
                    dx = x - ox
                    dy = y - oy
                    if dx * dx + dy * dy < min_dist_sq:
                        too_close = True
                        break
                if too_close:
                    break
            if too_close:
                break

        if not too_close:
            selected.append(int(idx))
            grid.setdefault((cx, cy), []).append((x, y))
            if len(selected) >= target_count:
                break

    return np.asarray(selected, dtype=np.int64)


def _apply_palette_rgb(
    rgb: np.ndarray,
    lum: np.ndarray,
    u_norm: np.ndarray,
    color_mode: str,
    full_photo: bool = False,
) -> np.ndarray:
    """Map sampled pixel attributes to visible night-sky LED RGB values."""
    if color_mode == "Warm Gold & White":
        t = np.clip(lum, 0.12 if full_photo else 0.15, 1.0)
        r = np.full_like(t, 255.0)
        g = 175.0 + 75.0 * t
        b = 70.0 + 165.0 * (t**1.6)
        if full_photo:
            scale = 0.25 + 0.75 * t
            return np.clip(np.stack([r * scale, g * scale, b * scale], axis=-1), 0, 255).astype(np.uint8)
        return np.stack([r, g, b], axis=-1).astype(np.uint8)

    if color_mode == "Cyan & Magenta Glow":
        t = np.clip(0.55 * u_norm + 0.45 * lum, 0.0, 1.0)
        r = 35.0 + 220.0 * t
        g = 235.0 - 165.0 * t + 30.0 * lum
        b = 255.0 - 30.0 * t
        out = np.clip(np.stack([r, g, b], axis=-1), 0, 255)
        if full_photo:
            out = out * (0.25 + 0.75 * np.clip(lum, 0.0, 1.0))[:, None]
        return np.clip(out, 0, 255).astype(np.uint8)

    # Original Photo Colors / Portrait Original Colors
    out = rgb.astype(np.float32)
    if full_photo:
        # Preserve cell color ratios and shadow-to-highlight dynamic range.
        max_ch = np.maximum(out.max(axis=-1, keepdims=True), 1.0)
        floor = 16.0
        lifted = np.where(max_ch < floor, np.maximum(out * (floor / max_ch), 12.0), out)
        return np.clip(lifted, 0, 255).astype(np.uint8)

    max_ch = np.maximum(out.max(axis=-1, keepdims=True), 1.0)
    floor = 70.0
    scale = np.maximum(1.0, floor / max_ch)
    lifted = np.where(out.max(axis=-1, keepdims=True) < floor, np.maximum(out * scale, 48.0), out)
    return np.clip(lifted, 0, 255).astype(np.uint8)


def _compute_layout(
    portrait_aspect: float,
    canvas_aspect: float,
    has_name: bool,
    config: FormationConfig,
) -> tuple[float, float, float, float, float]:
    """Compute portrait box size and vertical placement preserving aspect ratio."""
    margin_v = 0.08
    margin_h = min(0.12, canvas_aspect * 0.12)
    avail_h = 2.0 - 2.0 * margin_v
    avail_w = 2.0 * canvas_aspect - 2.0 * margin_h

    name_h = 0.20 if has_name else 0.0
    gap = config.name_gap if has_name else 0.0
    max_h_for_portrait = max(0.35, avail_h - (name_h + gap))

    target_h = min(avail_h * config.portrait_size, max_h_for_portrait)
    target_w = avail_w * config.portrait_size

    if target_w / target_h > portrait_aspect:
        box_h = target_h
        box_w = box_h * portrait_aspect
    else:
        box_w = target_w
        box_h = box_w / portrait_aspect

    total_h = box_h + gap + name_h
    if total_h > avail_h and has_name:
        gap = max(0.02, avail_h - box_h - name_h)
        total_h = box_h + gap + name_h

    portrait_top = total_h / 2.0
    name_top = portrait_top - box_h - gap
    return box_w, box_h, portrait_top, name_top, name_h


def _compute_local_detail(gray: np.ndarray) -> np.ndarray:
    """Return normalized [0, 1] local high-pass contrast for facial, hair, and clothing detail."""
    gray_u8 = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    blurred = np.asarray(
        Image.fromarray(gray_u8, mode="L").filter(ImageFilter.GaussianBlur(radius=3.0)),
        dtype=np.float32,
    ) / 255.0
    detail = np.abs(gray - blurred)
    peak = float(np.percentile(detail, 99.5)) if detail.size else 1.0
    if peak <= 1e-6:
        return np.zeros_like(gray)
    return np.clip(detail / peak, 0.0, 1.0)


def _build_portrait_points(
    rgba: Image.Image,
    has_transparent_bg: bool,
    box_w: float,
    box_h: float,
    portrait_top: float,
    config: FormationConfig,
    face_box_norm: tuple[float, float, float, float] | None = None,
) -> list[LightPoint]:
    """Sample deterministic portrait points honoring aspect ratio and spacing."""
    src_w, src_h = rgba.size
    max_dim = 260
    if src_w >= src_h:
        grid_w = max_dim
        grid_h = max(32, round(max_dim * (src_h / src_w)))
    else:
        grid_h = max_dim
        grid_w = max(32, round(max_dim * (src_w / src_h)))

    resized = rgba.resize((grid_w, grid_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3] / 255.0

    lum = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]) / 255.0
    lum_c = np.clip((lum - 0.5) * config.contrast + 0.5, 0.0, 1.0)
    edges = _compute_edge_map(lum_c)
    local_detail = _compute_local_detail(lum_c)

    if has_transparent_bg:
        alpha_edges = _compute_edge_map(alpha)
        mask = alpha >= 0.25
        weights = alpha * (
            0.14 + 0.14 * lum_c + 0.70 * edges + 0.65 * local_detail + 0.55 * alpha_edges
        )
        if face_box_norm is not None:
            fx, fy, fw, fh = face_box_norm
            u_grid = (np.arange(grid_w, dtype=np.float32)[None, :] + 0.5) / grid_w
            v_grid = (np.arange(grid_h, dtype=np.float32)[:, None] + 0.5) / grid_h
            in_head = (
                (u_grid >= fx - 0.25 * fw)
                & (u_grid <= fx + 1.25 * fw)
                & (v_grid >= fy - 0.50 * fh)
                & (v_grid <= fy + 1.15 * fh)
            )
            weights = np.where(in_head, weights * 1.85, weights)
    else:
        lum_sel = 1.0 - lum_c if config.invert_brightness else lum_c
        thresh = config.contrast_threshold / 255.0
        mask = lum_sel >= thresh
        denom = max(1e-4, 1.0 - thresh)
        strength = np.clip((lum_sel - thresh) / denom, 0.0, 1.0)
        weights = 0.15 + 0.40 * strength + 0.55 * edges + 0.30 * local_detail

    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return []

    # Deterministic R2 low-discrepancy tie-breaker avoids grid banding without RNG.
    r2_hash = np.mod(ys * 0.7548776662466927 + xs * 0.5698402909980532, 1.0)
    cand_weights = weights[ys, xs]
    priorities = cand_weights * (0.65 + 0.35 * r2_hash)

    u_norm = (xs + 0.5) / grid_w
    v_norm = (ys + 0.5) / grid_h
    canvas_x = -box_w / 2.0 + u_norm * box_w
    canvas_y = portrait_top - v_norm * box_h
    coords_xy = np.stack([canvas_x, canvas_y], axis=-1)

    picked = _sample_with_min_spacing(
        coords_xy=coords_xy,
        priorities=priorities,
        target_count=config.point_count,
        min_dist=config.point_spacing,
    )
    if len(picked) == 0:
        return []

    # Canonical spatial sort guarantees stable P-0001..P-NNNN IDs across renders.
    picked_u = u_norm[picked]
    picked_v = v_norm[picked]
    canonical_order = np.lexsort((np.round(picked_u, 5), np.round(picked_v, 5)))
    picked = picked[canonical_order]

    sel_rgb = rgb[ys[picked], xs[picked]]
    sel_lum = lum_c[ys[picked], xs[picked]]
    sel_u = u_norm[picked]
    led_rgb = _apply_palette_rgb(sel_rgb, sel_lum, sel_u, config.color_mode)

    points: list[LightPoint] = []
    for i, idx in enumerate(picked, start=1):
        points.append(
            LightPoint(
                point_id=f"P-{i:04d}",
                group="portrait",
                x=float(canvas_x[idx]),
                y=float(canvas_y[idx]),
                r=int(led_rgb[i - 1, 0]),
                g=int(led_rgb[i - 1, 1]),
                b=int(led_rgb[i - 1, 2]),
            )
        )
    return points


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp bold font locally with Pillow default fallback."""
    for candidate in ("arialbd.ttf", "seguisb.ttf", "calibrib.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _name_color(color_mode: str) -> tuple[int, int, int]:
    """Return crisp LED color for the name banner matching active palette."""
    if color_mode == "Cyan & Magenta Glow":
        return (120, 245, 255)
    if color_mode == "Warm Gold & White":
        return (255, 232, 160)
    return (255, 240, 190)


def _build_name_points(
    exact_name: str,
    canvas_aspect: float,
    name_top: float,
    name_h: float,
    config: FormationConfig,
) -> list[LightPoint]:
    """Convert entered name string into a crisp, legibly spaced point pattern."""
    if not exact_name:
        return []

    font_size = 130
    font = _load_bold_font(font_size)
    probe = Image.new("L", (10, 10), 0)
    probe_draw = ImageDraw.Draw(probe)
    bbox = probe_draw.textbbox((0, 0), exact_name, font=font)
    text_w = max(1, bbox[2] - bbox[0])
    text_h = max(1, bbox[3] - bbox[1])

    pad = 16
    mask_img = Image.new("L", (text_w + 2 * pad, text_h + 2 * pad), 0)
    draw = ImageDraw.Draw(mask_img)
    draw.text((pad - bbox[0], pad - bbox[1]), exact_name, fill=255, font=font)

    tight = mask_img.getbbox()
    if tight is None:
        return []
    cropped = mask_img.crop(tight)
    cw, ch = cropped.size
    text_aspect = cw / max(1, ch)

    max_name_w = (2.0 * canvas_aspect) * 0.86
    target_h = name_h
    target_w = target_h * text_aspect
    if target_w > max_name_w:
        target_w = max_name_w
        target_h = target_w / text_aspect

    # Center text vertically inside the reserved name_h band.
    y_offset = (name_h - target_h) / 2.0
    box_top = name_top - y_offset

    # Sample on a regular lattice so strokes and spelling remain clean and readable.
    step_canvas = max(0.0085, min(config.point_spacing * 0.78, target_h / 7.5))
    cols = max(8, round(target_w / step_canvas))
    rows = max(6, round(target_h / step_canvas))

    sampled_mask = np.asarray(cropped.resize((cols, rows), Image.Resampling.BILINEAR), dtype=np.uint8)
    ys, xs = np.nonzero(sampled_mask >= 115)
    if len(xs) == 0:
        return []

    r, g, b = _name_color(config.color_mode)
    points: list[LightPoint] = []
    for i, (row, col) in enumerate(zip(ys, xs), start=1):
        u = (float(col) + 0.5) / cols
        v = (float(row) + 0.5) / rows
        x = -target_w / 2.0 + u * target_w
        y = box_top - v * target_h
        points.append(
            LightPoint(
                point_id=f"N-{i:04d}",
                group="name",
                x=x,
                y=y,
                r=r,
                g=g,
                b=b,
            )
        )
    return points


def _enhance_full_photo_rgb(
    rgb_grid: np.ndarray,
    contrast: float,
    light_brightness: float,
    shadow_lift: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift shadows and brightness gently while preserving original RGB color ratios."""
    rgb_01 = np.clip(rgb_grid / 255.0, 0.0, 1.0)
    if abs(contrast - 1.0) > 1e-3:
        rgb_01 = np.clip((rgb_01 - 0.5) * contrast + 0.5, 0.0, 1.0)

    max_ch = np.max(rgb_01, axis=-1)
    gamma = 1.0 / max(1.0, shadow_lift)
    lifted_max = np.power(np.clip(max_ch, 1e-5, 1.0), gamma) * max(0.2, light_brightness)
    # Soft-shoulder highlight compression avoids clipping colors to pure white.
    out_max = np.where(
        lifted_max <= 0.78,
        lifted_max,
        0.78 + 0.22 * np.tanh((lifted_max - 0.78) / 0.36),
    )
    out_max = np.clip(out_max, 0.0, 1.0)
    scale = out_max / np.maximum(max_ch, 1e-5)
    rgb_enhanced = np.clip(rgb_01 * scale[:, :, None], 0.0, 1.0) * 255.0
    lum = (
        0.299 * rgb_enhanced[:, :, 0]
        + 0.587 * rgb_enhanced[:, :, 1]
        + 0.114 * rgb_enhanced[:, :, 2]
    ) / 255.0
    return rgb_enhanced, lum


def _build_full_photo_grid_points(
    rgba: Image.Image,
    box_w: float,
    box_h: float,
    portrait_top: float,
    config: FormationConfig,
) -> tuple[list[LightPoint], int, int]:
    """Sample full photo into an aspect-preserving grid with per-cell average RGB & brightness."""
    src_w, src_h = rgba.size
    photo_aspect = src_w / max(1, src_h)

    cols = max(8, round(math.sqrt(max(64, config.point_count) * photo_aspect)))
    rows = max(8, round(cols / photo_aspect))
    if cols * rows > config.point_count * 1.05 and cols > 8:
        cols -= 1
        rows = max(8, round(cols / photo_aspect))

    rgb_img = rgba.convert("RGB")
    resample = (
        Image.Resampling.BOX
        if (src_w >= cols and src_h >= rows)
        else Image.Resampling.BILINEAR
    )
    grid_img = rgb_img.resize((cols, rows), resample)
    rgb_grid = np.asarray(grid_img, dtype=np.float32)

    rgb_adj, lum_grid = _enhance_full_photo_rgb(
        rgb_grid=rgb_grid,
        contrast=config.contrast,
        light_brightness=config.light_brightness,
        shadow_lift=config.shadow_lift,
    )

    flat_rgb = rgb_adj.reshape(-1, 3)
    flat_lum = lum_grid.reshape(-1)

    row_idx, col_idx = np.meshgrid(
        np.arange(rows, dtype=np.float32),
        np.arange(cols, dtype=np.float32),
        indexing="ij",
    )
    u_norm = ((col_idx + 0.5) / cols).reshape(-1)
    v_norm = ((row_idx + 0.5) / rows).reshape(-1)

    canvas_x = -box_w / 2.0 + u_norm * box_w
    canvas_y = portrait_top - v_norm * box_h
    led_rgb = _apply_palette_rgb(flat_rgb, flat_lum, u_norm, config.color_mode, full_photo=True)
    intensities = np.clip(0.30 + 0.70 * flat_lum, 0.30, 1.0)

    points: list[LightPoint] = []
    for i in range(len(u_norm)):
        points.append(
            LightPoint(
                point_id=f"P-{i + 1:04d}",
                group="photo",
                x=float(canvas_x[i]),
                y=float(canvas_y[i]),
                r=int(led_rgb[i, 0]),
                g=int(led_rgb[i, 1]),
                b=int(led_rgb[i, 2]),
                intensity=float(intensities[i]),
            )
        )
    return points, cols, rows


def generate_formation(
    image_bytes: bytes,
    show_name: str,
    config: FormationConfig,
    face_box_norm: tuple[float, float, float, float] | None = None,
) -> FormationResult:
    """Convert uploaded photo/portrait bytes and name text into a stable light-point formation."""
    rgba, has_transparent_bg = load_and_inspect_portrait(image_bytes)
    if config.formation_mode == MODE_FULL_PHOTO:
        rgba = crop_rgba_image(
            rgba,
            zoom=config.zoom,
            crop_x=config.crop_x,
            crop_y=config.crop_y,
        )
    img_w, img_h = rgba.size
    portrait_aspect = img_w / max(1, img_h)

    canvas_w_px, canvas_h_px = parse_resolution(config.resolution)
    canvas_aspect = canvas_w_px / canvas_h_px

    exact_name = show_name.strip()
    box_w, box_h, portrait_top, name_top, name_h = _compute_layout(
        portrait_aspect=portrait_aspect,
        canvas_aspect=canvas_aspect,
        has_name=bool(exact_name),
        config=config,
    )

    grid_cols = 0
    grid_rows = 0
    if config.formation_mode == MODE_FULL_PHOTO:
        portrait_points, grid_cols, grid_rows = _build_full_photo_grid_points(
            rgba=rgba,
            box_w=box_w,
            box_h=box_h,
            portrait_top=portrait_top,
            config=config,
        )
    else:
        portrait_points = _build_portrait_points(
            rgba=rgba,
            has_transparent_bg=has_transparent_bg,
            box_w=box_w,
            box_h=box_h,
            portrait_top=portrait_top,
            config=config,
            face_box_norm=face_box_norm,
        )

    name_points = _build_name_points(
        exact_name=exact_name,
        canvas_aspect=canvas_aspect,
        name_top=name_top,
        name_h=name_h,
        config=config,
    )

    combined = tuple([*portrait_points, *name_points])
    return FormationResult(
        points=combined,
        portrait_point_count=len(portrait_points),
        name_point_count=len(name_points),
        has_transparent_background=has_transparent_bg,
        portrait_aspect=portrait_aspect,
        canvas_aspect=canvas_aspect,
        canvas_width_px=canvas_w_px,
        canvas_height_px=canvas_h_px,
        exact_name=exact_name,
        formation_mode=config.formation_mode,
        grid_cols=grid_cols,
        grid_rows=grid_rows,
        color_mode=config.color_mode,
        glow_strength=config.glow_strength,
        sky_darkness=config.sky_darkness,
    )


def render_formation_preview(result: FormationResult, preview_max_dim: int | None = None) -> Image.Image:
    """Render a static night-sky preview using the same pipeline as video frames."""
    from src.sky_renderer import build_night_sky_background, render_light_frame

    if preview_max_dim is None:
        preview_max_dim = 1280 if result.portrait_point_count >= 5000 else 960

    if result.canvas_aspect >= 1.0:
        width = preview_max_dim
        height = max(240, round(preview_max_dim / result.canvas_aspect))
    else:
        height = preview_max_dim
        width = max(240, round(preview_max_dim * result.canvas_aspect))

    width -= width % 2
    height -= height % 2
    sky_rgb_f = build_night_sky_background(
        width,
        height,
        sky_darkness=result.sky_darkness,
    )

    n = len(result.points)
    if n == 0:
        return Image.fromarray(np.clip(sky_rgb_f, 0, 255).astype(np.uint8), mode="RGB")

    xy = np.asarray([(pt.x, pt.y) for pt in result.points], dtype=np.float32)
    rgb = np.asarray([(pt.r, pt.g, pt.b) for pt in result.points], dtype=np.uint8)
    intensities = np.asarray([pt.intensity for pt in result.points], dtype=np.float32)
    is_name_mask = np.asarray([pt.group == "name" for pt in result.points], dtype=bool)

    frame_arr = render_light_frame(
        sky_rgb_f=sky_rgb_f,
        xy=xy,
        rgb=rgb,
        intensities=intensities,
        is_name_mask=is_name_mask,
        photo_point_count=result.portrait_point_count,
        glow_strength=result.glow_strength,
    )
    return Image.fromarray(frame_arr, mode="RGB")
