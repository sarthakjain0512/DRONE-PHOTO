"""Shared fast night-sky frame renderer for static preview and MP4 video frames.

Uses vectorized NumPy splatting and OpenCV Gaussian blur (with Pillow fallback)
so both static previews and multi-thousand-point MP4 videos render rapidly with
identical point positions, colors, and brightness intensities.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def build_night_sky_background(
    width: int,
    height: int,
    with_horizon: bool = False,
    sky_darkness: float = 1.0,
) -> np.ndarray:
    """Create a dark midnight-sky gradient with faint stars and optional subtle horizon."""
    y_rel = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    dark_scale = 1.0 / max(0.5, float(sky_darkness))

    if with_horizon:
        horizon_y = 0.87
        sky_t = np.clip(y_rel / horizon_y, 0.0, 1.0)
        r_bg = (2.0 + 7.0 * (sky_t**1.4)) * dark_scale
        g_bg = (5.0 + 13.0 * (sky_t**1.4)) * dark_scale
        b_bg = (13.0 + 26.0 * (sky_t**1.3)) * dark_scale

        # Very faint atmospheric glow band right at the distant horizon
        band = np.exp(-((y_rel - horizon_y) / 0.032) ** 2)
        r_bg = r_bg + (5.0 * dark_scale) * band
        g_bg = g_bg + (7.0 * dark_scale) * band
        b_bg = b_bg + (12.0 * dark_scale) * band

        # Dark uncluttered ground silhouette below the horizon
        below = y_rel > horizon_y
        ground_t = np.clip((y_rel - horizon_y) / max(1e-4, 1.0 - horizon_y), 0.0, 1.0)
        r_bg = np.where(below, 3.0 * dark_scale * (1.0 - 0.6 * ground_t), r_bg)
        g_bg = np.where(below, 5.0 * dark_scale * (1.0 - 0.6 * ground_t), g_bg)
        b_bg = np.where(below, 10.0 * dark_scale * (1.0 - 0.5 * ground_t), b_bg)
    else:
        r_bg = (3.0 + 7.0 * y_rel) * dark_scale
        g_bg = (6.0 + 12.0 * y_rel) * dark_scale
        b_bg = (15.0 + 24.0 * y_rel) * dark_scale

    bg_arr = np.repeat(np.stack([r_bg, g_bg, b_bg], axis=-1), width, axis=1).astype(np.float32)

    rng = np.random.default_rng(seed=42)
    star_count = 85
    sx = rng.integers(0, width, size=star_count)
    sy = rng.integers(0, int(height * (0.82 if with_horizon else 0.85)), size=star_count)
    sb = rng.integers(35, 85, size=star_count).astype(np.float32)
    bg_arr[sy, sx, 0] = np.maximum(bg_arr[sy, sx, 0], sb * 0.85)
    bg_arr[sy, sx, 1] = np.maximum(bg_arr[sy, sx, 1], sb * 0.90)
    bg_arr[sy, sx, 2] = np.maximum(bg_arr[sy, sx, 2], sb)
    return bg_arr


def _blur_and_upscale(glow_buf: np.ndarray, sigma: float, width: int, height: int) -> np.ndarray:
    """Apply Gaussian blur to glow buffer and resize smoothly to (width, height)."""
    try:
        import cv2

        blurred = cv2.GaussianBlur(glow_buf, (0, 0), sigmaX=sigma, sigmaY=sigma)
        return cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        u8 = np.clip(glow_buf, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(u8, mode="RGB").filter(ImageFilter.GaussianBlur(radius=sigma))
        resized = pil_img.resize((width, height), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32)


def _splat_disk_cores(
    frame: np.ndarray,
    px_i: np.ndarray,
    py_i: np.ndarray,
    core_rgb: np.ndarray,
    radius_px: float,
) -> None:
    """Vectorized soft-disk LED core splatting onto (H, W, 3) float32 frame."""
    h, w = frame.shape[:2]
    r_ceil = max(1, int(math.ceil(radius_px))) if "math" in globals() else max(1, int(np.ceil(radius_px)))
    offsets = range(-r_ceil, r_ceil + 1)
    for dy in offsets:
        for dx in offsets:
            dist = (dx * dx + dy * dy) ** 0.5
            if dist > radius_px + 0.35:
                continue
            alpha = float(np.clip(1.0 - max(0.0, dist - (radius_px - 0.55)), 0.0, 1.0))
            if alpha <= 0.05:
                continue
            tx = np.clip(px_i + dx, 0, w - 1)
            ty = np.clip(py_i + dy, 0, h - 1)
            val = core_rgb * alpha
            np.maximum.at(frame, (ty, tx), val)


def render_light_frame(
    sky_rgb_f: np.ndarray,
    xy: np.ndarray,
    rgb: np.ndarray,
    intensities: np.ndarray,
    is_name_mask: np.ndarray,
    photo_point_count: int,
    glow_strength: float = 1.0,
) -> np.ndarray:
    """Render one night-sky frame with proportional glow and crisp LED cores."""
    height, width = sky_rgb_f.shape[:2]
    if len(xy) == 0:
        return np.clip(sky_rgb_f, 0, 255).astype(np.uint8)

    visible = intensities > 0.01
    if not visible.all():
        xy = xy[visible]
        rgb = rgb[visible]
        intensities = intensities[visible]
        is_name_mask = is_name_mask[visible]
        if len(xy) == 0:
            return np.clip(sky_rgb_f, 0, 255).astype(np.uint8)

    scale_px = height / 2.0
    cx_px = width / 2.0
    cy_px = height / 2.0

    px = cx_px + xy[:, 0] * scale_px
    py = cy_px - xy[:, 1] * scale_px

    dense = photo_point_count >= 1200
    ultra_dense = photo_point_count >= 7000
    glow_w = max(120, width // 2)
    glow_h = max(120, height // 2)

    gx = np.clip(np.round(px * (glow_w / width)), 0, glow_w - 1).astype(np.int32)
    gy = np.clip(np.round(py * (glow_h / height)), 0, glow_h - 1).astype(np.int32)

    rgb_f = rgb.astype(np.float32)
    inten = np.clip(intensities, 0.0, 1.0).astype(np.float32)[:, None]

    glow_gain = (0.30 if ultra_dense else (0.38 if dense else 0.58)) * max(
        0.3, min(1.5, float(glow_strength))
    )
    glow_rgb = rgb_f * (inten * glow_gain)
    glow_buf = np.zeros((glow_h, glow_w, 3), dtype=np.float32)
    np.maximum.at(glow_buf, (gy, gx), glow_rgb)

    ref_dim = max(width, height)
    sigma = max(1.0, ref_dim / (680.0 if ultra_dense else (560.0 if dense else 380.0)))
    glow_full = _blur_and_upscale(glow_buf, sigma=sigma, width=width, height=height)

    frame = sky_rgb_f + glow_full

    px_i = np.clip(np.round(px), 0, width - 1).astype(np.int32)
    py_i = np.clip(np.round(py), 0, height - 1).astype(np.int32)

    core_rgb = np.clip(rgb_f * (0.72 + 0.30 * inten), 0, 255)

    photo_mask = ~is_name_mask
    if photo_mask.any():
        if photo_point_count >= 7000:
            photo_radius = max(1.0, ref_dim / 860.0)
        elif photo_point_count >= 3500:
            photo_radius = max(1.1, ref_dim / 640.0)
        elif dense:
            photo_radius = max(1.3, ref_dim / 520.0)
        else:
            photo_radius = max(1.4, ref_dim / 500.0)
        _splat_disk_cores(
            frame,
            px_i[photo_mask],
            py_i[photo_mask],
            core_rgb[photo_mask],
            radius_px=photo_radius,
        )

    if is_name_mask.any():
        name_radius = max(1.2, ref_dim / 560.0)
        _splat_disk_cores(
            frame,
            px_i[is_name_mask],
            py_i[is_name_mask],
            core_rgb[is_name_mask],
            radius_px=name_radius,
        )

    return np.clip(frame, 0, 255).astype(np.uint8)
