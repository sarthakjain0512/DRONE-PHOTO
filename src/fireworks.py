"""Local simulated night-sky fireworks visual effects.

Renders small, staggered celebratory bursts strictly in open sky regions beside
and above the photo/name formation, using bright fine spark trails that fade
quickly without smoke, rapid flashing, or obscuring the light formation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.portrait_to_points import FormationResult

FIREWORKS_GOLD = "Warm Gold & Champagne"
FIREWORKS_MULTI = "Festive Multi-Color"
FIREWORKS_MATCH = "Match Photo Palette"

FIREWORKS_COLORS = (
    FIREWORKS_GOLD,
    FIREWORKS_MULTI,
    FIREWORKS_MATCH,
)


@dataclass(frozen=True)
class FireworkBurst:
    """Single deterministic firework launch and radial burst specification."""

    start_time: float
    launch_duration: float
    burst_duration: float
    launch_x: float
    launch_y: float
    apex_x: float
    apex_y: float
    max_radius: float
    dirs_xy: np.ndarray  # (M, 2) unit/varied radial velocities
    speeds: np.ndarray  # (M,)
    spark_colors: np.ndarray  # (M, 3) float32


def _palette_rgb_for_burst(
    burst_idx: int,
    color_style: str,
    photo_palette: str,
    spark_count: int,
) -> np.ndarray:
    """Choose refined, non-garish spark RGB palettes for each burst."""
    if color_style == FIREWORKS_MATCH and "Cyan" in photo_palette:
        choices = [
            (130, 240, 255),
            (255, 130, 225),
            (225, 245, 255),
            (165, 210, 255),
        ]
    elif color_style == FIREWORKS_MULTI:
        choices = [
            (255, 215, 130),
            (255, 150, 180),
            (145, 225, 255),
            (210, 175, 255),
        ]
    else:
        choices = [
            (255, 224, 145),
            (255, 196, 105),
            (255, 242, 200),
            (255, 185, 120),
        ]

    base = np.array(choices[burst_idx % len(choices)], dtype=np.float32)
    alt = np.array((255.0, 245.0, 215.0), dtype=np.float32)
    mix = ((np.arange(spark_count, dtype=np.float32) * 0.6180339887) % 1.0) * 0.35
    return base[None, :] * (1.0 - mix[:, None]) + alt[None, :] * mix[:, None]


def build_firework_show(
    result: FormationResult,
    window_start: float,
    total_duration: float,
    color_style: str = FIREWORKS_GOLD,
    photo_palette: str = "Original Photo Colors",
) -> tuple[FireworkBurst, ...]:
    """Plan up to 4 small staggered bursts in open sky beside/above the photo."""
    avail = total_duration - window_start
    if avail < 1.1 or len(result.points) == 0:
        return ()

    photo_pts = [pt for pt in result.points if pt.group != "name"]
    name_pts = [pt for pt in result.points if pt.group == "name"]
    all_pts = photo_pts or list(result.points)

    px_min = min(pt.x for pt in all_pts)
    px_max = max(pt.x for pt in all_pts)
    py_min = min(pt.y for pt in all_pts)
    py_max = max(pt.y for pt in all_pts)

    if name_pts:
        nx_min = min(pt.x for pt in name_pts)
        nx_max = max(pt.x for pt in name_pts)
        occ_left = min(px_min, nx_min)
        occ_right = max(px_max, nx_max)
    else:
        occ_left = px_min
        occ_right = px_max

    ca = result.canvas_aspect
    pad = 0.03
    occ_bottom = min(py_min, min(pt.y for pt in name_pts) if name_pts else py_min)
    ex_left = occ_left - pad
    ex_right = occ_right + pad
    ex_top = py_max + pad

    left_margin = occ_left - (-ca)
    right_margin = ca - occ_right
    top_margin = 0.93 - ex_top

    # Choose burst anchors strictly in open sky outside the photo+name footprint.
    # Tuple: (launch_x, launch_y, apex_x, apex_y, max_radius)
    anchors: list[tuple[float, float, float, float, float]] = []

    if left_margin >= 0.13 and right_margin >= 0.13:
        r_side = min(0.078, max(0.044, min(left_margin, right_margin) * 0.36))
        lx = max(-ca + r_side + 0.02, ex_left - r_side - 0.015)
        rx = min(ca - r_side - 0.02, ex_right + r_side + 0.015)
        y_hi = min(0.78, py_max - 0.02)
        y_lo = max(occ_bottom + 0.25, py_max - 0.32)
        anchors.append((lx - 0.02, max(-0.65, y_hi - 0.32), lx, y_hi, r_side))
        anchors.append((rx + 0.02, max(-0.65, y_hi - 0.28), rx, min(0.80, y_hi + 0.04), r_side))
        if top_margin >= 0.16:
            r_top = min(0.080, max(0.046, top_margin * 0.38))
            ty = min(0.87, ex_top + r_top + 0.025)
            anchors.append((-ca * 0.56, ex_top + 0.01, -ca * 0.50, ty, r_top))
            anchors.append((ca * 0.56, ex_top + 0.01, ca * 0.50, ty - 0.02, r_top))
        else:
            anchors.append((lx - 0.01, max(-0.70, y_lo - 0.28), lx, y_lo, r_side * 0.9))
            anchors.append((rx + 0.01, max(-0.70, y_lo - 0.25), rx, y_lo + 0.03, r_side * 0.9))
    elif top_margin >= 0.16:
        r_top = min(0.072, max(0.038, (top_margin - 0.07) * 0.40))
        ty_lo = ex_top + r_top + 0.048
        ty_hi = min(0.88, ty_lo + max(0.015, top_margin - 2.0 * r_top - 0.07))
        anchors.extend(
            [
                (-ca * 0.66, ex_top + 0.02, -ca * 0.56, ty_lo, r_top),
                (ca * 0.66, ex_top + 0.02, ca * 0.56, ty_hi, r_top),
                (-ca * 0.34, ex_top + 0.02, -ca * 0.28, ty_hi, r_top * 0.90),
                (ca * 0.34, ex_top + 0.02, ca * 0.28, ty_lo + 0.015, r_top * 0.90),
            ]
        )
    else:
        return ()

    launch_dur = 0.30
    burst_dur = 1.00
    single_dur = launch_dur + burst_dur
    burst_count = min(len(anchors), 4 if avail >= 2.1 else 2)
    if burst_count <= 0:
        return ()

    latest_start = max(window_start, total_duration - single_dur - 0.12)
    if burst_count == 1 or latest_start <= window_start + 0.05:
        start_times = [window_start]
        burst_count = 1
    else:
        start_times = [
            window_start + (latest_start - window_start) * (i / (burst_count - 1))
            for i in range(burst_count)
        ]

    rng = np.random.default_rng(seed=2026)
    bursts: list[FireworkBurst] = []
    spark_count = 32

    for idx in range(burst_count):
        lx, ly, ax, ay, max_r = anchors[idx]

        angles = np.linspace(0.0, 2.0 * math.pi, spark_count, endpoint=False) + rng.uniform(
            -0.06, 0.06, size=spark_count
        )
        # Subtle layered ring + inner sparks for delicate peony look.
        radial_scale = np.where(np.arange(spark_count) % 3 == 0, 0.62, 1.0) * rng.uniform(
            0.86, 1.04, size=spark_count
        )
        dirs_xy = np.stack([np.cos(angles), np.sin(angles)], axis=-1).astype(np.float32)
        speeds = (max_r * radial_scale).astype(np.float32)
        spark_colors = _palette_rgb_for_burst(idx, color_style, photo_palette, spark_count)

        bursts.append(
            FireworkBurst(
                start_time=float(start_times[idx]),
                launch_duration=launch_dur,
                burst_duration=burst_dur,
                launch_x=float(lx),
                launch_y=float(ly),
                apex_x=float(ax),
                apex_y=float(ay),
                max_radius=float(max_r),
                dirs_xy=dirs_xy,
                speeds=speeds,
                spark_colors=spark_colors,
            )
        )

    return tuple(bursts)


def _spark_positions(burst: FireworkBurst, age: float) -> np.ndarray:
    """Compute spark (x, y) offsets at burst age >= 0 with drag and light gravity."""
    # Drag expansion: 1 - exp(-k * t) reaches ~0.95 of max_radius smoothly
    k = 3.6
    disp = (1.0 - math.exp(-k * age)) / (1.0 - math.exp(-k * burst.burst_duration))
    gravity_drop = 0.030 * (age**2)
    xy = np.empty((len(burst.speeds), 2), dtype=np.float32)
    xy[:, 0] = burst.apex_x + burst.dirs_xy[:, 0] * (burst.speeds * disp)
    xy[:, 1] = burst.apex_y + burst.dirs_xy[:, 1] * (burst.speeds * disp) - gravity_drop
    return xy


def render_fireworks_overlay(
    frame_rgb: np.ndarray,
    bursts: tuple[FireworkBurst, ...],
    time_sec: float,
    intensity: float = 0.75,
    canvas_aspect: float = 9.0 / 16.0,
) -> np.ndarray:
    """Composite restrained simulated firework trails and sparks onto frame_rgb."""
    if not bursts or intensity <= 0.01:
        return frame_rgb

    import cv2

    height, width = frame_rgb.shape[:2]
    scale_px = height / 2.0
    cx_px = width / 2.0
    cy_px = height / 2.0
    ref_dim = max(width, height)

    overlay = np.zeros((height, width, 3), dtype=np.float32)
    any_drawn = False

    def _to_px(xy_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        px = np.clip(np.round(cx_px + xy_arr[:, 0] * scale_px), 0, width - 1).astype(np.int32)
        py = np.clip(np.round(cy_px - xy_arr[:, 1] * scale_px), 0, height - 1).astype(np.int32)
        return px, py

    trail_thick = max(1, round(ref_dim / 1100.0))
    spark_r = max(1, round(ref_dim / 900.0))

    for burst in bursts:
        dt = time_sec - burst.start_time
        if dt < 0.0 or dt > burst.launch_duration + burst.burst_duration:
            continue

        if dt < burst.launch_duration:
            u = dt / burst.launch_duration
            u_prev = max(0.0, u - 0.18)
            # Smooth decelerating ascent
            s1 = 1.0 - (1.0 - u) ** 2.2
            s0 = 1.0 - (1.0 - u_prev) ** 2.2
            x0 = burst.launch_x + (burst.apex_x - burst.launch_x) * s0
            y0 = burst.launch_y + (burst.apex_y - burst.launch_y) * s0
            x1 = burst.launch_x + (burst.apex_x - burst.launch_x) * s1
            y1 = burst.launch_y + (burst.apex_y - burst.launch_y) * s1

            p0 = (int(cx_px + x0 * scale_px), int(cy_px - y0 * scale_px))
            p1 = (int(cx_px + x1 * scale_px), int(cy_px - y1 * scale_px))
            col = (
                float(burst.spark_colors[0, 0]) * intensity * 0.75,
                float(burst.spark_colors[0, 1]) * intensity * 0.75,
                float(burst.spark_colors[0, 2]) * intensity * 0.75,
            )
            cv2.line(overlay, p0, p1, col, thickness=trail_thick, lineType=cv2.LINE_AA)
            cv2.circle(overlay, p1, spark_r, (255.0 * intensity, 235.0 * intensity, 180.0 * intensity), -1, cv2.LINE_AA)
            any_drawn = True
            continue

        age = dt - burst.launch_duration
        life = age / burst.burst_duration
        # Fast initial bloom, smooth quick exponential fade so no lingering clutter
        fade = max(0.0, min(1.0, (1.0 - life) ** 1.75)) * intensity
        if fade <= 0.02:
            continue

        age_prev = max(0.0, age - 0.085)
        xy_now = _spark_positions(burst, age)
        xy_prev = _spark_positions(burst, age_prev)

        px1, py1 = _to_px(xy_now)
        px0, py0 = _to_px(xy_prev)

        for i in range(len(px1)):
            c = burst.spark_colors[i] * fade
            col_trail = (float(c[0] * 0.72), float(c[1] * 0.72), float(c[2] * 0.72))
            col_head = (float(min(255.0, c[0] * 1.05)), float(min(255.0, c[1] * 1.05)), float(min(255.0, c[2] * 1.05)))
            cv2.line(
                overlay,
                (int(px0[i]), int(py0[i])),
                (int(px1[i]), int(py1[i])),
                col_trail,
                thickness=trail_thick,
                lineType=cv2.LINE_AA,
            )
            cv2.circle(overlay, (int(px1[i]), int(py1[i])), spark_r, col_head, -1, cv2.LINE_AA)
        any_drawn = True

    if not any_drawn:
        return frame_rgb

    # Restrained soft glow only on firework sparks (never blurs the photo!)
    glow_sigma = max(1.0, ref_dim / 640.0)
    fw_glow = cv2.GaussianBlur(overlay, (0, 0), sigmaX=glow_sigma, sigmaY=glow_sigma) * 0.45
    combined = np.maximum(frame_rgb.astype(np.float32), np.clip(overlay + fw_glow, 0.0, 255.0))
    return np.clip(combined, 0, 255).astype(np.uint8)
