"""Phase 3 deterministic animation choreography and CSV planning export.

Animates stable light points from a scattered starting layout into the
completed portrait and name formation, then holds briefly. Provides a CSV
export of final visualization/planning coordinates (not flight instructions).
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
from dataclasses import dataclass

import numpy as np

from src.portrait_to_points import FormationResult


TRANSITION_FLOWING = "Flowing Light Stream"
TRANSITION_WAVE = "Soft Wave Reveal"


@dataclass(frozen=True)
class AnimationConfig:
    """Timing configuration for the Phase 3/4 animated video simulation."""

    total_duration: float = 10.0
    reveal_duration: float = 7.0
    fps: int = 30
    enable_sphere_intro: bool = True
    sphere_duration: float = 2.5
    transition_duration: float = 5.0
    cinematic_effects: bool = True
    transition_style: str = TRANSITION_FLOWING
    gentle_color_motion: bool = True
    enable_fireworks: bool = True
    fireworks_intensity: float = 0.75
    fireworks_color: str = "Warm Gold & Champagne"

    @property
    def hold_duration(self) -> float:
        """Duration in seconds holding the completed formation."""
        if self.enable_sphere_intro:
            return max(
                0.0,
                self.total_duration - (self.sphere_duration + self.transition_duration),
            )
        return max(0.0, self.total_duration - self.reveal_duration)


@dataclass(frozen=True)
class ChoreographyArrays:
    """Vectorized per-point animation trajectories preserving stable identities."""

    point_ids: tuple[str, ...]
    groups: tuple[str, ...]
    start_xy: np.ndarray
    end_xy: np.ndarray
    end_z: np.ndarray
    arc_offset: np.ndarray
    delays: np.ndarray
    colors_rgb: np.ndarray
    intensities: np.ndarray


def _hash_unit_floats(point_id: str) -> tuple[float, float, float, float]:
    """Derive 4 deterministic floats in [0, 1) from a stable point_id."""
    digest = hashlib.sha256(point_id.encode("utf-8")).digest()
    u0 = int.from_bytes(digest[0:4], "big") / 4294967296.0
    u1 = int.from_bytes(digest[4:8], "big") / 4294967296.0
    u2 = int.from_bytes(digest[8:12], "big") / 4294967296.0
    u3 = int.from_bytes(digest[12:16], "big") / 4294967296.0
    return u0, u1, u2, u3


def build_choreography(result: FormationResult) -> ChoreographyArrays:
    """Create deterministic scattered-to-formation trajectories for all points."""
    n = len(result.points)
    if n == 0:
        empty2 = np.empty((0, 2), dtype=np.float32)
        return ChoreographyArrays(
            point_ids=(),
            groups=(),
            start_xy=empty2,
            end_xy=empty2,
            end_z=np.empty(0, dtype=np.float32),
            arc_offset=empty2,
            delays=np.empty(0, dtype=np.float32),
            colors_rgb=np.empty((0, 3), dtype=np.float32),
            intensities=np.empty(0, dtype=np.float32),
        )

    max_x = result.canvas_aspect * 0.88
    max_y = 0.88

    point_ids: list[str] = []
    groups: list[str] = []
    start_xy = np.empty((n, 2), dtype=np.float32)
    end_xy = np.empty((n, 2), dtype=np.float32)
    end_z = np.empty(n, dtype=np.float32)
    arc_offset = np.empty((n, 2), dtype=np.float32)
    delays = np.empty(n, dtype=np.float32)
    colors_rgb = np.empty((n, 3), dtype=np.float32)
    intensities = np.empty(n, dtype=np.float32)

    for i, pt in enumerate(result.points):
        u0, u1, u2, u3 = _hash_unit_floats(pt.point_id)
        point_ids.append(pt.point_id)
        groups.append(pt.group)

        sx = (u0 * 2.0 - 1.0) * max_x
        sy = (u1 * 2.0 - 1.0) * max_y
        start_xy[i] = (sx, sy)
        end_xy[i] = (pt.x, pt.y)
        end_z[i] = pt.z
        colors_rgb[i] = (float(pt.r), float(pt.g), float(pt.b))
        intensities[i] = float(pt.intensity)

        # Subtle perpendicular curve so motion feels fluid rather than rigid linear.
        dx = pt.x - sx
        dy = pt.y - sy
        dist = math.hypot(dx, dy)
        if dist > 1e-5:
            px = -dy / dist
            py = dx / dist
        else:
            px, py = 0.0, 1.0
        amp = (u2 * 2.0 - 1.0) * min(0.14, 0.22 * dist + 0.03)
        arc_offset[i] = (px * amp, py * amp)

        # Photo/portrait points begin converging immediately; name points sweep in smoothly.
        if pt.group == "name":
            delays[i] = 0.20 + 0.22 * u3
        else:
            delays[i] = 0.20 * u3

    return ChoreographyArrays(
        point_ids=tuple(point_ids),
        groups=tuple(groups),
        start_xy=start_xy,
        end_xy=end_xy,
        end_z=end_z,
        arc_offset=arc_offset,
        delays=delays,
        colors_rgb=colors_rgb,
        intensities=intensities,
    )


def evaluate_frame(
    choreo: ChoreographyArrays,
    time_sec: float,
    reveal_duration: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate point (x, y) positions, uint8 RGB colors, and intensities at time_sec."""
    if len(choreo.point_ids) == 0:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty(0, dtype=np.float32),
        )

    if reveal_duration <= 1e-6 or time_sec >= reveal_duration:
        hold_t = max(0.0, time_sec - reveal_duration)
        shimmer = 0.98 + 0.02 * math.sin(hold_t * 2.4)
        rgb = np.clip(choreo.colors_rgb * shimmer, 0, 255).astype(np.uint8)
        return choreo.end_xy, rgb, choreo.intensities

    global_u = max(0.0, min(1.0, time_sec / reveal_duration))
    span = np.maximum(1e-4, 1.0 - choreo.delays)
    local_u = np.clip((global_u - choreo.delays) / span, 0.0, 1.0)

    # Quintic smootherstep: zero velocity and zero acceleration at start and lock-in.
    s = (local_u**3) * (10.0 - 15.0 * local_u + 6.0 * (local_u**2))
    arc = np.sin(math.pi * s)[:, None]
    s_col = s[:, None]

    xy = choreo.start_xy * (1.0 - s_col) + choreo.end_xy * s_col + choreo.arc_offset * arc

    # Dimmer while scattered, brightening smoothly as points lock into formation.
    brightness = (0.38 + 0.62 * (s**0.85))[:, None]
    rgb = np.clip(choreo.colors_rgb * brightness, 0, 255).astype(np.uint8)
    intensities = choreo.intensities * (0.45 + 0.55 * (s**0.85))
    return xy, rgb, intensities


@dataclass(frozen=True)
class SphereSequenceArrays:
    """3D Fibonacci sphere coordinates and handoff state for Sphere -> Transform -> Hold."""

    groups: tuple[str, ...]
    is_name_mask: np.ndarray
    sphere_xyz: np.ndarray
    sphere_end_xyz: np.ndarray
    sphere_end_rgb: np.ndarray
    sphere_end_int: np.ndarray
    end_xy: np.ndarray
    end_z: np.ndarray
    colors_rgb: np.ndarray
    intensities: np.ndarray
    swirl_vec: np.ndarray
    delays: np.ndarray
    name_x01: np.ndarray
    sphere_radius: float
    omega_y: float = 0.48
    tilt_x: float = 0.22
    cam_dist_start: float = 2.95
    cam_dist_end: float = 2.45
    cinematic_effects: bool = True


def _rotate_and_project_sphere(
    xyz: np.ndarray,
    theta_y: float,
    tilt_x: float,
    cam_dist: float,
    sphere_radius: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rotate 3D sphere points and return projected 2D xy, rotated xyz, depth_rgb, depth_int."""
    cy, sy = math.cos(theta_y), math.sin(theta_y)
    cx, sx = math.cos(tilt_x), math.sin(tilt_x)

    x0 = xyz[:, 0]
    y0 = xyz[:, 1]
    z0 = xyz[:, 2]

    x1 = x0 * cy + z0 * sy
    z1 = -x0 * sy + z0 * cy
    y2 = y0 * cx - z1 * sx
    z2 = y0 * sx + z1 * cx

    persp = cam_dist / np.maximum(0.5, cam_dist - z2)
    px = x1 * persp
    py = y2 * persp + 0.03
    xy_proj = np.stack([px, py], axis=-1).astype(np.float32)
    xyz_rot = np.stack([x1, y2, z2], axis=-1).astype(np.float32)

    depth_01 = np.clip((z2 / max(1e-4, sphere_radius) + 1.0) * 0.5, 0.0, 1.0)
    # Warm amber back hemisphere -> warm white/gold front hemisphere
    back_rgb = np.array([218.0, 125.0, 42.0], dtype=np.float32)
    front_rgb = np.array([255.0, 244.0, 208.0], dtype=np.float32)
    rgb = back_rgb[None, :] + (front_rgb - back_rgb)[None, :] * (depth_01[:, None] ** 1.15)
    intensities = (0.38 + 0.62 * depth_01).astype(np.float32)
    return xy_proj, xyz_rot, rgb, intensities


def build_sphere_choreography(
    result: FormationResult,
    sphere_duration: float,
    cinematic_effects: bool = True,
    transition_style: str = TRANSITION_FLOWING,
) -> SphereSequenceArrays:
    """Build deterministic 3D Fibonacci sphere and unfold trajectories into final formation."""
    n = len(result.points)
    radius = min(result.canvas_aspect * 0.78, 0.50)
    omega_y = 0.48 if cinematic_effects else 0.85
    tilt_x = 0.22
    cam_dist_start = 2.95 if cinematic_effects else 2.5
    cam_dist_end = 2.45 if cinematic_effects else 2.5

    if n == 0:
        e2 = np.empty((0, 2), dtype=np.float32)
        e3 = np.empty((0, 3), dtype=np.float32)
        e1 = np.empty(0, dtype=np.float32)
        return SphereSequenceArrays(
            groups=(),
            is_name_mask=np.empty(0, dtype=bool),
            sphere_xyz=e3,
            sphere_end_xyz=e3,
            sphere_end_rgb=e3,
            sphere_end_int=e1,
            end_xy=e2,
            end_z=e1,
            colors_rgb=e3,
            intensities=e1,
            swirl_vec=e2,
            delays=e1,
            name_x01=e1,
            sphere_radius=radius,
            omega_y=omega_y,
            tilt_x=tilt_x,
            cam_dist_start=cam_dist_start,
            cam_dist_end=cam_dist_end,
            cinematic_effects=cinematic_effects,
        )

    hashes = [_hash_unit_floats(pt.point_id) for pt in result.points]
    if cinematic_effects:
        # Order sphere ranks smoothly by photo vertical/horizontal position so flows stay orderly.
        perm = np.argsort([-pt.y + 0.15 * pt.x for pt in result.points], kind="mergesort")
    else:
        perm = np.argsort([h[0] for h in hashes], kind="mergesort")
    ranks = np.empty(n, dtype=np.float32)
    ranks[perm] = np.arange(n, dtype=np.float32)

    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    y_s = 1.0 - (2.0 * (ranks + 0.5)) / n
    r_xz = np.sqrt(np.maximum(0.0, 1.0 - y_s * y_s))
    phi = ranks * golden_angle
    sphere_xyz = np.stack(
        [radius * r_xz * np.cos(phi), radius * y_s, radius * r_xz * np.sin(phi)],
        axis=-1,
    ).astype(np.float32)

    _, sphere_end_xyz, sphere_end_rgb, sphere_end_int = _rotate_and_project_sphere(
        sphere_xyz,
        theta_y=omega_y * sphere_duration,
        tilt_x=tilt_x,
        cam_dist=cam_dist_end,
        sphere_radius=radius,
    )

    groups = tuple(pt.group for pt in result.points)
    end_xy = np.asarray([(pt.x, pt.y) for pt in result.points], dtype=np.float32)
    end_z = np.asarray([pt.z for pt in result.points], dtype=np.float32)
    colors_rgb = np.asarray([(float(pt.r), float(pt.g), float(pt.b)) for pt in result.points], dtype=np.float32)
    intensities = np.asarray([float(pt.intensity) for pt in result.points], dtype=np.float32)

    photo_xs = [pt.x for pt in result.points if pt.group != "name"] or [0.0]
    photo_ys = [pt.y for pt in result.points if pt.group != "name"] or [0.0]
    px_min, px_max = min(photo_xs), max(photo_xs)
    py_min, py_max = min(photo_ys), max(photo_ys)

    name_xs = [pt.x for pt in result.points if pt.group == "name"]
    nx_min = min(name_xs) if name_xs else 0.0
    nx_max = max(name_xs) if name_xs else 1.0

    swirl_vec = np.empty((n, 2), dtype=np.float32)
    delays = np.empty(n, dtype=np.float32)
    name_x01 = np.zeros(n, dtype=np.float32)

    for i, pt in enumerate(result.points):
        _, u1, u2, u3 = hashes[i]
        sx = float(sphere_end_xyz[i, 0])
        sy = float(sphere_end_xyz[i, 1])
        dx = pt.x - sx
        dy = pt.y - sy
        dist = math.hypot(dx, dy)
        if dist > 1e-5:
            px, py = -dy / dist, dx / dist
        else:
            px, py = 0.0, 1.0

        if cinematic_effects:
            # Coherent arc direction based on horizontal side so neighboring lights flow together.
            side = 1.0 if pt.x >= 0.0 else -1.0
            amp = side * min(0.11, 0.14 * dist + 0.025)
            swirl_vec[i] = (px * amp, py * amp)
            if pt.group == "name":
                name_x01[i] = (pt.x - nx_min) / max(1e-4, nx_max - nx_min)
                delays[i] = 0.0
            else:
                x01 = (pt.x - px_min) / max(1e-4, px_max - px_min)
                y01 = (py_max - pt.y) / max(1e-4, py_max - py_min)
                if transition_style == TRANSITION_WAVE:
                    delays[i] = 0.24 * (0.65 * x01 + 0.35 * y01)
                else:
                    # Flowing Light Stream: smooth center-outward & top-down cascade
                    radial = min(1.0, abs(x01 - 0.5) * 1.4)
                    delays[i] = 0.22 * (0.65 * y01 + 0.35 * radial)
        else:
            amp = (u1 * 2.0 - 1.0) * min(0.16, 0.25 * dist + 0.04)
            swirl_vec[i] = (px * amp + (u2 - 0.5) * 0.06, py * amp)
            delays[i] = (0.20 + 0.20 * u3) if pt.group == "name" else (0.16 * u3)

    return SphereSequenceArrays(
        groups=groups,
        is_name_mask=np.asarray([g == "name" for g in groups], dtype=bool),
        sphere_xyz=sphere_xyz,
        sphere_end_xyz=sphere_end_xyz,
        sphere_end_rgb=sphere_end_rgb,
        sphere_end_int=sphere_end_int,
        end_xy=end_xy,
        end_z=end_z,
        colors_rgb=colors_rgb,
        intensities=intensities,
        swirl_vec=swirl_vec,
        delays=delays,
        name_x01=name_x01,
        sphere_radius=radius,
        omega_y=omega_y,
        tilt_x=tilt_x,
        cam_dist_start=cam_dist_start,
        cam_dist_end=cam_dist_end,
        cinematic_effects=cinematic_effects,
    )


def evaluate_sphere_sequence_frame(
    choreo: SphereSequenceArrays,
    time_sec: float,
    anim_config: AnimationConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Evaluate frame (xy, rgb, intensities, is_sphere_phase) for Sphere -> Transform -> Hold."""
    if len(choreo.groups) == 0:
        return (
            np.empty((0, 2), dtype=np.float32),
            np.empty((0, 3), dtype=np.uint8),
            np.empty(0, dtype=np.float32),
            False,
        )

    t_trans_start = anim_config.sphere_duration
    t_hold_start = t_trans_start + anim_config.transition_duration

    # Scene 1: Immediate glowing sphere with slow rotation & gentle camera push-in
    if time_sec < t_trans_start:
        t_s = max(0.0, time_sec)
        u_s = min(1.0, t_s / max(1e-4, anim_config.sphere_duration))
        push = 0.5 - 0.5 * math.cos(math.pi * u_s)
        cam_dist = choreo.cam_dist_start + (choreo.cam_dist_end - choreo.cam_dist_start) * push
        xy, _, rgb_f, inten = _rotate_and_project_sphere(
            choreo.sphere_xyz,
            theta_y=choreo.omega_y * t_s,
            tilt_x=choreo.tilt_x,
            cam_dist=cam_dist,
            sphere_radius=choreo.sphere_radius,
        )
        rgb = np.clip(rgb_f, 0, 255).astype(np.uint8)
        return xy, rgb, inten, True

    # Scene 3: Clear hold of completed photo & name (with optional gentle color motion)
    if time_sec >= t_hold_start:
        hold_t = max(0.0, time_sec - t_hold_start)
        if choreo.cinematic_effects and anim_config.gentle_color_motion:
            wave = 0.94 + 0.06 * np.sin(hold_t * 2.1 - choreo.end_xy[:, 0] * 2.5)
            rgb = np.clip(choreo.colors_rgb * wave[:, None], 0, 255).astype(np.uint8)
        elif choreo.cinematic_effects:
            rgb = np.clip(choreo.colors_rgb, 0, 255).astype(np.uint8)
        else:
            shimmer = 0.98 + 0.02 * math.sin(hold_t * 2.4)
            rgb = np.clip(choreo.colors_rgb * shimmer, 0, 255).astype(np.uint8)
        return choreo.end_xy, rgb, choreo.intensities, False

    # Scene 2: Transform sphere into photo & name
    global_u = max(0.0, min(1.0, (time_sec - t_trans_start) / max(1e-4, anim_config.transition_duration)))

    if not choreo.cinematic_effects:
        span = np.maximum(1e-4, 1.0 - choreo.delays)
        local_u = np.clip((global_u - choreo.delays) / span, 0.0, 1.0)
        s = (local_u**3) * (10.0 - 15.0 * local_u + 6.0 * (local_u**2))

        x_3d = choreo.sphere_end_xyz[:, 0] * (1.0 - s) + choreo.end_xy[:, 0] * s
        y_3d = choreo.sphere_end_xyz[:, 1] * (1.0 - s) + (choreo.end_xy[:, 1] - 0.03 * (1.0 - s)) * s
        z_3d = choreo.sphere_end_xyz[:, 2] * (1.0 - s) + choreo.end_z * s

        persp = choreo.cam_dist_end / np.maximum(0.5, choreo.cam_dist_end - z_3d)
        arc = np.sin(math.pi * s)[:, None]
        xy = np.stack([x_3d * persp, y_3d * persp + 0.03 * (1.0 - s)], axis=-1) + choreo.swirl_vec * arc

        morph = (s**0.9)[:, None]
        rgb_f = choreo.sphere_end_rgb * (1.0 - morph) + choreo.colors_rgb * morph
        rgb = np.clip(rgb_f, 0, 255).astype(np.uint8)
        inten = choreo.sphere_end_int * (1.0 - s) + choreo.intensities * s
        return xy.astype(np.float32), rgb, inten.astype(np.float32), False

    # Cinematic transition: photo forms cleanly by 0.74, then name reveals left-to-right (0.75..0.98)
    is_name = choreo.is_name_mask
    photo_finish = 0.74
    span = np.maximum(1e-4, photo_finish - choreo.delays)
    local_u = np.clip((global_u - choreo.delays) / span, 0.0, 1.0)

    # Name points glide quietly to rest by 0.65 while dimming out, then light up left-to-right.
    if is_name.any():
        name_pos_u = max(0.0, min(1.0, global_u / 0.65))
        local_u = np.where(is_name, name_pos_u, local_u)

    s = (local_u**3) * (10.0 - 15.0 * local_u + 6.0 * (local_u**2))

    x_3d = choreo.sphere_end_xyz[:, 0] * (1.0 - s) + choreo.end_xy[:, 0] * s
    y_3d = choreo.sphere_end_xyz[:, 1] * (1.0 - s) + (choreo.end_xy[:, 1] - 0.03 * (1.0 - s)) * s
    z_3d = choreo.sphere_end_xyz[:, 2] * (1.0 - s) + choreo.end_z * s

    persp = choreo.cam_dist_end / np.maximum(0.5, choreo.cam_dist_end - z_3d)
    arc = np.sin(math.pi * s)[:, None]
    xy = np.stack([x_3d * persp, y_3d * persp + 0.03 * (1.0 - s)], axis=-1) + choreo.swirl_vec * arc

    morph = (s**0.9)[:, None]
    rgb_f = choreo.sphere_end_rgb * (1.0 - morph) + choreo.colors_rgb * morph
    inten = choreo.sphere_end_int * (1.0 - s) + choreo.intensities * s

    if is_name.any():
        if global_u < 0.75:
            # Fade name dots cleanly out as they reach resting positions below the photo
            name_fade = np.clip(1.0 - global_u / 0.50, 0.0, 1.0)
            inten = np.where(is_name, inten * name_fade, inten)
        else:
            sweep = max(0.0, min(1.0, (global_u - 0.75) / 0.23))
            lu = np.clip((sweep - choreo.name_x01 * 0.80) / 0.20, 0.0, 1.0)
            ls = (lu**3) * (10.0 - 15.0 * lu + 6.0 * (lu**2))
            rgb_f = np.where(is_name[:, None], choreo.colors_rgb, rgb_f)
            inten = np.where(is_name, choreo.intensities * ls, inten)

    rgb = np.clip(rgb_f, 0, 255).astype(np.uint8)
    return xy.astype(np.float32), rgb, inten.astype(np.float32), False


def export_final_points_csv(result: FormationResult) -> str:
    """Export final point IDs and x, y, z coordinates as planning/visualization CSV."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["point_id", "x", "y", "z", "group", "r", "g", "b"])
    for pt in result.points:
        writer.writerow(
            [
                pt.point_id,
                f"{pt.x:.6f}",
                f"{pt.y:.6f}",
                f"{pt.z:.6f}",
                pt.group,
                pt.r,
                pt.g,
                pt.b,
            ]
        )
    return buf.getvalue()
