"""Phase 3/4 local MP4 video renderer for the simulated drone light show.

Renders frames onto a vertical 9:16 dark night-sky backdrop with subtle LED glow
and encodes an H.264 MP4 video locally using imageio + imageio-ffmpeg.
"""

from __future__ import annotations

import os
import tempfile
from typing import Callable

import numpy as np

from src.fireworks import build_firework_show, render_fireworks_overlay
from src.portrait_to_points import FormationResult
from src.show_choreographer import (
    AnimationConfig,
    build_choreography,
    build_sphere_choreography,
    evaluate_frame,
    evaluate_sphere_sequence_frame,
)
from src.sky_renderer import build_night_sky_background, render_light_frame


class VideoExportError(RuntimeError):
    """Raised when local MP4 rendering or encoding fails."""


def render_show_mp4(
    result: FormationResult,
    anim_config: AnimationConfig,
    progress_callback: Callable[[float, str], None] | None = None,
) -> bytes:
    """Render the full animated light show into MP4 bytes locally."""
    if len(result.points) == 0:
        raise VideoExportError("Cannot render MP4: no light points were generated for the formation.")
    if anim_config.total_duration <= 0:
        raise VideoExportError("Total duration must be greater than 0 seconds.")

    if anim_config.enable_sphere_intro:
        if anim_config.sphere_duration <= 0 or anim_config.transition_duration <= 0:
            raise VideoExportError(
                "Sphere duration and transition duration must both be greater than 0 seconds."
            )
        if anim_config.sphere_duration + anim_config.transition_duration >= anim_config.total_duration:
            raise VideoExportError(
                "Sphere + transition durations must be shorter than total duration "
                "so the completed formation can hold."
            )
    else:
        if anim_config.reveal_duration <= 0:
            raise VideoExportError("Reveal time must be greater than 0 seconds.")
        if anim_config.reveal_duration >= anim_config.total_duration:
            raise VideoExportError(
                "Reveal time must be shorter than total duration so the completed formation can hold."
            )
    if anim_config.fps <= 0:
        raise VideoExportError("Frame rate (FPS) must be positive.")

    try:
        import imageio.v2 as imageio
    except ImportError as exc:
        raise VideoExportError(
            "Video export requires 'imageio' and 'imageio-ffmpeg'. "
            "Install dependencies from requirements.txt."
        ) from exc

    width = result.canvas_width_px - (result.canvas_width_px % 2)
    height = result.canvas_height_px - (result.canvas_height_px % 2)

    total_frames = max(2, round(anim_config.total_duration * anim_config.fps))
    sky_rgb_f = build_night_sky_background(
        width,
        height,
        with_horizon=bool(anim_config.enable_sphere_intro and anim_config.cinematic_effects),
        sky_darkness=result.sky_darkness,
    )

    if anim_config.enable_sphere_intro:
        sphere_choreo = build_sphere_choreography(
            result,
            sphere_duration=anim_config.sphere_duration,
            cinematic_effects=anim_config.cinematic_effects,
            transition_style=anim_config.transition_style,
        )
        is_name_mask = np.asarray([g == "name" for g in sphere_choreo.groups], dtype=bool)
        all_photo_mask = np.zeros(len(sphere_choreo.groups), dtype=bool)
        fw_window_start = anim_config.sphere_duration + anim_config.transition_duration * 0.78
    else:
        choreo = build_choreography(result)
        is_name_mask = np.asarray([g == "name" for g in choreo.groups], dtype=bool)
        fw_window_start = anim_config.reveal_duration * 0.85

    fireworks_bursts = (
        build_firework_show(
            result=result,
            window_start=fw_window_start,
            total_duration=anim_config.total_duration,
            color_style=anim_config.fireworks_color,
            photo_palette=result.color_mode,
        )
        if anim_config.enable_fireworks
        else ()
    )

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(tmp_fd)

    try:
        try:
            writer = imageio.get_writer(
                tmp_path,
                fps=anim_config.fps,
                codec="libx264",
                pixelformat="yuv420p",
                macro_block_size=1,
                ffmpeg_params=["-preset", "fast", "-movflags", "+faststart"],
            )
        except Exception as exc:
            raise VideoExportError(
                f"Failed to initialize local MP4 encoder (ffmpeg/libx264): {exc}"
            ) from exc

        try:
            for frame_idx in range(total_frames):
                t_sec = frame_idx / anim_config.fps
                if anim_config.enable_sphere_intro:
                    xy, rgb, intensities, is_sphere = evaluate_sphere_sequence_frame(
                        choreo=sphere_choreo,
                        time_sec=t_sec,
                        anim_config=anim_config,
                    )
                    frame_arr = render_light_frame(
                        sky_rgb_f=sky_rgb_f,
                        xy=xy,
                        rgb=rgb,
                        intensities=intensities,
                        is_name_mask=all_photo_mask if is_sphere else is_name_mask,
                        photo_point_count=(
                            len(result.points) if is_sphere else result.portrait_point_count
                        ),
                        glow_strength=result.glow_strength,
                    )
                else:
                    xy, rgb, intensities = evaluate_frame(
                        choreo=choreo,
                        time_sec=t_sec,
                        reveal_duration=anim_config.reveal_duration,
                    )
                    frame_arr = render_light_frame(
                        sky_rgb_f=sky_rgb_f,
                        xy=xy,
                        rgb=rgb,
                        intensities=intensities,
                        is_name_mask=is_name_mask,
                        photo_point_count=result.portrait_point_count,
                        glow_strength=result.glow_strength,
                    )
                if fireworks_bursts:
                    frame_arr = render_fireworks_overlay(
                        frame_rgb=frame_arr,
                        bursts=fireworks_bursts,
                        time_sec=t_sec,
                        intensity=anim_config.fireworks_intensity,
                        canvas_aspect=result.canvas_aspect,
                    )
                writer.append_data(frame_arr)

                if progress_callback is not None and (
                    frame_idx == 0 or (frame_idx + 1) % 5 == 0 or frame_idx + 1 == total_frames
                ):
                    frac = (frame_idx + 1) / total_frames
                    progress_callback(
                        frac * 0.95,
                        f"Rendering frame {frame_idx + 1} / {total_frames}...",
                    )
        except Exception as exc:
            raise VideoExportError(f"Error during video frame rendering or encoding: {exc}") from exc
        finally:
            writer.close()

        if progress_callback is not None:
            progress_callback(1.0, "MP4 export complete.")

        with open(tmp_path, "rb") as f:
            mp4_bytes = f.read()
        if not mp4_bytes:
            raise VideoExportError("Encoded MP4 file was empty.")
        return mp4_bytes
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
