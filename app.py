"""Guided 3-step Streamlit app for Photo & Portrait Drone Light Show Simulator.

Workflow:
1. Photo & Name: choose formation mode, upload photo, enter name, crop/zoom.
2. Style & Preview: choose one-click style preset or customize, view side-by-side preview.
3. Generate & Download: render vertical 9:16 MP4, preview, and download MP4 + CSV.

All processing runs strictly locally with zero external APIs or flight-control code.
"""

from __future__ import annotations

import hashlib
import io
import math
import re

import streamlit as st
from PIL import Image

from src.fireworks import (
    FIREWORKS_COLORS,
    FIREWORKS_GOLD,
    FIREWORKS_MULTI,
)
from src.foreground_isolator import (
    CutoutResult,
    ForegroundIsolationError,
    isolate_portrait_foreground,
    render_checkerboard_preview,
)
from src.portrait_to_points import (
    MODE_FULL_PHOTO,
    MODE_PORTRAIT_CUTOUT,
    FormationConfig,
    FormationResult,
    generate_formation,
    load_and_inspect_portrait,
    render_cropped_source_preview,
    render_formation_preview,
)
from src.show_choreographer import (
    TRANSITION_FLOWING,
    TRANSITION_WAVE,
    AnimationConfig,
    export_final_points_csv,
)
from src.video_renderer import VideoExportError, render_show_mp4

STEPS: tuple[str, ...] = (
    "1. Photo & Name",
    "2. Style & Preview",
    "3. Generate & Download",
)

PHOTO_DENSITY_PRESETS: tuple[tuple[str, int], ...] = (
    ("Draft (2,400)", 2400),
    ("Standard (4,800)", 4800),
    ("High (8,000)", 8000),
    ("Ultra (12,000)", 12000),
)

STYLE_PRESETS: dict[str, dict[str, object]] = {
    "Warm Gold": {
        "subtitle": "Warm gold/champagne lights, gentle glow, subtle fireworks",
        "cfg_color_mode": "Warm Gold & White",
        "cfg_light_brightness": 1.35,
        "cfg_shadow_lift": 1.40,
        "cfg_glow_strength": 1.15,
        "cfg_sky_darkness": 1.00,
        "cfg_enable_fireworks": True,
        "cfg_fireworks_intensity": 0.65,
        "cfg_fireworks_color": FIREWORKS_GOLD,
    },
    "Cinematic Night": {
        "subtitle": "Darker sky, warm-white lights, restrained glow, minimal fireworks",
        "cfg_color_mode": "Warm Gold & White",
        "cfg_light_brightness": 1.50,
        "cfg_shadow_lift": 1.30,
        "cfg_glow_strength": 0.70,
        "cfg_sky_darkness": 1.35,
        "cfg_enable_fireworks": True,
        "cfg_fireworks_intensity": 0.35,
        "cfg_fireworks_color": FIREWORKS_GOLD,
    },
    "Celebration": {
        "subtitle": "Festive multicolor lights and stronger simulated fireworks",
        "cfg_color_mode": "Cyan & Magenta Glow",
        "cfg_light_brightness": 1.45,
        "cfg_shadow_lift": 1.50,
        "cfg_glow_strength": 1.25,
        "cfg_sky_darkness": 0.95,
        "cfg_enable_fireworks": True,
        "cfg_fireworks_intensity": 1.05,
        "cfg_fireworks_color": FIREWORKS_MULTI,
    },
}

PRESET_CONTROLLED_KEYS: tuple[str, ...] = (
    "cfg_color_mode",
    "cfg_light_brightness",
    "cfg_shadow_lift",
    "cfg_glow_strength",
    "cfg_sky_darkness",
    "cfg_enable_fireworks",
    "cfg_fireworks_intensity",
    "cfg_fireworks_color",
)

DEFAULT_STATE: dict[str, object] = {
    "cfg_step": 1,
    "cfg_photo_bytes": None,
    "cfg_photo_name": None,
    "cfg_photo_size": 0,
    "cfg_photo_hash": "",
    "cfg_formation_mode": MODE_FULL_PHOTO,
    "cfg_show_name": "",
    "cfg_zoom": 1.0,
    "cfg_crop_x": 0.5,
    "cfg_crop_y": 0.45,
    "cfg_point_count_full": 2400,
    "cfg_point_count_cutout": 600,
    "cfg_portrait_size_full": 0.68,
    "cfg_portrait_size_cutout": 0.62,
    "cfg_name_gap_full": 0.08,
    "cfg_name_gap_cutout": 0.10,
    "cfg_contrast_full": 1.10,
    "cfg_contrast_cutout": 1.20,
    "cfg_contrast_threshold": 110,
    "cfg_invert_brightness": False,
    "cfg_point_spacing": 0.012,
    "cfg_remove_background": True,
    "cfg_color_mode": "Original Photo Colors",
    "cfg_light_brightness": 1.35,
    "cfg_shadow_lift": 1.45,
    "cfg_glow_strength": 1.00,
    "cfg_sky_darkness": 1.00,
    "cfg_enable_fireworks": True,
    "cfg_fireworks_intensity": 0.75,
    "cfg_fireworks_color": FIREWORKS_GOLD,
    "cfg_resolution": "1080x1920 (9:16 Vertical Full HD)",
    "cfg_total_duration": 10.0,
    "cfg_fps": 30,
    "cfg_enable_sphere_intro": True,
    "cfg_sphere_duration": 2.5,
    "cfg_transition_duration": 5.0,
    "cfg_reveal_duration": 7.0,
    "cfg_cinematic_effects": True,
    "cfg_transition_style": TRANSITION_FLOWING,
    "cfg_gentle_color_motion": True,
}


def _init_session_state() -> None:
    """Initialize persistent session state defaults once."""
    for k, v in DEFAULT_STATE.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _set_photo_density(count: int) -> None:
    """Apply a photo point-count preset without altering crop or style."""
    st.session_state["cfg_point_count_full"] = int(count)
    st.session_state.pop("generated_video", None)


def _apply_preset(preset_name: str) -> None:
    """Apply a style preset without changing photo, name, crop, mode, or point count."""
    preset = STYLE_PRESETS[preset_name]
    for k in PRESET_CONTROLLED_KEYS:
        st.session_state[k] = preset[k]
    st.session_state.pop("generated_video", None)


def _detect_active_style() -> str:
    """Return matching preset name or 'Custom' if any preset-controlled setting differs."""
    for name, preset in STYLE_PRESETS.items():
        matches = True
        for k in PRESET_CONTROLLED_KEYS:
            cur = st.session_state[k]
            target = preset[k]
            if isinstance(target, float):
                if not math.isclose(float(cur), target, abs_tol=1e-3):
                    matches = False
                    break
            elif cur != target:
                matches = False
                break
        if matches:
            return name
    return "Custom"


def _set_step(step: int) -> None:
    """Navigate cleanly to step 1, 2, or 3."""
    st.session_state["cfg_step"] = max(1, min(3, int(step)))


@st.cache_data(show_spinner=False)
def _inspect_transparency(image_bytes: bytes) -> bool:
    """Detect whether uploaded image bytes already include a transparent background."""
    _, has_transparent_bg = load_and_inspect_portrait(image_bytes)
    return has_transparent_bg


@st.cache_data(show_spinner=False)
def _isolate_foreground_cached(image_bytes: bytes) -> tuple[CutoutResult, bytes]:
    """Run local foreground isolation and render a checkerboard cutout preview."""
    cutout = isolate_portrait_foreground(image_bytes)
    checker_png = render_checkerboard_preview(cutout.cutout_png_bytes)
    return cutout, checker_png


@st.cache_data(show_spinner=False)
def _build_cropped_preview(
    image_bytes: bytes,
    zoom: float,
    crop_x: float,
    crop_y: float,
) -> bytes:
    """Render cropped source photo PNG bytes for side-by-side preview."""
    return render_cropped_source_preview(image_bytes, zoom=zoom, crop_x=crop_x, crop_y=crop_y)


@st.cache_data(show_spinner=False)
def _build_formation_and_preview(
    image_bytes: bytes,
    show_name: str,
    config: FormationConfig,
    face_box_norm: tuple[float, float, float, float] | None,
) -> tuple[FormationResult, bytes]:
    """Compute deterministic formation points and PNG preview bytes."""
    result = generate_formation(
        image_bytes=image_bytes,
        show_name=show_name,
        config=config,
        face_box_norm=face_box_norm,
    )
    preview_img = render_formation_preview(result)
    buf = io.BytesIO()
    preview_img.save(buf, format="PNG")
    return result, buf.getvalue()


def _safe_filename_slug(name: str) -> str:
    """Create a filesystem-safe filename prefix from the entered show name."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name.strip()).strip("_")
    return cleaned or "portrait_drone_show"


def _normalize_face_box(
    cutout_png_bytes: bytes,
    face_box: tuple[int, int, int, int] | None,
) -> tuple[float, float, float, float] | None:
    """Convert pixel face bounding box into normalized [0, 1] cutout coordinates."""
    if face_box is None:
        return None
    with Image.open(io.BytesIO(cutout_png_bytes)) as img:
        w, h = img.size
    if w <= 0 or h <= 0:
        return None
    fx, fy, fw, fh = face_box
    return (fx / w, fy / h, fw / w, fh / h)


def _resolve_formation_inputs() -> tuple[bytes | None, bool | None, tuple[float, float, float, float] | None, CutoutResult | None, bytes | None]:
    """Prepare formation input bytes (applying local cutout when in Portrait Cutout Mode)."""
    raw_bytes: bytes | None = st.session_state["cfg_photo_bytes"]
    if raw_bytes is None:
        return None, None, None, None, None

    if st.session_state["cfg_formation_mode"] == MODE_FULL_PHOTO:
        return raw_bytes, False, None, None, None

    raw_has_alpha = _inspect_transparency(raw_bytes)
    if raw_has_alpha or st.session_state["cfg_remove_background"]:
        try:
            cutout, checker_png = _isolate_foreground_cached(raw_bytes)
            face_norm = _normalize_face_box(cutout.cutout_png_bytes, cutout.face_box)
            return cutout.cutout_png_bytes, True, face_norm, cutout, checker_png
        except ForegroundIsolationError:
            return raw_bytes, False, None, None, None

    return raw_bytes, False, None, None, None


def _build_configs_from_state(effective_has_alpha: bool | None) -> tuple[FormationConfig, AnimationConfig]:
    """Construct FormationConfig and AnimationConfig directly from session state."""
    is_full = st.session_state["cfg_formation_mode"] == MODE_FULL_PHOTO
    total_dur = float(st.session_state["cfg_total_duration"])

    if is_full:
        point_count = int(st.session_state["cfg_point_count_full"])
        portrait_size = float(st.session_state["cfg_portrait_size_full"])
        name_gap = float(st.session_state["cfg_name_gap_full"])
        contrast = float(st.session_state["cfg_contrast_full"])
        zoom = float(st.session_state["cfg_zoom"])
        crop_x = float(st.session_state["cfg_crop_x"])
        crop_y = float(st.session_state["cfg_crop_y"])
        light_brightness = float(st.session_state["cfg_light_brightness"])
        shadow_lift = float(st.session_state["cfg_shadow_lift"])
        contrast_threshold = 110
        invert_brightness = False
        point_spacing = 0.012
    else:
        point_count = int(st.session_state["cfg_point_count_cutout"])
        portrait_size = float(st.session_state["cfg_portrait_size_cutout"])
        name_gap = float(st.session_state["cfg_name_gap_cutout"])
        contrast = float(st.session_state["cfg_contrast_cutout"])
        zoom = 1.0
        crop_x = 0.5
        crop_y = 0.5
        light_brightness = float(st.session_state["cfg_light_brightness"])
        shadow_lift = float(st.session_state["cfg_shadow_lift"])
        if effective_has_alpha is True:
            contrast_threshold = 110
            invert_brightness = False
        else:
            contrast_threshold = int(st.session_state["cfg_contrast_threshold"])
            invert_brightness = bool(st.session_state["cfg_invert_brightness"])
        point_spacing = float(st.session_state["cfg_point_spacing"])

    # Clamp animation timings cleanly so total always fits selected total_duration
    enable_sphere = bool(st.session_state["cfg_enable_sphere_intro"])
    max_sphere = max(0.5, round(total_dur - 1.5, 1))
    sphere_dur = min(float(st.session_state["cfg_sphere_duration"]), max_sphere)
    max_trans = max(0.8, round(total_dur - sphere_dur - 0.5, 1))
    trans_dur = min(float(st.session_state["cfg_transition_duration"]), max_trans)

    max_reveal = max(1.5, round(total_dur - 0.5, 1))
    reveal_dur = (
        sphere_dur + trans_dur
        if enable_sphere
        else min(float(st.session_state["cfg_reveal_duration"]), max_reveal)
    )

    formation_config = FormationConfig(
        formation_mode=str(st.session_state["cfg_formation_mode"]),
        point_count=point_count,
        contrast=contrast,
        contrast_threshold=contrast_threshold,
        invert_brightness=invert_brightness,
        portrait_size=portrait_size,
        point_spacing=point_spacing,
        name_gap=name_gap,
        color_mode=str(st.session_state["cfg_color_mode"]),
        resolution=str(st.session_state["cfg_resolution"]),
        zoom=zoom,
        crop_x=crop_x,
        crop_y=crop_y,
        light_brightness=light_brightness,
        shadow_lift=shadow_lift,
        glow_strength=float(st.session_state["cfg_glow_strength"]),
        sky_darkness=float(st.session_state["cfg_sky_darkness"]),
    )
    anim_config = AnimationConfig(
        total_duration=total_dur,
        reveal_duration=reveal_dur,
        fps=int(st.session_state["cfg_fps"]),
        enable_sphere_intro=enable_sphere,
        sphere_duration=sphere_dur,
        transition_duration=trans_dur,
        cinematic_effects=bool(st.session_state["cfg_cinematic_effects"]) if enable_sphere else False,
        transition_style=str(st.session_state["cfg_transition_style"]),
        gentle_color_motion=bool(st.session_state["cfg_gentle_color_motion"]) if enable_sphere else False,
        enable_fireworks=bool(st.session_state["cfg_enable_fireworks"]),
        fireworks_intensity=float(st.session_state["cfg_fireworks_intensity"]),
        fireworks_color=str(st.session_state["cfg_fireworks_color"]),
    )
    return formation_config, anim_config


def _current_render_signature(config: FormationConfig, anim_config: AnimationConfig) -> tuple | None:
    """Unique signature of all inputs affecting MP4 output."""
    if st.session_state["cfg_photo_bytes"] is None:
        return None
    return (
        "ui_v3_presets",
        st.session_state["cfg_photo_hash"],
        st.session_state["cfg_photo_name"],
        st.session_state["cfg_show_name"].strip(),
        bool(st.session_state["cfg_remove_background"]),
        config,
        anim_config,
    )


def _render_stepper_header() -> None:
    """Render visible 3-step progress bar and step navigation buttons."""
    step = int(st.session_state["cfg_step"])
    st.progress(step / 3.0, text=f"Step {step} of 3 — {STEPS[step - 1]}")

    cols = st.columns(3)
    for idx, label in enumerate(STEPS, start=1):
        with cols[idx - 1]:
            btn_type = "primary" if step == idx else "secondary"
            if st.button(label, key=f"nav_step_{idx}", type=btn_type, width="stretch"):
                _set_step(idx)
                st.rerun()


def _render_step_1_photo_and_name() -> None:
    """Step 1: Choose mode, upload photo, enter name, crop/zoom, and live preview."""
    st.subheader("Step 1 — Photo & Name")
    st.caption(
        "Upload a photo, choose how the lights represent it, and enter the name to display below."
    )

    col_left, col_right = st.columns([1.05, 0.95], gap="large")

    with col_left:
        mode = st.radio(
            "Formation Mode",
            options=[MODE_FULL_PHOTO, MODE_PORTRAIT_CUTOUT],
            index=[MODE_FULL_PHOTO, MODE_PORTRAIT_CUTOUT].index(
                st.session_state["cfg_formation_mode"]
            ),
            horizontal=True,
            help=(
                "Full Photo Pixel Mode keeps the whole photo and background on a light grid. "
                "Portrait Cutout Mode isolates the person on a transparent background."
            ),
        )
        st.session_state["cfg_formation_mode"] = mode

        uploaded = st.file_uploader(
            "Upload your photo",
            type=["png", "jpg", "jpeg", "webp"],
            help="Processed 100% locally on your computer (PNG, JPG, JPEG, WEBP).",
        )
        if uploaded is not None:
            new_bytes = uploaded.getvalue()
            new_hash = hashlib.sha256(new_bytes).hexdigest()[:16]
            if (
                new_hash != st.session_state["cfg_photo_hash"]
                or uploaded.name != st.session_state["cfg_photo_name"]
            ):
                st.session_state["cfg_photo_bytes"] = new_bytes
                st.session_state["cfg_photo_name"] = uploaded.name
                st.session_state["cfg_photo_size"] = uploaded.size
                st.session_state["cfg_photo_hash"] = new_hash
                st.session_state.pop("generated_video", None)

        show_name = st.text_input(
            "Name below the photo",
            value=str(st.session_state["cfg_show_name"]),
            placeholder="e.g., Elena",
            help="Exact spelling appears as separate glowing lights beneath the photo.",
        )
        st.session_state["cfg_show_name"] = show_name

        if mode == MODE_FULL_PHOTO:
            zoom = st.slider(
                "Photo Zoom",
                min_value=1.0,
                max_value=3.0,
                value=float(st.session_state["cfg_zoom"]),
                step=0.1,
                format="%.1fx",
                help="Zoom closer onto the person so more drone lights cover their face and hair.",
            )
            st.session_state["cfg_zoom"] = zoom

            cur_pts = int(st.session_state["cfg_point_count_full"])
            st.markdown("**Photo Detail Density** *(name lights are added separately)*")
            d_cols = st.columns(len(PHOTO_DENSITY_PRESETS))
            for d_col, (d_label, d_val) in zip(d_cols, PHOTO_DENSITY_PRESETS):
                with d_col:
                    st.button(
                        d_label,
                        key=f"density_btn_{d_val}",
                        type="primary" if cur_pts == d_val else "secondary",
                        on_click=_set_photo_density,
                        args=(d_val,),
                        width="stretch",
                    )
            if cur_pts not in {v for _, v in PHOTO_DENSITY_PRESETS}:
                st.caption(f"Current custom count: `{cur_pts:,}` photo lights (adjust in Advanced settings).")
            st.caption(
                "Higher point counts show finer detail, but video generation takes longer "
                "(measured 10s @ 30 FPS at 1080×1920: ~38s at 2,400 pts vs ~94s at 12,000 pts)."
            )
        else:
            rem_bg = st.checkbox(
                "Remove background automatically",
                value=bool(st.session_state["cfg_remove_background"]),
                help=(
                    "Isolates the subject locally using MediaPipe Selfie Multiclass "
                    "(one-time ~16.4 MB model in ./models/) with offline OpenCV GrabCut fallback."
                ),
            )
            st.session_state["cfg_remove_background"] = rem_bg

        with st.expander("Advanced settings (crop position, point count & framing)", expanded=False):
            if mode == MODE_FULL_PHOTO:
                crop_disabled = float(st.session_state["cfg_zoom"]) <= 1.01
                st.session_state["cfg_crop_x"] = st.slider(
                    "Horizontal Crop Position",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(st.session_state["cfg_crop_x"]),
                    step=0.05,
                    disabled=crop_disabled,
                    help="0.0 = left, 0.5 = center, 1.0 = right (active when Zoom > 1.0x).",
                )
                st.session_state["cfg_crop_y"] = st.slider(
                    "Vertical Crop Position",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(st.session_state["cfg_crop_y"]),
                    step=0.05,
                    disabled=crop_disabled,
                    help="0.0 = top, 0.5 = center, 1.0 = bottom (active when Zoom > 1.0x).",
                )
                st.session_state["cfg_point_count_full"] = st.slider(
                    "Photo Light Count",
                    min_value=400,
                    max_value=12000,
                    value=int(st.session_state["cfg_point_count_full"]),
                    step=200,
                    help="More photo lights improve image detail (up to 12,000); name lights are added separately.",
                )
                st.session_state["cfg_portrait_size_full"] = st.slider(
                    "Photo Size in Frame",
                    min_value=0.30,
                    max_value=0.85,
                    value=float(st.session_state["cfg_portrait_size_full"]),
                    step=0.02,
                )
                st.session_state["cfg_name_gap_full"] = st.slider(
                    "Space Between Photo & Name",
                    min_value=0.02,
                    max_value=0.30,
                    value=float(st.session_state["cfg_name_gap_full"]),
                    step=0.02,
                )
                st.session_state["cfg_contrast_full"] = st.slider(
                    "Photo Contrast",
                    min_value=0.6,
                    max_value=2.0,
                    value=float(st.session_state["cfg_contrast_full"]),
                    step=0.05,
                )
            else:
                st.session_state["cfg_point_count_cutout"] = st.slider(
                    "Portrait Light Count",
                    min_value=100,
                    max_value=2500,
                    value=int(st.session_state["cfg_point_count_cutout"]),
                    step=50,
                )
                st.session_state["cfg_portrait_size_cutout"] = st.slider(
                    "Portrait Size in Frame",
                    min_value=0.30,
                    max_value=0.85,
                    value=float(st.session_state["cfg_portrait_size_cutout"]),
                    step=0.02,
                )
                st.session_state["cfg_name_gap_cutout"] = st.slider(
                    "Space Between Portrait & Name",
                    min_value=0.02,
                    max_value=0.30,
                    value=float(st.session_state["cfg_name_gap_cutout"]),
                    step=0.02,
                )
                st.session_state["cfg_point_spacing"] = st.slider(
                    "Minimum Point Spacing",
                    min_value=0.005,
                    max_value=0.045,
                    value=float(st.session_state["cfg_point_spacing"]),
                    step=0.001,
                    format="%.3f",
                )
                st.session_state["cfg_contrast_cutout"] = st.slider(
                    "Portrait Contrast",
                    min_value=0.5,
                    max_value=2.5,
                    value=float(st.session_state["cfg_contrast_cutout"]),
                    step=0.05,
                )
                st.session_state["cfg_contrast_threshold"] = st.slider(
                    "Brightness Cutoff (if background is kept)",
                    min_value=0,
                    max_value=255,
                    value=int(st.session_state["cfg_contrast_threshold"]),
                    step=5,
                )
                st.session_state["cfg_invert_brightness"] = st.checkbox(
                    "Invert Brightness (for bright backgrounds)",
                    value=bool(st.session_state["cfg_invert_brightness"]),
                )

    # Re-resolve inputs and configs after Step 1 controls so live preview reflects changes immediately
    formation_input_bytes, effective_has_alpha, face_box_norm, cutout_result, checker_png = (
        _resolve_formation_inputs()
    )
    config, _ = _build_configs_from_state(effective_has_alpha)

    with col_right:
        raw_bytes = st.session_state["cfg_photo_bytes"]
        if raw_bytes is not None and formation_input_bytes is not None:
            if mode == MODE_FULL_PHOTO:
                cropped_png = _build_cropped_preview(
                    raw_bytes,
                    zoom=config.zoom,
                    crop_x=config.crop_x,
                    crop_y=config.crop_y,
                )
                st.image(
                    cropped_png,
                    caption="Cropped Original Photo",
                    width=360,
                )
            else:
                if checker_png is not None and cutout_result is not None:
                    st.image(
                        checker_png,
                        caption=f"Cropped Original Photo (Cutout: {cutout_result.method_used})",
                        width=360,
                    )
                else:
                    st.image(
                        raw_bytes,
                        caption="Cropped Original Photo",
                        width=360,
                    )
                    if st.session_state["cfg_remove_background"]:
                        st.warning(
                            "Automatic background removal could not isolate a cutout; "
                            "you can upload a transparent PNG or adjust Brightness Cutoff in Advanced settings."
                        )

            result, preview_png = _build_formation_and_preview(
                image_bytes=formation_input_bytes,
                show_name=str(st.session_state["cfg_show_name"]),
                config=config,
                face_box_norm=face_box_norm,
            )
            st.image(
                preview_png,
                caption="Live Drone-Light Preview — updates with settings",
                width=360,
            )

            if not str(st.session_state["cfg_show_name"]).strip():
                st.caption(
                    "Tip: Enter a name in the field on the left to preview glowing name lights beneath the photo."
                )

            active_style = _detect_active_style()
            if result.formation_mode == MODE_FULL_PHOTO:
                st.caption(
                    f"`{result.grid_cols} × {result.grid_rows}` grid (`{result.portrait_point_count}` photo + "
                    f"`{result.name_point_count}` name lights) | Style: `{active_style}`. "
                    "Sphere rotation, transitions, and fireworks are video-only effects applied in Step 3."
                )
            else:
                st.caption(
                    f"`{result.portrait_point_count}` cutout lights + `{result.name_point_count}` name lights | "
                    f"Style: `{active_style}`. Sphere rotation, transitions, and fireworks are video-only effects applied in Step 3."
                )
        else:
            st.info(
                "Upload a photo on the left to see the **Cropped Original Photo** and "
                "**Live Drone-Light Preview — updates with settings** here."
            )

    st.divider()
    nav_l, nav_r = st.columns([1, 1])
    with nav_r:
        if st.button(
            "Next: Style & Preview →",
            type="primary",
            disabled=st.session_state["cfg_photo_bytes"] is None,
            width="stretch",
        ):
            _set_step(2)
            st.rerun()


def _render_step_2_style_and_preview(
    formation_input_bytes: bytes | None,
    effective_has_alpha: bool | None,
    face_box_norm: tuple[float, float, float, float] | None,
) -> None:
    """Step 2: One-click style presets, side-by-side preview, and basic/advanced style controls."""
    st.subheader("Step 2 — Style & Preview")

    active_style = _detect_active_style()
    st.markdown(f"**Current Style:** `{active_style}`")

    # One-click style preset cards
    preset_cols = st.columns(3)
    for col, (preset_name, meta) in zip(preset_cols, STYLE_PRESETS.items()):
        with col:
            with st.container(border=True):
                is_active = active_style == preset_name
                st.markdown(f"**{preset_name}**" + ("  *(Active)*" if is_active else ""))
                st.caption(str(meta["subtitle"]))
                st.button(
                    f"Use {preset_name}",
                    key=f"preset_btn_{preset_name}",
                    type="primary" if is_active else "secondary",
                    on_click=_apply_preset,
                    args=(preset_name,),
                    width="stretch",
                )

    st.divider()

    # Basic style controls (always visible)
    c1, c2, c3 = st.columns(3)
    with c1:
        palette_options = [
            "Original Photo Colors",
            "Warm Gold & White",
            "Cyan & Magenta Glow",
        ]
        st.session_state["cfg_color_mode"] = st.selectbox(
            "Light Color Palette",
            options=palette_options,
            index=palette_options.index(str(st.session_state["cfg_color_mode"])),
            help="Changes the light colors used for the photo formation.",
        )
    with c2:
        st.session_state["cfg_light_brightness"] = st.slider(
            "Light Brightness",
            min_value=0.70,
            max_value=2.20,
            value=float(st.session_state["cfg_light_brightness"]),
            step=0.05,
            help="Brightens drone lights while protecting highlights from turning pure white.",
        )
    with c3:
        st.session_state["cfg_enable_fireworks"] = st.checkbox(
            "Simulated Fireworks",
            value=bool(st.session_state["cfg_enable_fireworks"]),
            help="Adds small staggered firework bursts in open sky beside/above the photo.",
        )

    with st.expander("Advanced settings (shadow lift, glow, sky & individual effects)", expanded=False):
        a1, a2 = st.columns(2)
        with a1:
            st.session_state["cfg_shadow_lift"] = st.slider(
                "Shadow Lift (Gamma)",
                min_value=1.00,
                max_value=2.50,
                value=float(st.session_state["cfg_shadow_lift"]),
                step=0.05,
                help="Gently brightens darker face and hair details.",
            )
            st.session_state["cfg_glow_strength"] = st.slider(
                "Glow Strength",
                min_value=0.50,
                max_value=1.40,
                value=float(st.session_state["cfg_glow_strength"]),
                step=0.05,
                help="Controls the soft halo around each drone light.",
            )
            st.session_state["cfg_sky_darkness"] = st.slider(
                "Sky Darkness",
                min_value=0.75,
                max_value=1.50,
                value=float(st.session_state["cfg_sky_darkness"]),
                step=0.05,
                help="Higher values create a deeper, darker night-sky backdrop.",
            )
        with a2:
            if st.session_state["cfg_enable_fireworks"]:
                st.session_state["cfg_fireworks_intensity"] = st.slider(
                    "Fireworks Intensity",
                    min_value=0.30,
                    max_value=1.20,
                    value=float(st.session_state["cfg_fireworks_intensity"]),
                    step=0.05,
                )
                fw_opts = list(FIREWORKS_COLORS)
                st.session_state["cfg_fireworks_color"] = st.selectbox(
                    "Fireworks Color",
                    options=fw_opts,
                    index=fw_opts.index(str(st.session_state["cfg_fireworks_color"])),
                )
            st.session_state["cfg_enable_sphere_intro"] = st.checkbox(
                "Sphere → Photo Opening",
                value=bool(st.session_state["cfg_enable_sphere_intro"]),
                help="Starts on a rotating 3D drone sphere that transforms into your photo.",
            )
            if st.session_state["cfg_enable_sphere_intro"]:
                st.session_state["cfg_cinematic_effects"] = st.checkbox(
                    "Cinematic Effects (horizon, push-in, L→R name reveal)",
                    value=bool(st.session_state["cfg_cinematic_effects"]),
                )
                if st.session_state["cfg_cinematic_effects"]:
                    ts_opts = [TRANSITION_FLOWING, TRANSITION_WAVE]
                    st.session_state["cfg_transition_style"] = st.selectbox(
                        "Transition Style",
                        options=ts_opts,
                        index=ts_opts.index(str(st.session_state["cfg_transition_style"])),
                    )
                    st.session_state["cfg_gentle_color_motion"] = st.checkbox(
                        "Gentle Color Movement",
                        value=bool(st.session_state["cfg_gentle_color_motion"]),
                    )

    # Refresh configs after Step 2 edits so preview matches immediately
    new_style = _detect_active_style()
    if new_style != active_style:
        st.rerun()

    config, _ = _build_configs_from_state(effective_has_alpha)

    if formation_input_bytes is None:
        st.warning("No photo uploaded yet. Go back to Step 1 to upload a photo.")
    else:
        result, preview_png = _build_formation_and_preview(
            image_bytes=formation_input_bytes,
            show_name=str(st.session_state["cfg_show_name"]),
            config=config,
            face_box_norm=face_box_norm,
        )

        st.divider()
        src_col, prev_col = st.columns([1, 1], gap="large")
        with src_col:
            if config.formation_mode == MODE_FULL_PHOTO:
                cropped_png = _build_cropped_preview(
                    formation_input_bytes,
                    zoom=config.zoom,
                    crop_x=config.crop_x,
                    crop_y=config.crop_y,
                )
                cap = (
                    f"Cropped Source Photo ({config.zoom:.1f}x)"
                    if config.zoom > 1.01
                    else "Source Photo"
                )
                st.image(cropped_png, caption=cap, width=360)
            else:
                st.image(
                    st.session_state["cfg_photo_bytes"],
                    caption=f"Source Photo: {st.session_state['cfg_photo_name']}",
                    width=360,
                )
        with prev_col:
            st.image(
                preview_png,
                caption="Drone-Light Preview (9:16 Night Sky)",
                width=380,
            )

        if result.formation_mode == MODE_FULL_PHOTO:
            st.caption(
                f"Low-resolution drone-light representation (`{result.grid_cols} × {result.grid_rows}` "
                f"grid = `{result.portrait_point_count}` photo lights + `{result.name_point_count}` name lights). "
                "Higher video resolution sharpens the dots, while more points and tighter zoom improve detail. "
                "Sphere opening, transitions, and fireworks are video-only effects rendered in Step 3."
            )
        else:
            st.caption(
                f"Portrait Cutout Formation (`{result.portrait_point_count}` portrait lights + "
                f"`{result.name_point_count}` name lights). "
                "Sphere opening, transitions, and fireworks are video-only effects rendered in Step 3."
            )

        with st.expander("Inspect Point IDs & Sample Coordinates", expanded=False):
            photo_sample = [pt for pt in result.points if pt.group != "name"][:6]
            name_sample = [pt for pt in result.points if pt.group == "name"][:6]
            sample_rows = [
                {
                    "point_id": pt.point_id,
                    "group": pt.group,
                    "x": round(pt.x, 4),
                    "y": round(pt.y, 4),
                    "z": round(pt.z, 4),
                    "rgb": f"({pt.r}, {pt.g}, {pt.b})",
                }
                for pt in [*photo_sample, *name_sample]
            ]
            st.dataframe(sample_rows, width="stretch", hide_index=True)

    st.divider()
    nav_l, nav_r = st.columns([1, 1])
    with nav_l:
        if st.button("← Back: Photo & Name", width="stretch"):
            _set_step(1)
            st.rerun()
    with nav_r:
        if st.button(
            "Next: Generate & Download →",
            type="primary",
            disabled=formation_input_bytes is None,
            width="stretch",
        ):
            _set_step(3)
            st.rerun()


def _render_step_3_generate_and_download(
    formation_input_bytes: bytes | None,
    effective_has_alpha: bool | None,
    face_box_norm: tuple[float, float, float, float] | None,
) -> None:
    """Step 3: Video controls, MP4 generation, video preview, and MP4/CSV downloads."""
    st.subheader("Step 3 — Generate & Download")

    if formation_input_bytes is None:
        st.warning("No photo uploaded yet. Go back to Step 1 to upload a photo.")
        if st.button("← Back: Photo & Name"):
            _set_step(1)
            st.rerun()
        return

    # Basic video settings
    v1, v2 = st.columns(2)
    with v1:
        res_opts = [
            "1080x1920 (9:16 Vertical Full HD)",
            "720x1280 (9:16 Vertical HD)",
        ]
        st.session_state["cfg_resolution"] = st.selectbox(
            "Video Resolution (9:16 Vertical)",
            options=res_opts,
            index=res_opts.index(str(st.session_state["cfg_resolution"])),
            help="1080x1920 gives sharpest dots; 720x1280 renders faster.",
        )
    with v2:
        st.session_state["cfg_total_duration"] = st.slider(
            "Total Video Duration (seconds)",
            min_value=4.0,
            max_value=30.0,
            value=float(st.session_state["cfg_total_duration"]),
            step=0.5,
        )

    with st.expander("Advanced settings (frame rate & animation timings)", expanded=False):
        fps_opts = [24, 30, 60]
        st.session_state["cfg_fps"] = st.selectbox(
            "Frame Rate (FPS)",
            options=fps_opts,
            index=fps_opts.index(int(st.session_state["cfg_fps"])),
        )
        total_dur = float(st.session_state["cfg_total_duration"])
        if st.session_state["cfg_enable_sphere_intro"]:
            max_sphere = max(0.5, round(total_dur - 1.5, 1))
            st.session_state["cfg_sphere_duration"] = st.slider(
                "Sphere Duration (seconds)",
                min_value=0.5,
                max_value=max_sphere,
                value=min(float(st.session_state["cfg_sphere_duration"]), max_sphere),
                step=0.1,
            )
            max_trans = max(
                0.8, round(total_dur - float(st.session_state["cfg_sphere_duration"]) - 0.5, 1)
            )
            st.session_state["cfg_transition_duration"] = st.slider(
                "Transition Duration (seconds)",
                min_value=0.8,
                max_value=max_trans,
                value=min(float(st.session_state["cfg_transition_duration"]), max_trans),
                step=0.1,
            )
        else:
            max_reveal = max(1.5, round(total_dur - 0.5, 1))
            st.session_state["cfg_reveal_duration"] = st.slider(
                "Reveal Time (seconds)",
                min_value=1.5,
                max_value=max_reveal,
                value=min(float(st.session_state["cfg_reveal_duration"]), max_reveal),
                step=0.5,
            )

    config, anim_config = _build_configs_from_state(effective_has_alpha)
    result, _ = _build_formation_and_preview(
        image_bytes=formation_input_bytes,
        show_name=str(st.session_state["cfg_show_name"]),
        config=config,
        face_box_norm=face_box_norm,
    )

    # Invalidate stale video if any setting changed
    cur_sig = _current_render_signature(config, anim_config)
    existing_video = st.session_state.get("generated_video")
    if existing_video is not None and cur_sig != existing_video.get("signature"):
        st.session_state.pop("generated_video", None)

    active_style = _detect_active_style()
    st.info(
        f"**Ready to render:** `{result.formation_mode}` | Style: `{active_style}` | "
        f"`{len(result.points)}` total lights (`{result.portrait_point_count}` photo + "
        f"`{result.name_point_count}` name) | `{config.resolution}` @ `{anim_config.fps}` FPS"
    )
    if result.portrait_point_count >= 5000:
        st.caption(
            f"Note: Rendering `{result.portrait_point_count:,}` photo lights takes longer locally "
            "(measured ~94s for 10s @ 30 FPS at 1080×1920 with 12,065 photo lights). "
            "Use `720×1280` or `24` FPS for faster exports."
        )

    slug = _safe_filename_slug(str(st.session_state["cfg_show_name"]))
    col_gen, col_csv = st.columns([1, 1])

    with col_gen:
        generate_clicked = st.button("Generate MP4 Video", type="primary", width="stretch")
    with col_csv:
        if len(result.points) > 0:
            csv_text = export_final_points_csv(result)
            st.download_button(
                label="Download Coordinates & RGB CSV",
                data=csv_text.encode("utf-8"),
                file_name=f"{slug}_coordinates_simulation.csv",
                mime="text/csv",
                width="stretch",
                help="Visual simulation export only (point_id, x, y, z, group, r, g, b) — not flight instructions.",
            )
            st.caption("CSV is a **visual simulation export only**, not real drone flight instructions.")

    if generate_clicked:
        st.session_state.pop("generated_video", None)
        if len(result.points) == 0:
            st.error("Cannot generate video: 0 light points were extracted from the current image.")
        else:
            progress_bar = st.progress(0.0, text="Initializing local video renderer...")

            def _on_progress(fraction: float, message: str) -> None:
                progress_bar.progress(min(1.0, max(0.0, fraction)), text=message)

            try:
                mp4_bytes = render_show_mp4(
                    result=result,
                    anim_config=anim_config,
                    progress_callback=_on_progress,
                )
            except VideoExportError as exc:
                progress_bar.empty()
                st.error(f"Video export failed: {exc}")
            except Exception as exc:
                progress_bar.empty()
                st.error(f"Unexpected error during video export: {exc}")
            else:
                progress_bar.empty()
                st.session_state["generated_video"] = {
                    "mp4_bytes": mp4_bytes,
                    "filename": f"{slug}_drone_show_9x16.mp4",
                    "signature": cur_sig,
                    "style": active_style,
                    "mode": result.formation_mode,
                    "point_count": len(result.points),
                    "resolution": f"{result.canvas_width_px}x{result.canvas_height_px}",
                    "duration": anim_config.total_duration,
                    "reveal": anim_config.reveal_duration,
                    "fps": anim_config.fps,
                    "enable_sphere_intro": anim_config.enable_sphere_intro,
                    "sphere_duration": anim_config.sphere_duration,
                    "transition_duration": anim_config.transition_duration,
                    "enable_fireworks": anim_config.enable_fireworks,
                }
                st.success(
                    f"Video ready: {result.canvas_width_px}×{result.canvas_height_px} (9:16) MP4, "
                    f"{anim_config.total_duration:.1f}s @ {anim_config.fps} FPS."
                )

    video_state = st.session_state.get("generated_video")
    if video_state is not None:
        st.divider()
        vid_col, meta_col = st.columns([0.95, 1.05], gap="large")
        with vid_col:
            st.video(video_state["mp4_bytes"], format="video/mp4", width=380)
        with meta_col:
            st.markdown("**Generated Video Details**")
            st.write(f"- Style: `{video_state['style']}`")
            st.write(f"- Mode: `{video_state['mode']}`")
            st.write(f"- Format: `{video_state['resolution']}` (9:16 Vertical MP4)")
            if video_state.get("enable_sphere_intro"):
                s_d = video_state["sphere_duration"]
                t_d = video_state["transition_duration"]
                h_d = max(0.0, video_state["duration"] - (s_d + t_d))
                st.write(
                    f"- Sequence: `{s_d:.1f}s` sphere + `{t_d:.1f}s` transform + "
                    f"`{h_d:.1f}s` hold (`{video_state['duration']:.1f}s` @ `{video_state['fps']}` FPS)"
                )
            else:
                st.write(
                    f"- Timing: `{video_state['reveal']:.1f}s` reveal + "
                    f"`{video_state['duration'] - video_state['reveal']:.1f}s` hold "
                    f"(`{video_state['duration']:.1f}s` @ `{video_state['fps']}` FPS)"
                )
            st.write(f"- Simulated Fireworks: `{'On' if video_state.get('enable_fireworks') else 'Off'}`")
            st.write(f"- Total Simulated Lights: `{video_state['point_count']}`")
            st.download_button(
                label="Download MP4 Video",
                data=video_state["mp4_bytes"],
                file_name=video_state["filename"],
                mime="video/mp4",
                type="primary",
                width="stretch",
            )

    st.divider()
    if st.button("← Back: Style & Preview"):
        _set_step(2)
        st.rerun()


def main() -> None:
    """Run the 3-step Photo & Portrait Drone Light Show Simulator."""
    st.set_page_config(
        page_title="Photo & Portrait Drone Light Show Simulator",
        page_icon="✨",
        layout="wide",
    )
    st.markdown(
        "<style>div[data-testid='stVideo'] video { max-height: 72vh; width: auto !important; }</style>",
        unsafe_allow_html=True,
    )

    _init_session_state()

    st.title("Photo & Portrait Drone Light Show Simulator")
    st.caption(
        "Visual video simulation only — runs 100% locally and never controls real drones or pyrotechnics."
    )

    _render_stepper_header()
    st.divider()

    formation_input_bytes, effective_has_alpha, face_box_norm, cutout_result, checker_png = (
        _resolve_formation_inputs()
    )

    # Invalidate stale video on every rerun if config changed while away from Step 3
    if formation_input_bytes is not None:
        cfg_now, anim_now = _build_configs_from_state(effective_has_alpha)
        existing_video = st.session_state.get("generated_video")
        if existing_video is not None and _current_render_signature(cfg_now, anim_now) != existing_video.get("signature"):
            st.session_state.pop("generated_video", None)

    step = int(st.session_state["cfg_step"])
    if step == 1:
        _render_step_1_photo_and_name()
    elif step == 2:
        _render_step_2_style_and_preview(
            formation_input_bytes=formation_input_bytes,
            effective_has_alpha=effective_has_alpha,
            face_box_norm=face_box_norm,
        )
    else:
        _render_step_3_generate_and_download(
            formation_input_bytes=formation_input_bytes,
            effective_has_alpha=effective_has_alpha,
            face_box_norm=face_box_norm,
        )


if __name__ == "__main__":
    main()
