"""Local portrait foreground isolation (background removal) module.

Uses MediaPipe's local Selfie Multiclass ImageSegmenter (downloading the
~16.4 MB .tflite model once into ./models/ on first use) with an offline
OpenCV face-guided GrabCut fallback. Portraits are never uploaded externally.
"""

from __future__ import annotations

import io
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

MODEL_FILENAME = "selfie_multiclass_256x256.tflite"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "image_segmenter/selfie_multiclass_256x256/float32/latest/"
    "selfie_multiclass_256x256.tflite"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / MODEL_FILENAME


class ForegroundIsolationError(RuntimeError):
    """Raised when local foreground segmentation cannot isolate a subject."""


@dataclass(frozen=True)
class CutoutResult:
    """Result of local portrait background removal."""

    cutout_png_bytes: bytes
    method_used: str  # "already_transparent" | "mediapipe_selfie" | "opencv_grabcut"
    foreground_coverage: float
    face_box: tuple[int, int, int, int] | None  # (x, y, w, h) in cutout pixels
    note: str | None = None


def ensure_mediapipe_model(model_path: Path = DEFAULT_MODEL_PATH) -> Path:
    """Ensure the local MediaPipe .tflite model exists, downloading once if needed."""
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(prefix="mp_seg_", suffix=".tflite", dir=str(model_path.parent))
    os.close(tmp_fd)
    try:
        req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "PortraitDroneSimulator/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_name, "wb") as out:
            out.write(resp.read())
        os.replace(tmp_name, model_path)
    except Exception as exc:
        if os.path.exists(tmp_name):
            try:
                os.remove(tmp_name)
            except OSError:
                pass
        raise ForegroundIsolationError(
            f"Could not download local MediaPipe segmentation model ({exc})."
        ) from exc

    return model_path


def _detect_face_box_cv(rgb_arr: np.ndarray) -> tuple[int, int, int, int] | None:
    """Detect the primary frontal face bounding box using OpenCV Haar cascades."""
    try:
        import cv2
    except ImportError:
        return None

    gray = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2GRAY)
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    if not os.path.exists(cascade_path):
        return None

    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(36, 36))
    if len(faces) == 0:
        return None

    # Pick the largest detected face.
    areas = [int(w) * int(h) for (_, _, w, h) in faces]
    fx, fy, fw, fh = faces[int(np.argmax(areas))]
    return int(fx), int(fy), int(fw), int(fh)


def _refine_alpha_mask(fg_prob: np.ndarray) -> np.ndarray:
    """Clean tiny background specks and smooth hair/shoulder edges into uint8 alpha."""
    import cv2

    # Suppress low-confidence background noise while keeping soft edges on hair/clothes.
    alpha_f = np.clip((fg_prob - 0.18) / (0.62 - 0.18), 0.0, 1.0)
    binary = (alpha_f >= 0.35).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max()) if len(areas) else 0
        min_keep = max(32, int(max_area * 0.015))
        keep_mask = np.zeros_like(binary, dtype=np.float32)
        for label_idx in range(1, num_labels):
            if stats[label_idx, cv2.CC_STAT_AREA] >= min_keep:
                keep_mask[labels == label_idx] = 1.0
        # Dilate keep_mask slightly so soft hair edges around the person remain intact.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        keep_soft = cv2.dilate(keep_mask, kernel, iterations=1)
        alpha_f = alpha_f * keep_soft

    alpha_f = cv2.GaussianBlur(alpha_f.astype(np.float32), (3, 3), sigmaX=0.75)
    return np.clip(alpha_f * 255.0, 0, 255).astype(np.uint8)


def _segment_with_mediapipe(rgb_arr: np.ndarray, model_path: Path) -> np.ndarray:
    """Run local MediaPipe ImageSegmenter and return foreground probability [0, 1]."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.ImageSegmenterOptions(
        base_options=base_options,
        output_category_mask=False,
        output_confidence_masks=True,
    )

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_arr))
    with vision.ImageSegmenter.create_from_options(options) as segmenter:
        result = segmenter.segment(mp_image)

    if not result.confidence_masks:
        raise ForegroundIsolationError("MediaPipe returned no confidence masks.")

    # Class 0 is background; classes 1..5 are hair, body-skin, face-skin, clothes, others.
    bg_conf = result.confidence_masks[0].numpy_view().astype(np.float32)
    if bg_conf.ndim == 3:
        bg_conf = bg_conf[:, :, 0]
    return np.clip(1.0 - bg_conf, 0.0, 1.0)


def _segment_with_grabcut(rgb_arr: np.ndarray, face_box: tuple[int, int, int, int] | None) -> np.ndarray:
    """Offline fallback segmentation using OpenCV GrabCut seeded by face or center."""
    import cv2

    h, w = rgb_arr.shape[:2]
    scale = min(1.0, 480.0 / max(h, w))
    sw, sh = max(64, round(w * scale)), max(64, round(h * scale))
    small_bgr = cv2.cvtColor(
        cv2.resize(rgb_arr, (sw, sh), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2BGR,
    )

    mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
    bgd_model = np.zeros((1, 65), dtype=np.float64)
    fgd_model = np.zeros((1, 65), dtype=np.float64)

    if face_box is not None:
        fx, fy, fw, fh = face_box
        sfx, sfy, sfw, sfh = fx * scale, fy * scale, fw * scale, fh * scale
        rx1 = max(2, int(sfx - sfw * 1.15))
        ry1 = max(2, int(sfy - sfh * 0.55))
        rx2 = min(sw - 3, int(sfx + sfw * 2.15))
        ry2 = min(sh - 2, int(sfy + sfh * 3.8))
        rect = (rx1, ry1, max(16, rx2 - rx1), max(16, ry2 - ry1))
        cv2.grabCut(small_bgr, mask, rect, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_RECT)

        # Mark face center as definite foreground and re-run briefly.
        ix1 = max(0, int(sfx + sfw * 0.2))
        iy1 = max(0, int(sfy + sfh * 0.15))
        ix2 = min(sw, int(sfx + sfw * 0.8))
        iy2 = min(sh, int(sfy + sfh * 0.85))
        mask[iy1:iy2, ix1:ix2] = cv2.GC_FGD
        cv2.grabCut(small_bgr, mask, rect, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
    else:
        rect = (int(sw * 0.12), int(sh * 0.06), int(sw * 0.76), int(sh * 0.90))
        cv2.grabCut(small_bgr, mask, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_RECT)

    fg_small = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0).astype(np.float32)
    fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    return fg_full


def render_checkerboard_preview(cutout_png_bytes: bytes) -> bytes:
    """Composite a transparent cutout PNG over a subtle checkerboard for preview clarity."""
    with Image.open(io.BytesIO(cutout_png_bytes)) as img:
        rgba = img.convert("RGBA")
    w, h = rgba.size
    tile = max(10, min(28, max(w, h) // 28))
    yy, xx = np.indices((h, w))
    checker = (((xx // tile) + (yy // tile)) % 2).astype(np.uint8)
    bg_rgb = np.where(checker[:, :, None] == 0, 28, 44).astype(np.uint8)
    bg_img = Image.fromarray(np.repeat(bg_rgb, 3, axis=2), mode="RGB").convert("RGBA")
    composited = Image.alpha_composite(bg_img, rgba).convert("RGB")
    buf = io.BytesIO()
    composited.save(buf, format="PNG")
    return buf.getvalue()


def isolate_portrait_foreground(
    image_bytes: bytes,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> CutoutResult:
    """Isolate portrait subject onto a transparent PNG background locally."""
    with Image.open(io.BytesIO(image_bytes)) as raw:
        oriented = ImageOps.exif_transpose(raw)
        has_alpha_band = "A" in oriented.getbands()
        rgba_in = oriented.convert("RGBA")

    if has_alpha_band:
        alpha_in = np.asarray(rgba_in.getchannel("A"), dtype=np.uint8)
        if (alpha_in < 245).any() and (alpha_in >= 20).any():
            rgb_in = np.asarray(rgba_in.convert("RGB"), dtype=np.uint8)
            face_box = _detect_face_box_cv(rgb_in)
            buf = io.BytesIO()
            rgba_in.save(buf, format="PNG")
            coverage = float((alpha_in >= 64).mean())
            return CutoutResult(
                cutout_png_bytes=buf.getvalue(),
                method_used="already_transparent",
                foreground_coverage=coverage,
                face_box=face_box,
                note="Image already contains a transparent background.",
            )

    rgb_img = rgba_in.convert("RGB")
    # Cap working cutout size for fast UI responsiveness while preserving portrait aspect ratio.
    max_side = 1024
    w, h = rgb_img.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        rgb_img = rgb_img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)

    rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    face_box = _detect_face_box_cv(rgb_arr)

    method_used = "mediapipe_selfie"
    note: str | None = None
    try:
        resolved_model = ensure_mediapipe_model(model_path)
        fg_prob = _segment_with_mediapipe(rgb_arr, resolved_model)
    except Exception as mp_exc:
        # Automatic offline fallback to OpenCV GrabCut if MediaPipe/model is unavailable.
        try:
            fg_prob = _segment_with_grabcut(rgb_arr, face_box)
            method_used = "opencv_grabcut"
            note = (
                f"Used offline OpenCV GrabCut fallback ({mp_exc}). "
                "For best results on busy backgrounds, upload a transparent PNG or allow "
                "the one-time MediaPipe model download."
            )
        except Exception as cv_exc:
            raise ForegroundIsolationError(
                f"Local foreground isolation failed ({mp_exc}; fallback error: {cv_exc}). "
                "Please upload a portrait PNG with a transparent background."
            ) from cv_exc

    alpha_u8 = _refine_alpha_mask(fg_prob)
    coverage = float((alpha_u8 >= 64).mean())
    if coverage < 0.01:
        raise ForegroundIsolationError(
            "No clear portrait foreground could be isolated from this image. "
            "Try uploading a transparent PNG or disabling 'Remove background' to adjust Contrast Threshold."
        )

    rgba_out = np.dstack([rgb_arr, alpha_u8])
    out_img = Image.fromarray(rgba_out, mode="RGBA")
    out_buf = io.BytesIO()
    out_img.save(out_buf, format="PNG")

    return CutoutResult(
        cutout_png_bytes=out_buf.getvalue(),
        method_used=method_used,
        foreground_coverage=coverage,
        face_box=face_box,
        note=note,
    )
