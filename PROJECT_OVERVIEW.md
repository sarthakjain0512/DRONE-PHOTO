# Photo & Portrait Drone Light Show Simulator — Project Overview

> **Single Project Document**: This file is the complete reference for the project's purpose, architecture, implementation status, workflow, setup, and limitations.

---

## 1. Purpose

The **Photo & Portrait Drone Light Show Simulator** is a 100% local Python + Streamlit application that turns an uploaded photograph and an optional recipient/show name into a simulated vertical 9:16 night-sky drone light show video and visual simulation coordinate export.

The app supports two complementary formation modes:
- **Full Photo Pixel Mode** (default): Preserves the entire photo (including its background) on an aspect-ratio-matched grid where each cell's average RGB color and brightness become one glowing light point.
- **Portrait Cutout Mode** (optional): Isolates a portrait subject onto a transparent background and samples detail-focused light points for the face, hair, and clothing.

All processing runs locally without uploading photos to external services or generating real drone flight-control commands.

---

## 2. Implementation Status

Features are tracked below as **Implemented** (present in the current codebase) or **Planned** (not yet implemented).

### App Shell & Guided Three-Step Workflow
- **[Implemented]** Guided three-step Streamlit workflow (`app.py`) with a visible step progress bar, clickable step buttons, and persistent session state across steps:
  1. **1. Photo & Name** — Formation mode selector, local photo upload (`PNG`, `JPG`, `JPEG`, `WEBP`), name input, **Photo Zoom**, **Advanced settings** (crop X/Y, point count, frame sizing, contrast/threshold/spacing), and a live vertical preview panel showing **Cropped Original Photo** above **Live Drone-Light Preview — updates with settings**.
  2. **2. Style & Preview** — Three one-click style preset cards (**Warm Gold**, **Cinematic Night**, **Celebration**) with automatic **Custom** detection when edited manually, side-by-side source/cropped photo and drone-light preview, basic palette/brightness/fireworks controls, and **Advanced settings** (shadow lift, glow strength, sky darkness, individual fireworks & cinematic transition options).
  3. **3. Generate & Download** — Resolution & total duration controls, **Advanced settings** (FPS, sphere/transition/reveal timings), MP4 progress indicator, unclipped vertical 9:16 MP4 playback (`st.video`), **Download MP4 Video**, and **Download Coordinates & RGB CSV**.
- **[Implemented]** Changing a preset or any render-affecting control automatically clears stale generated-video state so previews and downloads always match current settings
- **[Implemented]** Name / show title text input rendered separately beneath the photo without consuming the photo's point budget

### Full Photo Pixel Mode (Main Mode)
- **[Implemented]** Preserves the entire original photo (or user-selected zoom crop, including background) without foreground segmentation or sparse brightness-only filtering (`src/portrait_to_points.py`)
- **[Implemented]** Pre-sampling **Photo Zoom** (`1.0×` to `3.0×`), **Horizontal Crop Position** (`0.0`–`1.0`), and **Vertical Crop Position** (`0.0`–`1.0`), applied consistently across the cropped source preview, static light-grid preview, MP4 video, and CSV export
- **[Implemented]** Resizes the cropped photo without distortion into a fixed aspect-ratio-matched grid (`cols × rows`) via area-averaged resampling (`Image.Resampling.BOX` when downscaling)
- **[Implemented]** Hue-preserving **Light Brightness** (`0.70`–`2.20`, default `1.35`) and **Gamma / Shadow Lift** (`1.00`–`2.50`, default `1.45`) with soft-shoulder highlight protection so darker face/hair details brighten gently without clipping bright areas to white
- **[Implemented]** Samples each grid cell's average RGB color and brightness (`intensity`) for the light point's color and glow intensity
- **[Implemented]** **Original Photo Colors** palette option (alongside **Warm Gold & White** and **Cyan & Magenta Glow**)
- **[Implemented]** Adjustable **Photo Point Count** (`400` to `12,000`, default `2,400`) with convenient density presets: **Draft (2,400)**, **Standard (4,800)**, **High (8,000)**, and **Ultra (12,000)**, plus a manual slider in **Advanced settings**
- **[Implemented]** Aspect-preserving grid resolution scales directly with the selected count (for example, `60 × 80 = 4,800` at Standard vs `95 × 127 = 12,065` at Ultra on a `3:4` cropped portrait), while dot size and halo tighten automatically at high density so dots stay distinct
- **[Implemented]** Stable grid-cell IDs (`P-0001`..`P-NNNN`) preserved across reruns, contrast edits, and color palette changes
- **[Implemented]** Side-by-side **Cropped Source Photo** and **Drone-Light Formation Preview** with a clear note that the grid is a low-resolution representation whose detail depends on point count and crop tightness

### Portrait Cutout Mode (Optional Subject-Focused Mode)
- **[Implemented]** Local **Remove background** option (`src/foreground_isolator.py`) using MediaPipe Selfie Multiclass (`ImageSegmenter`, one-time `~16.4 MB` model cached in `models/selfie_multiclass_256x256.tflite`) plus an offline OpenCV face-guided GrabCut fallback
- **[Implemented]** Side-by-side **Original Image** and **Transparent Cutout Preview** before formation generation
- **[Implemented]** Transparent alpha mask passed into `src/portrait_to_points.py`, excluding background pixels (`alpha < 0.25`) while prioritizing facial, hair, and clothing details
- **[Implemented]** Manual fallback supporting pre-cutout **transparent PNG** upload or **Contrast Threshold** / **Invert Brightness** tuning

### Name Formation, Animation Sequence, MP4 & CSV Exports
- **[Implemented]** Exact-spelling name-to-points conversion positioned beneath the photo/portrait (`N-0001`..`N-MMMM`), independent of the photo point budget and fitting cleanly within the 9:16 frame even after zooming/cropping
- **[Implemented]** Optional **Sphere → Photo sequence** toggle (enabled by default), with adjustable timeline controls constrained to always fit **Total Duration**:
  - `0.0–2.5s` (default): Starts immediately against a dark night sky (with faint distant horizon when **Cinematic effects** is enabled) and a slowly rotating 3D warm-white/amber drone-light Fibonacci sphere with gentle camera push-in (`src/show_choreographer.py`)
  - `2.5–7.5s` (default): Orderly sphere-to-photo transition (**Flowing Light Stream** or **Soft Wave Reveal**) preserving the photo's crop, colors, and brightness, followed by a left-to-right light-on animation for the name after the photo forms
  - `7.5–10.0s` (default): Clear hold on the completed photo-and-name formation with optional **Gentle color movement**
- **[Implemented]** Disabling **Cinematic effects** preserves the standard sphere unfold and plain gradient sky; unchecking **Sphere → Photo sequence** preserves the scattered-to-formation **Reveal Time** + hold sequence
- **[Implemented]** Automatic clearing of cached generated video in session state whenever video settings, photo/crop settings, or sequence/cinematic options change
- **[Implemented]** Unified night-sky rendering (`src/sky_renderer.py`) with resolution-scaled light-dot cores and a restrained halo, keeping individual points distinct without flicker or excessive bloom
- **[Implemented]** Vertical **9:16** video format (`1080x1920` Full HD default, plus `720x1280` HD for faster drafts) and adjustable **Frame Rate (FPS)**
- **[Implemented]** Local H.264 MP4 encoding via `imageio` + `imageio-ffmpeg` (`src/video_renderer.py`) with progress feedback, `st.video` preview, and **Download MP4 Video**
- **[Implemented]** Optional **Simulated fireworks** (`src/fireworks.py`, enabled by default) with adjustable **Fireworks Intensity** and **Fireworks Color** (`Warm Gold & Champagne`, `Festive Multi-Color`, `Match Photo Palette`), placing small staggered bursts strictly in open sky beside/above the photo during the late reveal and hold without obscuring the person or name
- **[Implemented]** **Download Final Coordinates & RGB CSV** (`point_id,x,y,z,group,r,g,b`), clearly labeled as a visual simulation export only and not real drone flight instructions

### Future Enhancements
- **[Planned]** Optional 3D camera orbit / multi-scene choreography transitions
- **[Planned]** Optional audio/music track muxing into the simulated MP4
- **[Planned]** Automated unit & regression test suite (`tests/`)

---

## 3. Technology Stack

| Layer | Technology | Status | Role |
| :--- | :--- | :--- | :--- |
| Language | Python 3.10+ | **Implemented** | Core runtime |
| UI Framework | Streamlit | **Implemented** | Local interactive web interface, side-by-side previews, progress UI, video playback, and downloads |
| Image & Grid Sampling | Pillow (`PIL`) + NumPy | **Implemented** | Area-averaged grid sampling, EXIF normalization, text masks, and vectorized trajectory math |
| Sky & Glow Rendering | NumPy + OpenCV (`cv2`) | **Implemented** | Fast vectorized point splatting and Gaussian glow shared by static preview and video frames |
| Optional Portrait Cutout | `mediapipe` + `opencv-contrib-python` | **Implemented** | Local portrait segmentation in Portrait Cutout Mode (`~16.4 MB` model cached once in `models/`) with offline GrabCut fallback |
| Video Encoding | `imageio` + `imageio-ffmpeg` (H.264 / `libx264`) | **Implemented** | Local encoding of frames into vertical 9:16 `.mp4` videos |
| Automated Tests | `pytest` | **Planned** | Dedicated regression test suite |

---

## 4. User Workflow

1. **Launch the App** **[Implemented]**: Start the Streamlit server locally (`.\.venv\Scripts\python.exe -m streamlit run app.py`) and open `http://localhost:8501`.
2. **Step 1 — Photo & Name** **[Implemented]**:
   - Choose **Full Photo Pixel Mode** (default) or **Portrait Cutout Mode**, upload a local photo, enter the name to display below, and adjust **Photo Zoom** (or open **Advanced settings** for crop position, point count, and spacing).
   - Inspect the live **Cropped Original Photo** stacked directly above the **Live Drone-Light Preview — updates with settings** (which refreshes on every setting change without encoding an MP4; video-only effects like sphere motion and fireworks render in Step 3).
3. **Step 2 — Style & Preview** **[Implemented]**:
   - Click a one-click style preset (**Warm Gold**, **Cinematic Night**, or **Celebration**), or adjust **Light Color Palette**, **Light Brightness**, **Simulated Fireworks**, and **Advanced settings** (automatically switching the style label to **Custom** when modified).
   - Inspect the side-by-side **Source / Cropped Photo** and **Drone-Light Preview** (plus optional Point IDs table).
4. **Step 3 — Generate & Download** **[Implemented]**:
   - Pick **Video Resolution (9:16 Vertical)** and **Total Video Duration** (or open **Advanced settings** for FPS and sphere/transition timings), click **Generate MP4 Video**, play the video on-page, and download the `.mp4` video or `point_id,x,y,z,group,r,g,b` visual simulation CSV.

---

## 5. Code Files (Implemented & Planned)

| Path | Status | Responsibility |
| :--- | :--- | :--- |
| `app.py` | **Implemented** | Guided 3-step Streamlit UI with progress stepper, one-click style presets (`Warm Gold`, `Cinematic Night`, `Celebration`), advanced expanders, side-by-side previews, MP4 player/download, and CSV download |
| `src/__init__.py` | **Implemented** | Package marker for simulation modules |
| `src/portrait_to_points.py` | **Implemented** | Full Photo Pixel grid sampling, Portrait Cutout detail sampling, aspect-ratio layout, exact-spelling name points, and static preview wrapper |
| `src/foreground_isolator.py` | **Implemented** | Local MediaPipe Selfie Multiclass segmentation (`models/`), OpenCV GrabCut fallback, and checkerboard cutout preview (for Portrait Cutout Mode) |
| `src/sky_renderer.py` | **Implemented** | Shared fast NumPy/OpenCV night-sky renderer ensuring static preview and video frames use identical positions, colors, and intensities |
| `src/fireworks.py` | **Implemented** | Local open-sky simulated firework trails and fading sparks (visual simulation only, clear of photo and name bounds) |
| `src/show_choreographer.py` | **Implemented** | 3D Fibonacci sphere rotation + continuous unfold trajectories, scattered-to-formation fallback mode, and `x, y, z, r, g, b` CSV export |
| `src/video_renderer.py` | **Implemented** | Frame loop, progress callbacks, and local H.264 MP4 encoding via `imageio-ffmpeg` |
| `models/selfie_multiclass_256x256.tflite` | **Cached Locally** | MediaPipe portrait segmentation model (`~16.4 MB`, used only in Portrait Cutout Mode) |
| `requirements.txt` | **Implemented** | Python package dependencies (`streamlit`, `pillow`, `numpy`, `imageio`, `imageio-ffmpeg`, `mediapipe`, which provides `opencv-contrib-python`) |
| `packages.txt` | **Implemented** | Debian/Ubuntu system dependencies (`libgl1` for `libGL.so.1` and `libglib2.0-0` for `libgthread-2.0.so.0`) required by `opencv-contrib-python` on Linux/Streamlit Cloud deployments |
| `PROJECT_OVERVIEW.md` | **Implemented** | Single source of truth for project documentation |
| `tests/` | **Planned** | Automated unit and integration tests |

---

## 6. Generated Outputs

- **In-App Side-by-Side Previews** **[Implemented]**: Source photo alongside the low-resolution drone-light preview (plus transparent cutout preview in Portrait Cutout Mode).
- **MP4 Simulation Video (`<name>_drone_show_9x16.mp4`)** **[Implemented]**: Vertical 9:16 night-sky animation rendered locally and downloadable from the UI.
- **Visual Simulation CSV (`<name>_coordinates_simulation.csv`)** **[Implemented]**: Contains `point_id,x,y,z,group,r,g,b` for final target positions and colors in normalized visualization space. **Strictly a visual simulation export, not real drone flight instructions.**

---

## 7. How to Install and Launch

Run all commands from the project root directory.

### Launching with the existing project virtual environment (`.venv`)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Fresh Setup Option A: Using standard `venv` and `pip`
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

### Fresh Setup Option B: Using `uv`
```powershell
uv venv
uv pip install -r requirements.txt
uv run streamlit run app.py
```

After launching, open the local URL printed by Streamlit in your terminal (typically `http://localhost:8501`).

### Linux / Streamlit Cloud System Dependency
On minimal Debian/Ubuntu deployments (such as Streamlit Community Cloud), `mediapipe` pulls in `opencv-contrib-python`, whose `cv2` shared library requires `libGL.so.1` and `libgthread-2.0.so.0`. The repository root includes [`packages.txt`](packages.txt) with `libgl1` and `libglib2.0-0` so the host installs those system libraries automatically without adding conflicting OpenCV wheels to `requirements.txt`.

---

## 8. Performance, Safe Defaults & Limitations

- **Recommended Defaults**: `1080x1920 (9:16 Vertical Full HD)` (default for sharpest light dots), `2,400` photo points (Draft) up to `12,000` (Ultra), `Light Brightness = 1.35`, `Gamma / Shadow Lift = 1.45`, `10.0s` total duration, and `24` or `30` FPS. Use `720x1280` or `Draft (2,400)` when faster rendering is preferred.
- **Resolution vs. Detail Tradeoff**: Higher video resolution (`1080×1920`) sharpens each individual light dot and halo; more **Photo Point Count** (up to `12,000`) and a tighter **Photo Zoom** crop (`1.0×`–`3.0×`) put more points on the subject and improve image detail.
- **Measured Rendering Performance (10s @ 30 FPS = 300 frames)**:
  - `1080x1920`, `12,801` total points (`12,065` photo at `95 × 127` + `736` name, `-preset fast`, sphere + flowing + fireworks): `93.64s` (`14.78 MB` MP4, `164.7 MB` peak traced Python memory).
  - `1080x1920`, `3,088` total points (`2,352` photo + `736` name, `-preset fast`, sphere + flowing + fireworks): `37.74s` (`5.75 MB` MP4).
  - `720x1280`, `3,088` points (`2,352` photo + `736` name, `-preset fast`): `24.88s` (`2.55 MB` MP4).
- **Low-Resolution Representation**: In Full Photo Pixel Mode, the light grid is a discretized grid representation (`400`–`12,000` points) of the uploaded photo; visual detail depends on the chosen point count and crop.
- **Video Simulation Only**: This software produces **visual video simulations** and **normalized 3D visual simulation CSVs** for creative preview purposes.
- **Not Drone or Pyrotechnic Control Software**: It does **not** control physical drones or pyrotechnic hardware, does **not** connect to flight controllers or telemetry links (no MAVLink, PX4, ArduPilot, or proprietary fleet protocols), and does **not** validate real-world physical constraints such as minimum safe separation distances, climb/descent velocity limits, wind, battery limits, GPS/RTK accuracy, geofencing, or airspace regulations.
- **Never use the generated MP4 or CSV outputs to fly real UAV hardware.**
- **Local-Only Photo Processing**: Uploaded photos are never sent to external APIs or cloud services.
