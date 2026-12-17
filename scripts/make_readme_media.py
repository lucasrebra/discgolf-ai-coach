"""Build the README pictures from an analysed throw and from the held-out test results.

Usage: python scripts/make_readme_media.py outputs/readme/delaveaga_rh_xstep docs/media
Only use throws whose video licence allows publishing pictures of it (see docs/media/ATTRIBUTION.md).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from motion_engine.io import read_json  # noqa: E402
from motion_engine.schemas import LANDMARK_INDEX, FilteredPose, PredictedEvents, PredictedPhases  # noqa: E402
from motion_engine.visualization import phase_captions  # noqa: E402

INK, SOFT, BLUE, SURFACE = "#191919", "#666666", "#257de0", "#ffffff"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SIDE, BAR = 380, 74          # GIF picture size and caption band, px
SLOW = 2                     # each video frame shown this many times longer than real time

# Release error on the nine held-out clips: predicted minus label, ms. Labels were made by an AI
# before the engine was run (outputs/revision_ia_prueba/). None: no release found.
HELD_OUT = {"librarians_rh_a": 33, "librarians_rh_b": None, "librarians_rh_c": 67, "pusch_rh_a": -67,
            "pusch_rh_b": 100, "waco_rh_a": 33, "waco_rh_b": -33, "hansen_rh": 33, "masters_rh": 0}


def _centres(throw: Path) -> tuple[np.ndarray, float]:
    """Smoothed pelvis position per frame (px) and median torso length (px)."""
    pose = FilteredPose.model_validate(read_json(throw / "filtered_pose.json")).image
    w, h = pose.image_width, pose.image_height
    hips = [LANDMARK_INDEX["left_hip"], LANDMARK_INDEX["right_hip"]]
    shoulders = [LANDMARK_INDEX["left_shoulder"], LANDMARK_INDEX["right_shoulder"]]

    def mid(row, idx):
        pts = [row[i] for i in idx if row and row[i] and None not in row[i][:2]]
        return np.mean([[p[0] * w, p[1] * h] for p in pts], axis=0) if len(pts) == len(idx) else [np.nan, np.nan]

    pelvis = np.array([mid(r, hips) for r in pose.coords])
    torso = np.nanmedian(np.linalg.norm(np.array([mid(r, shoulders) for r in pose.coords]) - pelvis, axis=1))
    ok = np.isfinite(pelvis[:, 0])
    for k in range(2):  # fill gaps, then smooth so the crop does not shake
        pelvis[:, k] = np.interp(np.arange(len(pelvis)), np.flatnonzero(ok), pelvis[ok, k])
        pelvis[:, k] = np.convolve(np.pad(pelvis[:, k], 4, mode="edge"), np.ones(9) / 9, mode="valid")
    return pelvis, float(torso)


def demo_gif(throw: Path, out: Path) -> None:
    timeline = read_json(throw / "frame_timeline.json")["timestamps_s"]
    phases = PredictedPhases.model_validate(read_json(throw / "predicted_phases.json")).phases
    events = {e.name.value: e for e in PredictedEvents.model_validate(read_json(throw / "predicted_events.json")).events}
    captions = phase_captions(phases, timeline)
    pelvis, torso = _centres(throw)
    half = int(2.6 * torso)
    small = ImageFont.truetype(FONT, 14)
    release = events["release_estimated"].time_s
    span = timeline[-1] - timeline[0]

    with tempfile.TemporaryDirectory() as tmp:
        cap = cv2.VideoCapture(str(throw / "filtered_video.mp4"))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok or i >= len(timeline):
                break
            h, w = frame.shape[:2]
            cx, cy = np.clip(pelvis[i], (half, half), (w - half, h - half)).astype(int)
            crop = cv2.cvtColor(frame[cy - half:cy + half, cx - half:cx + half], cv2.COLOR_BGR2RGB)
            img = Image.new("RGB", (SIDE, SIDE + BAR), SURFACE)
            img.paste(Image.fromarray(crop).resize((SIDE, SIDE), Image.LANCZOS))
            d = ImageDraw.Draw(img)
            text = captions[i].replace(" + ", " · ") or "—"
            size = 21
            while size > 12 and d.textlength(text, font=ImageFont.truetype(BOLD, size)) > SIDE - 28:
                size -= 1
            d.text((14, SIDE + 10), text, font=ImageFont.truetype(BOLD, size), fill=INK)
            # progress bar with the estimated release marked
            x0, x1, y = 14, SIDE - 14, SIDE + 52
            d.line((x0, y, x1, y), fill="#d9d9d9", width=6)
            d.line((x0, y, x0 + (x1 - x0) * (timeline[i] - timeline[0]) / span, y), fill=BLUE, width=6)
            if release is not None:
                xr = x0 + (x1 - x0) * (release - timeline[0]) / span
                d.line((xr, y - 9, xr, y + 9), fill=INK, width=2)
                d.text((xr - 5, y + 6), "release (est.)", font=small, fill=SOFT, anchor="ra")
            d.text((x0, y + 6), f"{timeline[i]:.2f} s · {SLOW}× slower", font=small, fill=SOFT)
            img.save(f"{tmp}/{i:04d}.png")
            i += 1
        cap.release()
        fps = (len(timeline) - 1) / span / SLOW
        palette = f"{tmp}/palette.png"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:.3f}", "-i", f"{tmp}/%04d.png",
                        "-vf", "palettegen=max_colors=96", palette], check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps:.3f}", "-i", f"{tmp}/%04d.png", "-i", palette,
                        "-lavfi", "paletteuse=dither=bayer:bayer_scale=4", "-loop", "0", str(out)], check=True)


def accuracy_chart(out: Path) -> None:
    found = sorted(((v, k) for k, v in HELD_OUT.items() if v is not None))
    missing = [k for k, v in HELD_OUT.items() if v is None]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.axvspan(-67, 67, color="#eef4fc", zorder=0)
    ax.axvline(0, color="#bdbdbd", lw=1, zorder=1)
    y = np.arange(len(found))
    ax.scatter([v for v, _ in found], y, s=70, color=BLUE, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.set_yticks(y, [k for _, k in found], color=INK, fontsize=10)
    ax.set_xlim(-150, 150)
    ax.set_xlabel("estimated release minus label (ms)   ·   negative = too early", color=SOFT, fontsize=10)
    ax.text(0, len(found) - 0.2, "within ±67 ms (about 2 frames at 30 FPS)", ha="center", color=SOFT, fontsize=9)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#d9d9d9")
    ax.tick_params(colors=SOFT, length=0)
    ax.grid(axis="x", color="#ededed", lw=1)
    ax.set_ylim(-0.6, len(found) + 0.2)
    fig.text(0.02, 0.965, "Release timing on 9 clips not used for tuning", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.02, 0.905, f"Found on {len(found)} of 9, within ±67 ms on {sum(abs(v) <= 67 for v, _ in found)}. "
             f"Not found: {', '.join(missing)}. Labels by an AI, not by people.", fontsize=9.5, color=SOFT)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.8, bottom=0.14)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    throw, media = Path(sys.argv[1]), Path(sys.argv[2])
    media.mkdir(parents=True, exist_ok=True)
    demo_gif(throw, media / "demo.gif")
    shutil.copy(throw / "plots" / "timeline.png", media / "timeline.png")
    accuracy_chart(media / "release_accuracy.png")
    for p in sorted(media.iterdir()):
        print(f"{p}  {p.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
