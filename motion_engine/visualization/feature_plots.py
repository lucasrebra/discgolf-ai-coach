"""Static feature overview: film strip plus small multiples on one time axis."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..pose.pose_quality import image_px
from ..pose.processing import pelvis
from ..schemas.common import ValidityStatus
from ..schemas.features import FeatureSeries
from ..schemas.pose import PoseSequence
from ..video_processing.video_loader import VideoReader
from .skeleton_overlay import draw_skeleton

BLUE, ORANGE, RAW = "#257de0", "#f47230", "#b5b5b5"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
STRIP_FRAMES = 9


def _panels(names: set[str]) -> list[tuple[str, str, list[tuple[str, str]]]]:
    side, other = ("throwing", "other") if "throwing_wrist_speed" in names else ("left", "right")
    both = side == "left"  # handedness unknown: show both arms

    def arm(suffix: str) -> list[tuple[str, str]]:
        return [(f"{side}_{suffix}", side)] + ([(f"{other}_{suffix}", other)] if both else [])

    panels = [
        ("Wrist ahead (+) or behind (−) the pelvis", "torso lengths", arm("wrist_forward")),
        ("Wrist speed relative to the pelvis", "torso lengths/s", arm("wrist_speed")),
        ("Elbow angle as seen in the image (180° = straight)", "degrees", arm("elbow_angle_2d")),
        ("Throwing side ahead (+) or behind (−): rotation proxy", "torso lengths",
         [("shoulder_line_forward", "shoulders"), ("hip_line_forward", "hips")]),
        ("Trunk lean from vertical (+ = forward)", "degrees", [("trunk_lean_2d", "trunk")]),
    ]
    return [(t, u, [s for s in ss if s[0] in names]) for t, u, ss in panels if any(s[0] in names for s in ss)]


def film_strip(reader: VideoReader, seq: PoseSequence, frames: Optional[list[int]] = None,
               size: int = 260) -> list[tuple[float, np.ndarray]]:
    """Person-centred crops with the skeleton, at ``frames`` or evenly spaced."""
    px = image_px(seq)
    centre = pelvis(px)[:, 0]
    height = np.nanmedian(px[..., 1].max(axis=1) - px[..., 1].min(axis=1))
    half = int(max(40, 0.85 * height)) if np.isfinite(height) else min(reader.metadata.display_height // 2, 400)
    h, w = reader.metadata.display_height, reader.metadata.display_width
    half = min(half, h // 2, w // 2)
    wanted, out = set(reader.sample_indices(STRIP_FRAMES) if frames is None else frames), []
    last = np.array([w / 2, h / 2])
    for fr in reader:
        if np.isfinite(centre[fr.index]).all():
            last = centre[fr.index]
        if fr.index not in wanted:
            continue
        img = fr.image.copy()
        vis = np.array([np.nan if v is None else v for v in seq.visibility[fr.index] or [None] * px.shape[1]], float)
        draw_skeleton(img, px[fr.index], vis)
        x, y = np.clip(last, half, [w - half, h - half]).astype(int)
        crop = cv2.resize(img[y - half:y + half, x - half:x + half], (size, size), interpolation=cv2.INTER_AREA)
        out.append((fr.timestamp_s, cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
    return out


def plot_features(series: list[FeatureSeries], path: Path, title: str, reader: Optional[VideoReader] = None,
                  seq: Optional[PoseSequence] = None, raw: Optional[list[FeatureSeries]] = None) -> None:
    by_name = {s.spec.name: s for s in series}
    raw_by_name = {s.spec.name: s for s in raw or []}
    panels = _panels(set(by_name))
    strip = film_strip(reader, seq) if reader is not None and seq is not None else []
    rows = [1.25] * bool(strip) + [1.5] * len(panels)
    with plt.rc_context({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED}):
        fig = plt.figure(figsize=(11, sum(rows) * 1.25 + 1.2), facecolor="white")
        grid = fig.add_gridspec(len(rows), 1, height_ratios=rows, hspace=0.42, left=0.08, right=0.97,
                                top=1 - 0.95 / fig.get_figheight(), bottom=0.55 / fig.get_figheight())
        fig.text(0.08, 1 - 0.28 / fig.get_figheight(), title, fontsize=14, fontweight="bold", va="center")
        if strip:
            sub = grid[0].subgridspec(1, len(strip), wspace=0.04)
            for k, (t, img) in enumerate(strip):
                ax = fig.add_subplot(sub[k])
                ax.imshow(img)
                ax.axis("off")
                ax.set_title(f"{t:.2f} s", fontsize=9, color=MUTED, pad=3)
        first = None
        for k, (name, unit, lines) in enumerate(panels):
            ax = fig.add_subplot(grid[k + bool(strip)], sharex=first)
            first = first or ax
            t = np.asarray(by_name[lines[0][0]].timestamps_s)
            half = float(np.median(np.diff(t))) / 2 if len(t) > 1 else 0.0
            doubtful = np.zeros(len(t), dtype=bool)
            extent = []
            for (key, _), colour in zip(lines, (BLUE, ORANGE)):
                s = by_name[key]
                y = np.array([np.nan if v is None else v for v in s.values], float)
                extent.append(y)
                doubtful |= np.array([v != ValidityStatus.VALID for v in s.validity])
                if len(lines) == 1 and key in raw_by_name:
                    r = np.array([np.nan if v is None else v for v in raw_by_name[key].values], float)
                    ax.plot(t, r, color=RAW, lw=1, marker="o", ms=2.5, zorder=2)
                    extent.append(r)
                ax.plot(t, y, color=colour, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            for f in np.flatnonzero(doubtful):
                ax.axvspan(t[f] - half, t[f] + half, color="#f0f0f0", lw=0, zorder=0)
            vals = np.concatenate(extent)
            if np.isfinite(vals).any() and np.nanmin(vals) < 0 < np.nanmax(vals):
                ax.axhline(0, color="#9c9c9c", lw=1, zorder=1)
            ax.set_title(name, loc="left", fontsize=10.5, color=INK, pad=5)
            ax.set_ylabel(unit, fontsize=9)
            ax.grid(axis="y", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelbottom=k == len(panels) - 1)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.margins(x=0.01)
            if len(lines) > 1:
                ax.legend([Line2D([], [], color=c, lw=2) for c in (BLUE, ORANGE)][:len(lines)], [l for _, l in lines],
                          loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=9, borderaxespad=0.1)
            if k == len(panels) - 1:
                ax.set_xlabel("time (s)", fontsize=9)
        keys = [Line2D([], [], color=BLUE, lw=2), Line2D([], [], color=RAW, lw=1, marker="o", ms=2.5),
                Patch(color="#f0f0f0")]
        fig.legend(keys, ["cleaned and filtered", "raw tracker output", "low confidence, filled or missing"],
                   loc="upper right", bbox_to_anchor=(0.975, 1 - 0.1 / fig.get_figheight()), ncol=3, frameon=False, fontsize=9)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
