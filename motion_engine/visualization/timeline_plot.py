"""One-page timeline of a segmented throw: key frames, phases, events and the wrist signal."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..schemas.common import DetectionStatus
from ..schemas.features import FeatureSeries
from ..schemas.pose import PoseSequence
from ..schemas.segmentation import EventName, Phase, SegmentationResult
from ..video_processing.video_loader import VideoReader
from .feature_plots import BLUE, GRID, INK, MUTED, film_strip

PALE = "#a9caf3"
_KEY_EVENTS = (EventName.REACH_BACK_START, EventName.MAX_REACH_BACK, EventName.PLANT_FOOT_CONTACT,
               EventName.POWER_POCKET, EventName.RELEASE_ESTIMATED, EventName.MAX_FOLLOW_THROUGH)


def _label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def phase_captions(phases: list[Phase], timestamps_s: list[float]) -> list[str]:
    """Phases active at each frame; '?' marks low confidence."""
    out = []
    for t in timestamps_s:
        active = [p for p in phases if p.start_s is not None and p.end_s is not None and p.start_s <= t <= p.end_s]
        out.append(" + ".join(_label(p.name.value) + ("?" if p.status != DetectionStatus.DETECTED else "")
                              for p in active))
    return out


def plot_timeline(result: SegmentationResult, series: list[FeatureSeries], path: Path, title: str,
                  reader: Optional[VideoReader] = None, seq: Optional[PoseSequence] = None) -> None:
    by_name = {s.spec.name: s for s in series}
    phases = [p for p in result.phases if p.start_s is not None]
    events = sorted((e for e in result.events if e.time_s is not None), key=lambda e: e.time_s or 0)
    absent = [_label(x.name.value) for x in [*result.phases, *result.events] if x.status == DetectionStatus.MISSING]
    release = next((e for e in events if e.name == EventName.RELEASE_ESTIMATED), None)

    labels: dict[int, list[str]] = {}
    for e in events:
        if e.name in _KEY_EVENTS and e.frame_index is not None:
            labels.setdefault(e.frame_index, []).append(_label(e.name.value))
    strip = film_strip(reader, seq, sorted(labels)) if reader is not None and seq is not None and labels else []
    signals = [("throwing_wrist_forward", "Wrist ahead (+) or behind (−) the pelvis", "torso lengths"),
               ("throwing_wrist_speed", "Wrist speed relative to the pelvis", "torso lengths/s")]
    signals = [s for s in signals if s[0] in by_name]
    heights = [2.0] * bool(strip) + [0.3 * len(phases) + 0.3, 0.3 * len(events) + 0.3] + [1.5] * len(signals)
    total = sum(heights) + 0.62 * len(heights) + 1.5
    with plt.rc_context({"font.family": "sans-serif", "font.size": 10, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK}):
        fig = plt.figure(figsize=(11, total), facecolor="white")
        grid = fig.add_gridspec(len(heights), 1, height_ratios=heights, left=0.2, right=0.97, top=1 - 1.1 / total,
                                bottom=0.85 / total, hspace=0.62 * len(heights) / sum(heights))
        fig.text(0.03, 1 - 0.3 / total, title, fontsize=14, fontweight="bold", va="center")
        row = 0
        if strip:
            sub = grid[0].subgridspec(1, len(strip), wspace=0.06)
            for k, ((t, img), frame) in enumerate(zip(strip, sorted(labels))):
                ax = fig.add_subplot(sub[k])
                ax.imshow(img)
                ax.axis("off")
                ax.set_title("\n".join([*labels[frame], f"{t:.2f} s"]), fontsize=8.5, color=INK, pad=4)
            row = 1

        first = None
        for group, heading in ((phases, "Phases (may overlap)"), (events, "Events, with the interval they may lie in")):
            ax = fig.add_subplot(grid[row], sharex=first)
            first = first or ax
            row += 1
            for y, item in enumerate(group):
                colour = BLUE if item.status == DetectionStatus.DETECTED else PALE
                if isinstance(item, Phase):
                    ax.barh(y, (item.end_s or 0) - (item.start_s or 0), left=item.start_s, height=0.55, color=colour)
                else:
                    ax.plot(item.window_s or [], [y, y] if item.window_s else [], color=colour, lw=2,
                            solid_capstyle="round")
                    ax.plot([item.time_s], [y], "o", ms=8, color=colour, mec="white", mew=1.5)
            ax.set_yticks(range(len(group)), [_label(i.name.value) for i in group])
            ax.set_ylim(len(group) - 0.4, -0.6)
            ax.set_title(heading, loc="left", fontsize=10.5, pad=5)
        for name, heading, unit in signals:
            ax = fig.add_subplot(grid[row], sharex=first)
            row += 1
            s = by_name[name]
            ax.plot(s.timestamps_s, [np.nan if v is None else v for v in s.values], color=BLUE, lw=2)
            ax.set_title(heading, loc="left", fontsize=10.5, pad=5)
            ax.set_ylabel(unit, fontsize=9)
            ax.tick_params(axis="y", colors=MUTED)
            ax.grid(axis="y", color=GRID, lw=1)
        ts = series[0].timestamps_s
        for ax in fig.axes[len(strip):]:
            ax.set_xlim(ts[0], ts[-1])
            ax.grid(axis="x", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.tick_params(length=0, labelbottom=ax is fig.axes[-1])
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            if release is not None and release.time_s is not None:
                ax.axvline(release.time_s, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1)
        fig.axes[-1].set_xlabel("time (s)", fontsize=9)
        fig.legend([Patch(color=BLUE), Patch(color=PALE), Line2D([], [], color=MUTED, lw=1.5, ls=(0, (4, 3)))],
                   ["found", "found, low confidence", "estimated release"], loc="upper right",
                   bbox_to_anchor=(0.975, 1 - 0.12 / total), ncol=3, frameon=False, fontsize=9)
        if absent:
            fig.text(0.03, 0.2 / total, "Not found: " + ", ".join(absent), fontsize=9, color=MUTED, va="center", wrap=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130)
        plt.close(fig)
