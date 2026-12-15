"""Rule-based events and phases for one backhand throw.

Release is the anchor. Each release candidate gets its own hypothesis: the other
events are searched in the order a throw allows relative to it, and the
hypothesis with the highest total score wins. Everything is measured in the
image plane, so the camera view limits what can be found.

Scores and confidences are uncalibrated. They are useful for ranking, not as
probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from scipy.signal import find_peaks, peak_prominences

from ..config import SegmentationConfig
from ..schemas.common import Approach, DetectionStatus as S, MeasurementKind as K, ThrowType, ValidityStatus as V
from ..schemas.features import FeatureSet
from ..schemas.provenance import ThrowContext
from ..schemas.segmentation import (
    Event, EventCandidate, EventName as E, Phase, PhaseName as P, SegmentationResult,
)
from .segmenter import PHASE_BOUNDS, Segmenter

_WEIGHT = {V.VALID: 1.0, V.INTERPOLATED: 0.6, V.LOW_CONFIDENCE: 0.3, V.MISSING: 0.0}
_REQUIRED = ("throwing_wrist_forward", "throwing_wrist_speed", "shoulder_line_forward", "hip_line_forward",
             "foot_lead_forward", "throwing_ankle_forward", "throwing_elbow_angle_2d", "body_activity")
_REFERENCE_INTERVAL_S = 1 / 60


@dataclass
class _Signal:
    v: np.ndarray       # NaN = missing
    trust: np.ndarray   # 0..1 per sample


@dataclass
class _Hit:
    frame: int
    score: float
    signal: str
    method: str
    lo: int             # frames bounding the plausible interval
    hi: int
    evidence: dict[str, Any] = field(default_factory=dict)


def _clip01(x: float) -> float:
    return float(min(1.0, max(0.0, x)))


class HeuristicSegmenter(Segmenter):
    name = "heuristic_release_anchored"
    version = "0.2.0"

    def __init__(self, cfg: SegmentationConfig) -> None:
        self.cfg = cfg

    # ---- public -------------------------------------------------------------------------------

    def segment(self, features: FeatureSet, context: ThrowContext) -> SegmentationResult:
        by_name = {s.spec.name: s for s in features.series}
        if context.throw_type != ThrowType.BACKHAND:
            return self._failed(f"only backhand throws are supported, not {context.throw_type.value}")
        missing = [n for n in _REQUIRED if n not in by_name]
        if missing:
            return self._failed("features unavailable: " + ", ".join(missing)
                                + " (handedness and throw direction must be known)")
        self.ts = np.asarray(features.series[0].timestamps_s)
        if len(self.ts) < 5:
            return self._failed("clip has fewer than five frames")
        self.dt = float(np.median(np.diff(self.ts)))
        self.sig = {n: _Signal(np.array([np.nan if x is None else x for x in by_name[n].values], float),
                               np.array([_WEIGHT[x] for x in by_name[n].validity])) for n in _REQUIRED}

        releases = self._release_candidates()
        if not releases:
            return self._failed("no moment where the wrist is furthest forward while the shoulders open")
        hypotheses = [self._hypothesis(r) for r in releases]
        totals = [sum(h.score for h in hyp.values()) + 2 * r.score for hyp, r in zip(hypotheses, releases)]
        repeats = self._re_extensions(releases)
        best = max((i for i in range(len(releases)) if i not in repeats), key=lambda i: totals[i])
        hits = hypotheses[best]
        events = self._events(hits, releases)
        return SegmentationResult(
            segmenter=self.name, segmenter_version=self.version, events=events,
            phases=self._phases(hits, {e.name: e for e in events}, context),
            debug={"release_candidates": [{"time_s": float(self.ts[r.frame]), "hypothesis_score": round(t, 4),
                                           "re_extension": i in repeats}
                                          for i, (r, t) in enumerate(zip(releases, totals))]})

    def _failed(self, reason: str) -> SegmentationResult:
        return SegmentationResult(
            segmenter=self.name, segmenter_version=self.version, failure_reason=reason,
            events=[Event(name=n, status=S.FAILED) for n in E], phases=[Phase(name=n, status=S.FAILED) for n in P])

    # ---- helpers ------------------------------------------------------------------------------

    def _between(self, lo_s: float, hi_s: float, values: Optional[np.ndarray] = None) -> np.ndarray:
        """Frames with lo <= t <= hi, optionally only where ``values`` is finite."""
        m = (self.ts >= lo_s - 1e-9) & (self.ts <= hi_s + 1e-9)
        return np.flatnonzero(m if values is None else m & np.isfinite(values))

    def _near(self, values: np.ndarray, f: int, tol: float) -> tuple[int, int]:
        """Contiguous frames around f whose value is within ``tol`` of values[f]."""
        lo = hi = f
        while lo > 0 and abs(values[lo - 1] - values[f]) <= tol:
            lo -= 1
        while hi < len(values) - 1 and abs(values[hi + 1] - values[f]) <= tol:
            hi += 1
        return lo, hi

    def _opening(self, f: int) -> float:
        """Drop of the shoulder line from just before f to just after it."""
        sh, t, w = self.sig["shoulder_line_forward"].v, self.ts[f], self.cfg.opening_window_s
        before, after = self._between(t - w, t, sh), self._between(t, t + w, sh)
        return float(sh[before].max() - sh[after].min()) if len(before) and len(after) else 0.0

    # ---- event detectors ----------------------------------------------------------------------

    def _release_candidates(self) -> list[_Hit]:
        """Wrist furthest forward while the shoulders open towards the target."""
        fwd, speed = self.sig["throwing_wrist_forward"].v, self.sig["throwing_wrist_speed"].v
        if not np.isfinite(fwd).any() or not np.isfinite(speed).any():
            return []
        peaks, _ = find_peaks(np.where(np.isfinite(fwd), fwd, -np.inf))
        peaks = np.array([p for p in peaks if np.isfinite(fwd[p - 1]) and np.isfinite(fwd[p + 1])], dtype=int)
        prom = np.array([self._local_prominence(fwd, int(p)) for p in peaks])
        fastest = float(np.nanmax(speed)) or 1.0
        out = []
        for p, pr in zip(peaks, prom):
            opening = self._opening(int(p))
            if pr < self.cfg.min_prominence or opening < self.cfg.min_shoulder_opening / 2:
                continue
            around = self._between(self.ts[p] - 0.1, self.ts[p] + 0.1, speed)
            fast = float(speed[around].max()) / fastest if len(around) else 0.0
            score = (0.5 * _clip01(opening / (2 * self.cfg.min_shoulder_opening)) + 0.25 * _clip01(pr / 0.5)
                     + 0.25 * _clip01(fast))
            lo, hi = self._near(fwd, int(p), 0.1 * max(pr, 0.2))
            out.append(_Hit(int(p), score, "throwing_wrist_forward", "wrist_furthest_forward_while_opening",
                            max(0, lo - 1), min(len(fwd) - 1, hi + 1),
                            {"wrist_forward": float(fwd[p]), "prominence": float(pr), "shoulder_opening": opening}))
        return out

    def _re_extensions(self, releases: list[_Hit]) -> set[int]:
        """Candidates that only repeat an earlier one.

        After the release the arm can fold and stretch towards the target again. That second
        stretch looks like a release too, but it follows one at least as marked within a short
        time. The first candidate can never be a repeat, so one always remains.
        """
        t, size = self.ts, "prominence"
        return {i for i, b in enumerate(releases) for a in releases[:i]
                if t[b.frame] - t[a.frame] <= self.cfg.re_extension_window_s + 1e-9
                and a.evidence[size] >= b.evidence[size]}

    def _local_prominence(self, x: np.ndarray, p: int) -> float:
        near = self._between(self.ts[p] - 0.5, self.ts[p] + 0.5)
        seg = x[near].copy()
        seg[~np.isfinite(seg)] = np.nanmin(x)
        k = int(np.flatnonzero(near == p)[0])
        return float(peak_prominences(seg, [k])[0][0]) if 0 < k < len(seg) - 1 else 0.0

    def _hypothesis(self, rel: _Hit) -> dict[E, _Hit]:
        hits: dict[E, Optional[_Hit]] = {E.RELEASE_ESTIMATED: rel}
        hits[E.MAX_REACH_BACK] = back = self._max_reach_back(rel)
        hits[E.REACH_BACK_START] = self._reach_back_start(back) if back else None
        hits[E.PLANT_FOOT_CONTACT] = self._plant(rel)
        hits[E.SHOULDER_ROTATION_ONSET] = self._rotation_onset("shoulder_line_forward", rel)
        hits[E.HIP_ROTATION_ONSET] = self._rotation_onset("hip_line_forward", rel)
        hits[E.POWER_POCKET] = self._power_pocket(back, rel)
        hits[E.PEAK_WRIST_SPEED] = self._peak_speed(back, rel)
        hits[E.MAX_FOLLOW_THROUGH] = follow = self._follow_through(rel)
        first = hits[E.REACH_BACK_START] or back or rel
        hits[E.MOVEMENT_START] = self._quiet_edge(first, forwards=False)
        hits[E.MOVEMENT_END] = self._quiet_edge(follow or rel, forwards=True)
        return {k: v for k, v in hits.items() if v is not None}

    def _max_reach_back(self, rel: _Hit) -> Optional[_Hit]:
        fwd = self.sig["throwing_wrist_forward"].v
        lo, hi = self.cfg.reach_back_to_release_s
        idx = self._between(self.ts[rel.frame] - hi, self.ts[rel.frame] - lo, fwd)
        if not len(idx):
            return None
        f = int(idx[fwd[idx].argmin()])
        depth = float(fwd[rel.frame] - fwd[f])
        # At the first frame the wrist may have been further back before the clip began.
        if depth < self.cfg.min_reach_back_depth or f == 0:
            return None
        a, b = self._near(fwd, f, 0.05 * depth)
        return _Hit(f, _clip01(0.4 + 0.6 * depth / 1.5), "throwing_wrist_forward", "wrist_furthest_back_before_release",
                    a, b, {"wrist_forward": float(fwd[f]), "forward_travel_to_release": depth})

    def _reach_back_start(self, back: _Hit) -> Optional[_Hit]:
        fwd = self.sig["throwing_wrist_forward"].v
        idx = self._between(self.ts[back.frame] - self.cfg.reach_back_search_s, self.ts[back.frame], fwd)
        if len(idx) < 2:
            return None
        top = int(idx[fwd[idx].argmax()])
        size = float(fwd[top] - fwd[back.frame])
        if size < self.cfg.min_reach_back_depth:
            return None
        level = fwd[top] - self.cfg.onset_fraction * size
        f = int(idx[fwd[idx] >= level][-1])
        in_progress = bool(top == idx[0])  # already moving back when the search (or the clip) starts
        return _Hit(f, _clip01(0.4 + 0.6 * size / 1.5) * (0.5 if in_progress else 1.0), "throwing_wrist_forward",
                    "last_time_near_forward_position", min(top, f), min(f + 1, back.frame),
                    {"backward_travel": size, "already_moving_at_search_start": in_progress})

    def _plant(self, rel: _Hit) -> Optional[_Hit]:
        """The front foot lands when it stops moving ahead of the pelvis while the stance widens.

        The stance itself keeps widening after contact, because the body moves on over the
        planted foot and the rear foot drags. Both signals are independent of camera pan.
        """
        lead = self.sig["foot_lead_forward"].v
        idx = self._between(self.ts[rel.frame] - self.cfg.plant_search_s, self.ts[rel.frame], lead)
        if len(idx) < 3:
            return None
        top = int(idx[lead[idx].argmax()])
        before = idx[idx <= top]
        low = int(before[lead[before].argmin()])
        growth = float(lead[top] - lead[low])
        if growth < self.cfg.min_stance_growth or lead[top] <= 0:
            return None
        ankle = self.sig["throwing_ankle_forward"].v
        rising = before[(before >= low) & np.isfinite(ankle[before])]
        if not len(rising):
            return None
        front = int(rising[ankle[rising].argmax()])
        advance = float(ankle[front] - ankle[rising].min())
        if advance <= 0:
            return None

        def reached(share: float) -> int:
            return int(rising[ankle[rising] >= ankle[front] - (1 - share) * advance][0])

        f = reached(self.cfg.plant_advance_fraction)
        return _Hit(f, 0.4 + 0.4 * _clip01(growth / 1.0), "throwing_ankle_forward", "front_foot_stops_advancing",
                    min(reached(0.8), f), front,
                    {"stance_width": float(lead[top]), "stance_growth": growth, "foot_advance": advance})

    def _rotation_onset(self, name: str, rel: _Hit) -> Optional[_Hit]:
        line, t = self.sig[name].v, self.ts[rel.frame]
        before = self._between(t - 0.3, t + 0.1, line)
        if not len(before):
            return None
        top = int(before[line[before].argmax()])
        after = self._between(self.ts[top], t + self.cfg.opening_window_s, line)
        drop = float(line[top] - line[after].min())
        if drop < 0.15:
            return None
        f = int(after[line[after] >= line[top] - self.cfg.onset_fraction * drop][-1])
        return _Hit(f, _clip01(0.2 + 0.4 * drop), name, "visible_opening_begins", min(top, f), min(f + 1, len(line) - 1),
                    {"opening": drop, "note": "rotation close to the throw line is nearly invisible in 2D, so this is late"})

    def _power_pocket(self, back: Optional[_Hit], rel: _Hit) -> Optional[_Hit]:
        elbow = self.sig["throwing_elbow_angle_2d"].v
        start = self.ts[back.frame] if back else self.ts[rel.frame] - 0.4
        idx = self._between(start, self.ts[rel.frame], elbow)
        if len(idx) < 3:
            return None
        f = int(idx[elbow[idx].argmin()])
        flexion = float(min(elbow[idx[idx <= f]].max(), elbow[idx[idx >= f]].max()) - elbow[f])
        if flexion < self.cfg.min_elbow_flexion_deg:
            return None
        a, b = self._near(elbow, f, 0.2 * flexion)
        return _Hit(f, _clip01(0.3 + flexion / 180), "throwing_elbow_angle_2d", "elbow_most_bent_during_pull", a, b,
                    {"elbow_angle_2d": float(elbow[f]), "flexion": flexion})

    def _peak_speed(self, back: Optional[_Hit], rel: _Hit) -> Optional[_Hit]:
        speed = self.sig["throwing_wrist_speed"].v
        start = self.ts[back.frame] if back else self.ts[rel.frame] - 0.4
        idx = self._between(start, self.ts[rel.frame] + self.cfg.peak_after_release_s, speed)
        if not len(idx):
            return None
        f = int(idx[speed[idx].argmax()])
        a, b = self._near(speed, f, 0.1 * speed[f])
        return _Hit(f, 0.8 if idx[0] < f < idx[-1] else 0.4, "throwing_wrist_speed", "maximum_speed_in_throw", a, b,
                    {"speed": float(speed[f])})

    def _follow_through(self, rel: _Hit) -> Optional[_Hit]:
        fwd = self.sig["throwing_wrist_forward"].v
        idx = self._between(self.ts[rel.frame], self.ts[rel.frame] + self.cfg.follow_through_search_s)
        seg = fwd[idx]
        for k in range(1, len(seg) - 1):
            if np.isfinite(seg[k - 1:k + 2]).all() and seg[k] <= seg[k - 1] and seg[k] < seg[k + 1]:
                travel = float(fwd[rel.frame] - seg[k])
                if travel >= self.cfg.min_follow_through:
                    f = int(idx[k])
                    a, b = self._near(fwd, f, 0.05 * travel)
                    return _Hit(f, _clip01(0.4 + 0.3 * travel), "throwing_wrist_forward",
                                "wrist_first_turning_point_after_release", a, b, {"travel_after_release": travel})
        return None

    def _quiet_edge(self, ref: _Hit, forwards: bool) -> Optional[_Hit]:
        """Edge of the nearest quiet stretch before/after ``ref``. None if the clip has none."""
        act = self.sig["body_activity"].v
        if not np.isfinite(act).any():
            return None
        level = self.cfg.quiet_activity_fraction * float(np.nanmax(act))
        order = range(ref.frame, len(act)) if forwards else range(ref.frame, -1, -1)
        start: Optional[int] = None
        for f in order:
            if np.isfinite(act[f]) and act[f] <= level:
                start = f if start is None else start
                if abs(self.ts[f] - self.ts[start]) >= self.cfg.quiet_duration_s:
                    return _Hit(start, 0.7, "body_activity", "edge_of_quiet_stretch", max(0, start - 1),
                                min(len(act) - 1, start + 1), {"activity_threshold": level})
            else:
                start = None
        return None

    # ---- results ------------------------------------------------------------------------------

    def _rate(self) -> float:
        """Confidence factor below 1 when sampling is coarser than 60 FPS."""
        return min(1.0, (_REFERENCE_INTERVAL_S / self.dt) ** 0.5)

    def _trust(self, hit: _Hit) -> float:
        near = self._between(self.ts[hit.frame] - 0.05, self.ts[hit.frame] + 0.05)
        return float(self.sig[hit.signal].trust[near].mean())

    def _window(self, hit: _Hit) -> tuple[float, float]:
        half = self.dt / 2
        return (max(float(self.ts[0]), float(self.ts[hit.lo]) - half), min(float(self.ts[-1]), float(self.ts[hit.hi]) + half))

    def _violations(self, hits: dict[E, _Hit]) -> dict[E, list[str]]:
        """Soft expectations. They are recorded and lower confidence, never enforced."""
        out: dict[E, list[str]] = {}

        def expect(first: E, second: E, tolerance_s: float = 0.0) -> None:
            if first in hits and second in hits:
                late = self.ts[hits[first].frame] - self.ts[hits[second].frame]
                if late > tolerance_s + 1e-9:
                    out.setdefault(first, []).append(f"{first.value} is {late * 1000:.0f} ms after {second.value}")

        expect(E.PEAK_WRIST_SPEED, E.RELEASE_ESTIMATED, self.dt)
        expect(E.MAX_REACH_BACK, E.SHOULDER_ROTATION_ONSET, self.dt)
        return out

    def _events(self, hits: dict[E, _Hit], releases: list[_Hit]) -> list[Event]:
        rate = self._rate()
        violations = self._violations(hits)
        proxies = (E.SHOULDER_ROTATION_ONSET, E.HIP_ROTATION_ONSET)
        out = []
        for name in E:
            hit = hits.get(name)
            kind = K.PROXY if name in proxies else K.ESTIMATED
            if hit is None:
                out.append(Event(name=name, status=S.MISSING, kind=kind))
                continue
            trust, bad = self._trust(hit), violations.get(name, [])
            conf = _clip01(hit.score * trust * rate * 0.7 ** len(bad))
            considered = releases if name == E.RELEASE_ESTIMATED else [hit]
            out.append(Event(
                name=name, status=S.DETECTED if conf >= self.cfg.min_detected_confidence else S.LOW_CONFIDENCE,
                time_s=float(self.ts[hit.frame]), frame_index=hit.frame, window_s=self._window(hit),
                confidence=round(conf, 3), kind=kind, method=hit.method, constraint_violations=bad,
                candidates=[EventCandidate(time_s=float(self.ts[c.frame]), frame_index=c.frame, score=round(c.score, 4),
                                           method=c.method, evidence=c.evidence) for c in considered],
                debug={"signal": hit.signal, "score": round(hit.score, 4), "signal_trust": round(trust, 3),
                       "frame_rate_factor": round(rate, 3)}))
        return out

    def _phases(self, hits: dict[E, _Hit], events: dict[E, Event], context: ThrowContext) -> list[Phase]:
        out: dict[P, Phase] = {}

        def span(name: P, a: E, b: E) -> None:
            ea, eb = events[a], events[b]
            if ea.time_s is None or eb.time_s is None or eb.time_s <= ea.time_s:
                return
            conf = min(ea.confidence, eb.confidence)
            out[name] = Phase(
                name=name, status=S.DETECTED if conf >= self.cfg.min_detected_confidence else S.LOW_CONFIDENCE,
                start_s=ea.time_s, end_s=eb.time_s, start_window_s=ea.window_s, end_window_s=eb.window_s,
                confidence=conf, method="between_events", bounding_events=[a, b])

        for name, (a, b) in PHASE_BOUNDS.items():
            span(name, a, b)

        release = events[E.RELEASE_ESTIMATED]
        assert release.time_s is not None  # the hypothesis always contains it
        accel = self._acceleration(hits)
        if accel is not None:
            conf = min(release.confidence, accel[1])
            out[P.ACCELERATION] = Phase(
                name=P.ACCELERATION, status=S.DETECTED if conf >= self.cfg.min_detected_confidence else S.LOW_CONFIDENCE,
                start_s=float(self.ts[accel[0]]), end_s=release.time_s, end_window_s=release.window_s, confidence=conf,
                method="wrist_forward_speed_rise", bounding_events=[E.RELEASE_ESTIMATED])

        cross = self._x_step(hits)
        if cross is not None:
            a, b, conf = cross
            out[P.X_STEP] = Phase(
                name=P.X_STEP, status=S.DETECTED if conf >= self.cfg.min_detected_confidence else S.LOW_CONFIDENCE,
                start_s=float(self.ts[a]), end_s=float(self.ts[b]), confidence=conf, method="feet_cross")
        start = events[E.MOVEMENT_START]
        if start.time_s is not None:
            if start.time_s > 0:
                out[P.SETUP] = Phase(name=P.SETUP, status=start.status, start_s=0.0, end_s=start.time_s,
                                     end_window_s=start.window_s, confidence=start.confidence,
                                     method="before_movement_start", bounding_events=[E.MOVEMENT_START])
            if cross is not None and self.ts[cross[0]] > start.time_s:
                conf = min(start.confidence, cross[2])
                out[P.RUN_UP] = Phase(
                    name=P.RUN_UP, status=S.DETECTED if conf >= self.cfg.min_detected_confidence else S.LOW_CONFIDENCE,
                    start_s=start.time_s, end_s=float(self.ts[cross[0]]), start_window_s=start.window_s,
                    confidence=conf, method="movement_start_to_x_step", bounding_events=[E.MOVEMENT_START])

        still = context.approach == Approach.STANDSTILL
        return [out.get(n) or Phase(name=n, status=S.NOT_APPLICABLE if still and n in (P.RUN_UP, P.X_STEP) else S.MISSING)
                for n in P]

    def _acceleration(self, hits: dict[E, _Hit]) -> Optional[tuple[int, float]]:
        """First frame of the final forward speed rise of the wrist before release."""
        back = hits.get(E.MAX_REACH_BACK)
        if back is None:
            return None
        fwd = self.sig["throwing_wrist_forward"]
        idx = np.arange(back.frame, hits[E.RELEASE_ESTIMATED].frame + 1)
        if not np.isfinite(fwd.v[idx]).all():
            return None
        v = np.diff(fwd.v[idx]) / np.diff(self.ts[idx])
        peak = int(v.argmax())
        if v[peak] < self.cfg.min_pull_speed:
            return None
        slow = np.flatnonzero(v[:peak] < self.cfg.acceleration_fraction * v[peak])
        first = int(slow[-1]) + 1 if len(slow) else 0
        return int(idx[first]), round(_clip01(0.8 * self._rate() * float(fwd.trust[idx].mean())), 3)

    def _x_step(self, hits: dict[E, _Hit]) -> Optional[tuple[int, int, float]]:
        """The rear foot passes the front foot before the plant, then the order is restored."""
        lead = self.sig["foot_lead_forward"]
        end = hits.get(E.PLANT_FOOT_CONTACT) or hits[E.RELEASE_ESTIMATED]
        idx = self._between(self.ts[end.frame] - self.cfg.x_step_search_s, self.ts[end.frame], lead.v)
        crossed = idx[lead.v[idx] < 0]
        if not len(crossed) or lead.v[crossed].min() > -self.cfg.min_cross_step:
            return None
        deepest = int(crossed[lead.v[crossed].argmin()])
        after = idx[(idx > deepest) & (lead.v[idx] >= 0)]
        before = idx[(idx < deepest) & (lead.v[idx] >= 0)]
        if not len(after) or not len(before):
            return None  # the crossing is cut off by the clip
        a = int(before[-1])
        while a > idx[0] and lead.v[a - 1] > lead.v[a]:
            a -= 1
        b = int(after[0])
        return a, b, round(_clip01(0.8 * self._rate() * (0.5 + 0.5 * _clip01(-lead.v[deepest] / 0.5))
                                    * lead.trust[a:b + 1].mean()), 3)
