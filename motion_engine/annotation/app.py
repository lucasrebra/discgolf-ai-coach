"""Streamlit annotation tool. Start it with ``python app.py annotate``.

Predictions are hidden by default, so labels can be used to measure error.
Showing them is recorded in the annotation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:  # streamlit runs this file as a script
    sys.path.insert(0, str(ROOT))

import cv2
import streamlit as st

from motion_engine.annotation.store import (
    ANNOTATED_PHASES, DEFINITIONS, AnnotationConflict, list_throws, load_annotation, new_annotation, order_problems,
    prediction_id, put_event, put_phase, save_annotation, unlabelled,
)
from motion_engine.io import read_json
from motion_engine.schemas import (
    AnnotatedEvent, AnnotatedPhase, AnnotationStatus, EventName, FrameTimeline, ManualAnnotation, VideoMetadata,
)
from motion_engine.video_processing import VideoReader

CHUNK = 48
MAX_SIDE = 1000


@st.cache_data(max_entries=6, show_spinner="Reading video…")
def load_chunk(throw_dir: str, chunk: int, sha256: str) -> list[bytes]:
    """JPEG frames of one chunk, decoded sequentially so that indices are exact."""
    d = Path(throw_dir)
    meta = VideoMetadata.model_validate(read_json(d / "metadata.json")["video"])
    reader = VideoReader(meta.path, meta, FrameTimeline.model_validate(read_json(d / "frame_timeline.json")))
    out = []
    for fr in reader.frames(start=chunk * CHUNK, stop=(chunk + 1) * CHUNK):
        scale = min(1.0, MAX_SIDE / max(fr.image.shape[:2]))
        img = cv2.resize(fr.image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else fr.image
        out.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
    return out


def label(name: str) -> str:
    return name.replace("_", " ").capitalize()


def store(throw: Path, ann: ManualAnnotation) -> None:
    try:
        st.session_state["ann"] = save_annotation(throw, ann)
    except AnnotationConflict as e:
        st.session_state["error"] = f"Not saved: {e}"


def main() -> None:
    st.set_page_config(page_title="Throw annotation", layout="wide")
    root = Path(os.environ.get("MOTION_ENGINE_OUTPUTS", ROOT / "outputs"))
    throws = list_throws(root)
    if not throws:
        st.info(f"No ingested throws in {root}. Run `python app.py ingest` first.")
        return

    with st.sidebar:
        st.header("Throw annotation")
        name = st.selectbox("Throw", [t.name for t in throws], key="throw")
        annotator = st.text_input("Your annotator id", key="annotator", help="A pseudonym, not your real name.").strip()
    throw = root / name
    if not annotator:
        st.info("Enter an annotator id in the sidebar to start.")
        return

    if st.session_state.get("loaded") != (name, annotator):
        st.session_state.update(loaded=(name, annotator), frame=0, show_predictions=False,
                                ann=load_annotation(throw) or new_annotation(throw, annotator))
        st.session_state.pop("error", None)
    ann: ManualAnnotation = st.session_state["ann"]
    if ann.annotator_id != annotator:
        st.error(f"This throw was already annotated by “{ann.annotator_id}”. Use that id to edit it.")
        return
    if error := st.session_state.pop("error", None):
        st.error(error)

    ts = FrameTimeline.model_validate(read_json(throw / "frame_timeline.json")).timestamps_s
    meta = VideoMetadata.model_validate(read_json(throw / "metadata.json")["video"])

    def step(n: int) -> None:
        st.session_state["frame"] = min(max(st.session_state["frame"] + n, 0), len(ts) - 1)

    def jump(t: float) -> None:
        st.session_state["frame"] = min(range(len(ts)), key=lambda i: abs(ts[i] - t))

    def shown() -> None:
        if st.session_state["show_predictions"] and ann.based_on_prediction is None:
            store(throw, ann.model_copy(update={"based_on_prediction": prediction_id(throw)}))

    with st.sidebar:
        has_predictions = prediction_id(throw) is not None
        st.toggle("Show predictions", key="show_predictions", on_change=shown, disabled=not has_predictions,
                  help="Seeing them first biases your labels. Once shown, this is recorded for this throw.")
        if ann.based_on_prediction:
            st.caption("Predictions were shown for this throw.")
        left = unlabelled(ann)
        total = len(EventName) + len(ANNOTATED_PHASES)
        st.progress((total - len(left)) / total, text=f"{total - len(left)} of {total} labelled")
        st.write(f"Status: **{label(ann.status.value)}**")
        st.button("Mark as complete", disabled=bool(left) or ann.status == AnnotationStatus.COMPLETE, type="primary",
                  on_click=lambda: store(throw, ann.model_copy(update={"status": AnnotationStatus.COMPLETE})),
                  help="Available once every item has a time or is marked as not in the clip.")
        for problem in order_problems(ann):
            st.warning(label(problem))
        st.caption("Every change is saved at once.")

    predicted = {}
    if st.session_state["show_predictions"] and has_predictions:
        predicted = {e["name"]: e["time_s"] for e in read_json(throw / "predicted_events.json")["events"]}

    video_col, label_col = st.columns([3, 2], gap="large")
    with video_col:
        frame = st.slider("Frame", 0, len(ts) - 1, key="frame")
        for col, n in zip(st.columns(4), (-5, -1, 1, 5)):
            col.button(f"{n:+d} frame" + ("s" if abs(n) > 1 else ""), on_click=step, args=(n,), key=f"step{n}",
                       width="stretch")
        if Path(meta.path).is_file():
            images = load_chunk(str(throw), frame // CHUNK, meta.sha256)
            if frame % CHUNK < len(images):
                st.image(images[frame % CHUNK], width="stretch")
            else:
                st.error("This frame could not be decoded.")
        else:
            st.error(f"Source video not found: {meta.path}")
        st.write(f"**{ts[frame]:.3f} s** · frame {frame} of {len(ts) - 1}")

    now = ts[frame]
    # Fixed height: the list scrolls while the frame stays in view.
    with label_col, st.container(height=820, border=False):
        st.subheader("Events")
        st.caption("Set = happens in the frame shown. Absent = not in the clip. Unsure = keep it out of the error statistics.")
        done = {e.name: e for e in ann.events}
        for ev in EventName:
            cur = done.get(ev) or AnnotatedEvent(name=ev)
            key = ev.value
            with st.container(border=True):
                state = ("not in the clip" if cur.absent else "—" if cur.time_s is None else f"{cur.time_s:.3f} s")
                hint = f" · predicted {predicted[key]:.3f} s" if predicted.get(key) is not None else ""
                st.markdown(f"**{label(key)}**: {state}{' (uncertain)' if cur.uncertain else ''}{hint}",
                            help=DEFINITIONS[ev])
                a, b, c, d = st.columns(4)
                a.button("Set", key=f"set_{key}", width="stretch", on_click=lambda c=cur: store(
                    throw, put_event(ann, c.model_copy(update={"time_s": now, "absent": False}))))
                b.button("Go to", key=f"go_{key}", width="stretch", disabled=cur.time_s is None, on_click=jump,
                         args=(cur.time_s or 0.0,))
                c.button("Absent", key=f"absent_{key}", width="stretch", on_click=lambda c=cur: store(
                    throw, put_event(ann, AnnotatedEvent(name=c.name, absent=True))))
                d.button("Unsure", key=f"unsure_{key}", width="stretch", disabled=cur.time_s is None,
                         on_click=lambda c=cur: store(
                             throw, put_event(ann, c.model_copy(update={"uncertain": not c.uncertain}))))
        st.subheader("Phases")
        st.caption("The other phases follow from the events.")
        marked = {p.name: p for p in ann.phases}
        for ph in ANNOTATED_PHASES:
            cur_p = marked.get(ph) or AnnotatedPhase(name=ph)
            key = ph.value
            with st.container(border=True):
                def show(t: float | None) -> str:
                    return "—" if t is None else f"{t:.3f} s"
                state = "not in the clip" if cur_p.absent else f"{show(cur_p.start_s)} to {show(cur_p.end_s)}"
                st.markdown(f"**{label(key)}**: {state}", help=DEFINITIONS[ph])
                a, b, c = st.columns(3)
                a.button("Starts here", key=f"start_{key}", width="stretch", on_click=lambda p=cur_p: store(
                    throw, put_phase(ann, p.model_copy(update={"start_s": now, "absent": False}))))
                b.button("Ends here", key=f"end_{key}", width="stretch", on_click=lambda p=cur_p: store(
                    throw, put_phase(ann, p.model_copy(update={"end_s": now, "absent": False}))))
                c.button("Absent", key=f"absent_{key}", width="stretch", on_click=lambda p=cur_p: store(
                    throw, put_phase(ann, AnnotatedPhase(name=p.name, absent=True))))


main()
