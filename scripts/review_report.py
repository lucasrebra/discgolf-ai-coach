#!/usr/bin/env python3
"""Build a self-contained page (in Spanish) that shows labels next to predictions for every annotated throw.

    python scripts/review_report.py --labels outputs            # a person's annotations
    python scripts/review_report.py --labels outputs/revision_ia

Only reads results; writes LABELS/informe.html. Everything shown is computed from the stored files,
except the optional LABELS/conclusiones.txt (one paragraph per line), which is shown as written.
"""

from __future__ import annotations

import argparse
import base64
import os
import sys
from html import escape
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from motion_engine.annotation import list_throws, load_annotation  # noqa: E402
from motion_engine.annotation.store import NAMES  # noqa: E402
from motion_engine.evaluation import ThrowPair, evaluate, load_evaluation_config  # noqa: E402
from motion_engine.io import read_json, write_text_atomic  # noqa: E402
from motion_engine.schemas import AnnotationStatus, EventName, PredictedEvents, PredictedPhases  # noqa: E402

LABEL, PRED, MUTED = "#2a78d6", "#eb6834", "#5b6770"
STRIPS = (EventName.RELEASE_ESTIMATED, EventName.PLANT_FOOT_CONTACT, EventName.MAX_REACH_BACK)


def ms(x: float) -> str:
    return f"{x * 1000:+.0f} ms" if abs(x) >= 0.0005 else "0 ms"


def grab(video: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    """Decode in order, so that frame numbers are exact."""
    cap, out, i = cv2.VideoCapture(str(video)), {}, 0
    while wanted and i <= max(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            out[i] = frame
        i += 1
    cap.release()
    return out


def crop(frame: np.ndarray, points: list) -> str:
    h, w = frame.shape[:2]
    xy = np.array([p[:2] for p in points if p and p[0] is not None], float).reshape(-1, 2)
    if len(xy):
        lo, hi = xy.min(0) * [w, h], xy.max(0) * [w, h]
        side = int(min(h, max(hi - lo) * 1.35))
        cx, cy = (lo + hi) / 2
        x, y = int(np.clip(cx - side / 2, 0, w - side)), int(np.clip(cy - side / 2, 0, h - side))
        frame = frame[y:y + side, x:x + side]
    s = 260 / frame.shape[0]
    jpg = cv2.imencode(".jpg", cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                       [cv2.IMWRITE_JPEG_QUALITY, 82])[1]
    return "data:image/jpeg;base64," + base64.b64encode(jpg).decode()


def timeline(pair: ThrowPair, end: float) -> str:
    left, right, row = 235, 165, 30
    width, height = 1000, row * len(EventName) + 34
    sx = lambda t: left + (width - left - right) * t / end  # noqa: E731
    out = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Marcas y estimaciones de {escape(pair.throw_id)}">']
    step = 0.5 if end > 1.6 else 0.2
    for k in range(int(end / step + 1e-6) + 1):
        x = sx(k * step)
        out.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{height - 26}" stroke="#e3e7ea"/>'
                   f'<text x="{x:.1f}" y="{height - 8}" text-anchor="middle" class="ax">{k * step:.1f} s</text>')
    labels = {e.name: e for e in pair.annotation.events}
    preds = {e.name: e for e in pair.events.events}
    for i, name in enumerate(EventName):
        y, lab, pr = 4 + row * (i + .5), labels.get(name), preds[name]
        out.append(f'<text x="{left - 14}" y="{y + 4:.1f}" text-anchor="end" class="nm">{escape(NAMES[name])}</text>')
        if pr.time_s is not None:
            if pr.window_s:
                a, b = (sx(min(max(v, 0), end)) for v in pr.window_s)
                out.append(f'<rect x="{a:.1f}" y="{y - 5:.1f}" width="{max(b - a, 2):.1f}" height="10" rx="4" fill="{PRED}" opacity=".25"/>')
            x = sx(pr.time_s)
            out.append(f'<path d="M{x:.1f} {y - 10:.1f} l10 10 l-10 10 l-10 -10 z" fill="{PRED}" stroke="#fff" stroke-width="1.5">'
                       f'<title>Algoritmo: {pr.time_s:.3f} s, confianza {pr.confidence:.2f}</title></path>')
        if lab is not None and lab.time_s is not None:
            fill = "#fff" if lab.uncertain else LABEL
            out.append(f'<circle cx="{sx(lab.time_s):.1f}" cy="{y:.1f}" r="4.5" fill="{fill}" stroke="{LABEL}" stroke-width="2">'
                       f'<title>Marca: {lab.time_s:.3f} s{" (dudosa)" if lab.uncertain else ""}</title></circle>')
        if lab is None or (lab.time_s is None and not lab.absent):
            note = "sin marcar"
        elif lab.absent:
            note = "no sale en el clip" if pr.time_s is None else "no debería salir"
        elif pr.time_s is None:
            note = "no encontrado"
        else:
            assert lab.time_s is not None
            note = ms(pr.time_s - lab.time_s) + (" (dudosa)" if lab.uncertain else "")
        out.append(f'<text x="{width - right + 14}" y="{y + 4:.1f}" class="nt">{note}</text>')
    return "".join(out) + "</svg>"


def strips(pair: ThrowPair, results: Path, ts: list[float]) -> str:
    video = next((results / v for v in ("filtered_video.mp4", "annotated_video.mp4") if (results / v).is_file()), None)
    pose = results / "filtered_pose.json"
    if video is None or not pose.is_file():
        return "<p>No hay vídeo con esqueleto para este lanzamiento.</p>"
    coords = read_json(pose)["image"]["coords"]
    index = lambda t: min(range(len(ts)), key=lambda i: abs(ts[i] - t))  # noqa: E731
    labels = {e.name: e for e in pair.annotation.events}
    preds = {e.name: e for e in pair.events.events}
    rows = [(n, labels[n].time_s if n in labels else None, preds[n].time_s) for n in STRIPS]
    images = grab(video, {index(t) for _, a, b in rows for t in (a, b) if t is not None})
    out = []
    for name, a, b in rows:
        cells = ""
        for title, t, cls in (("Marca", a, "l"), ("Algoritmo", b, "p")):
            if t is not None and index(t) in images:
                i = index(t)
                cells += (f'<figure class="{cls}"><img src="{crop(images[i], coords[i])}" alt="{title}: {escape(NAMES[name])}">'
                          f'<figcaption><b>{title}</b> · {t:.2f} s · fotograma {i}</figcaption></figure>')
            else:
                cells += f'<figure class="{cls} none"><div>{"No sale en el clip" if cls == "l" else "No encontrado"}</div><figcaption><b>{title}</b></figcaption></figure>'
        out.append(f'<div class="strip"><h4>{escape(NAMES[name])}</h4><div class="two">{cells}</div></div>')
    return f'<div class="strips">{"".join(out)}</div>'


def summary(group: dict, tolerance: str) -> str:
    rows = []
    for name in EventName:
        e = group["events"][name.value]
        labelled = e["found"] + e["missed"]
        error = late = close = "–"
        if e["found"]:
            error = f"{e['mean_absolute_error_s'] * 1000:.0f} ms"
            late = ", ".join(f"{x * 1000:+.0f}" for x in sorted(e["errors_s"]))
            close = f"{e['within_tolerance'][tolerance]} de {e['found']}"
        found = f"{e['found']} de {labelled}" if labelled else "–"
        rows.append(f"<tr><th>{escape(NAMES[name])}</th><td>{found}</td><td>{close}</td><td>{error}</td>"
                    f"<td>{late}</td><td>{e['uncertain_label'] or '–'}</td></tr>")
    return ("<table><thead><tr><th>Evento</th><th>Encontrado</th><th>Cerca</th><th>Error medio</th>"
            "<th>Error en cada clip (ms, + = tarde)</th><th>Marcas dudosas, no cuentan</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


CSS = """body{font:16px/1.5 system-ui,"Noto Sans",sans-serif;color:#1f2933;background:#fff;margin:0}
main{max-width:1080px;margin:0 auto;padding:28px 20px 80px}h1{font-size:28px;margin:0 0 4px}h2{font-size:22px;margin:48px 0 8px}
h3{font-size:19px;margin:44px 0 6px;border-top:1px solid #d5dbdf;padding-top:26px}h4{font-size:15px;margin:0 0 6px}
.who{background:#fff4e5;border:1px solid #f0c98b;border-radius:8px;padding:12px 16px;margin:18px 0}.mut{color:#5b6770}
table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;padding:7px 10px;border-bottom:1px solid #e3e7ea;font-variant-numeric:tabular-nums}
thead th{color:#5b6770;font-size:13px;vertical-align:bottom}tbody th{font-weight:500}.scroll{overflow-x:auto}
svg{width:100%;min-width:760px;display:block}.ax{font-size:12px;fill:#5b6770}.nm{font-size:13px;fill:#1f2933}.nt{font-size:13px;fill:#1f2933}
.key{display:flex;gap:22px;flex-wrap:wrap;font-size:14px;margin:10px 0}.key svg{width:18px;min-width:18px;height:16px;display:inline-block;vertical-align:-3px;margin-right:6px}
.strips{display:grid;grid-template-columns:repeat(auto-fit,minmax(310px,1fr));gap:20px;margin:14px 0}.two{display:grid;grid-template-columns:1fr 1fr;gap:8px}
figure{margin:0;border-top:4px solid}figure.l{border-color:#2a78d6}figure.p{border-color:#eb6834}img{width:100%;display:block}figcaption{font-size:12.5px;padding-top:4px}
.none div{aspect-ratio:1;display:grid;place-items:center;background:#f2f4f5;color:#5b6770;font-size:14px;text-align:center}video{max-width:100%;max-height:420px;background:#000}"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, default=Path("outputs"), help="directory whose throws hold the annotations")
    ap.add_argument("--results", type=Path, default=Path("outputs"), help="directory with the full results")
    args = ap.parse_args()
    cfg = load_evaluation_config()
    tolerance = f"{cfg.tolerances_s[len(cfg.tolerances_s) // 2]:g}"
    pairs, times = [], {}
    for d in list_throws(args.labels):
        ann = load_annotation(d)
        if ann is None or ann.status not in (AnnotationStatus.COMPLETE, AnnotationStatus.REVIEWED) or not (d / "predicted_events.json").is_file():
            continue
        times[d.name] = read_json(d / "frame_timeline.json")["timestamps_s"]
        rate = read_json(d / "metadata.json")["video"]["frame_rate"]
        pairs.append(ThrowPair(d.name, rate["max_interval_s"] or 0.0, ann,
                               PredictedEvents.model_validate(read_json(d / "predicted_events.json")),
                               PredictedPhases.model_validate(read_json(d / "predicted_phases.json"))))
    if not pairs:
        print(f"error: no complete annotations in {args.labels}", file=sys.stderr)
        return 2
    report = evaluate(pairs, cfg)
    ai = [p for p in pairs if p.annotation.annotator_id.startswith("ia_")]
    seen = sum(p.annotation.based_on_prediction is not None for p in pairs)
    html = [f'<!DOCTYPE html><html lang="es"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Estado del algoritmo</title><style>{CSS}</style><main>',
            "<h1>Estado del algoritmo</h1>", f'<p class="mut">{len(pairs)} lanzamientos comparados con marcas hechas mirando los fotogramas.</p>']
    if ai:
        html.append(f'<p class="who"><b>Estas marcas las ha hecho una IA, no una persona</b> ({len(ai)} de {len(pairs)} lanzamientos), '
                    f'y en {seen} ya había visto las predicciones. Sirven para orientarse, no para validar el algoritmo.</p>')
    notes = args.labels / "conclusiones.txt"
    if notes.is_file():
        html.append("<h2>Qué se ve</h2>" + "".join(f"<p>{escape(x)}</p>" for x in notes.read_text().splitlines() if x.strip()))
    for key, title in (("new_videos", "Resultados en vídeos nuevos"),
                       ("development_videos", "Vídeos usados para crear las reglas (no demuestran nada)")):
        if report[key]:
            html.append(f'<h2>{title}</h2><p class="mut">«Cerca» significa a {float(tolerance) * 1000:.0f} ms o menos de la marca, '
                        f'unos dos fotogramas a 30 FPS.</p><div class="scroll">{summary(report[key], tolerance)}</div>')
    html.append('<h2>Lanzamiento a lanzamiento</h2><div class="key">'
                f'<span><svg viewBox="0 0 18 16"><circle cx="9" cy="8" r="5.5" fill="{LABEL}"/></svg>Marca</span>'
                f'<span><svg viewBox="0 0 18 16"><circle cx="9" cy="8" r="5" fill="#fff" stroke="{LABEL}" stroke-width="2"/></svg>Marca dudosa</span>'
                f'<span><svg viewBox="0 0 18 16"><path d="M9 1l7 7l-7 7l-7-7z" fill="{PRED}"/></svg>Algoritmo</span>'
                f'<span><svg viewBox="0 0 18 16"><rect x="0" y="4" width="18" height="8" rx="3" fill="{PRED}" opacity=".25"/></svg>Margen que da el algoritmo</span></div>')
    for p in pairs:
        ts, results = times[p.throw_id], args.results / p.throw_id
        html.append(f"<h3>{escape(p.throw_id)}</h3>")
        if p.events.failure_reason:
            html.append("<p><b>El algoritmo no encontró el lanzamiento</b> y avisó de ello.</p>")
        html.append(f'<div class="scroll">{timeline(p, max(ts))}</div>{strips(p, results, ts)}')
        clip = results / ("segmented_video.mp4" if (results / "segmented_video.mp4").is_file() else "filtered_video.mp4")
        if clip.is_file():
            html.append(f'<video controls preload="metadata" src="{escape(os.path.relpath(clip, args.labels))}"></video>')
    out = args.labels / "informe.html"
    write_text_atomic(out, "".join(html) + "</main></html>")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
