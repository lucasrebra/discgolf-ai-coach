"""One self-contained page with the comments for several throws and the frames they are based on."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from motion_engine.io import read_json
from motion_engine.schemas import FilteredPose, MotionSignature, NormalizedPose, PredictedEvents

from .advice import Comment, Rules, Verdict, blocked, comment_on

_LABEL = {Verdict.GOOD: ("✓", "Bien"), Verdict.IMPROVE: ("→", "A mejorar"), Verdict.UNSURE: ("?", "No lo sé")}
_ORDER = [Verdict.IMPROVE, Verdict.GOOD, Verdict.UNSURE]

_CSS = """
:root{--bg:#f7f7f4;--card:#fff;--ink:#1d2421;--soft:#5b6661;--line:#dcdfd9;--good:#1b7a4b;--improve:#a34a00;--unsure:#5b6661}
@media(prefers-color-scheme:dark){:root{--bg:#151917;--card:#1e2421;--ink:#e9eeea;--soft:#a4afa9;--line:#36403b;--good:#6fd09c;--improve:#ffb072;--unsure:#a4afa9}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 system-ui,sans-serif}
main{max-width:60rem;margin:auto;padding:2rem 1rem 4rem}h1{font-size:1.9rem;line-height:1.2;margin:0 0 .5rem}
h2{font-size:1.35rem;margin:3rem 0 .75rem;overflow-wrap:anywhere}h3{font-size:1.05rem;margin:0}p{margin:.4rem 0;max-width:68ch}
article{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:1rem 1.1rem;margin:.75rem 0}
.tag{font-weight:650}.good{color:var(--good)}.improve{color:var(--improve)}.unsure{color:var(--unsure)}
.soft,figcaption{color:var(--soft);font-size:.92rem}.shots{display:flex;flex-wrap:wrap;gap:.75rem;margin-top:.75rem}
figure{margin:0;flex:0 1 16rem;min-width:0}img{display:block;width:100%;border-radius:6px}a{color:inherit}li{margin:.3rem 0}
"""


def _shots(directory: Path, comments: list[Comment]) -> dict[int, str]:
    """Frame index -> cropped JPEG as data URI, from the video with the skeleton drawn on it."""
    wanted = {f for c in comments if c.verdict != Verdict.UNSURE for _, f in c.frames}
    video = directory / "filtered_video.mp4"
    if not wanted or not video.is_file():
        return {}
    pose = FilteredPose.model_validate(read_json(directory / "filtered_pose.json")).image
    points = np.array([v[:2] for f in wanted for v in pose.coords[f] if v is not None and None not in v[:2]])
    if not len(points):
        return {}
    out, cap, index = {}, cv2.VideoCapture(str(video)), 0
    try:
        while index <= max(wanted):
            ok, image = cap.read()
            if not ok:
                break
            if index in wanted:
                h, w = image.shape[:2]
                px = points * (w, h)
                centre, half = (px.min(axis=0) + px.max(axis=0)) / 2, 0.62 * np.ptp(px, axis=0).max()
                x0, y0 = np.maximum(centre - half, 0).astype(int)
                x1, y1 = np.minimum(centre + half, (w, h)).astype(int)
                crop = image[y0:y1, x0:x1]
                scale = min(1.0, 520 / max(crop.shape[:2]))
                ok, data = cv2.imencode(".jpg", cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
                if ok:
                    out[index] = "data:image/jpeg;base64," + base64.b64encode(data.tobytes()).decode()
            index += 1
    finally:
        cap.release()
    return out


def _card(c: Comment, shots: dict[int, str], rules: Rules) -> str:
    icon, label = _LABEL[c.verdict]
    figures = "".join(f'<figure><img src="{shots[f]}" alt="{escape(t)}, fotograma {f}"><figcaption>{escape(t)} '
                      f"(fotograma {f})</figcaption></figure>" for t, f in c.frames if f in shots and c.verdict != Verdict.UNSURE)
    links = ", ".join(f'<a href="{escape(rules.sources[s].url)}">{escape(rules.sources[s].title)}</a>' for s in c.sources)
    return (f'<article><h3><span class="tag {c.verdict.value}">{icon} {label}:</span> {escape(c.title)}</h3>'
            f"<p>{escape(c.measured)}</p>" + (f"<p><strong>Prueba esto:</strong> {escape(c.advice)}</p>" if c.advice else "")
            + f'<p class="soft">{escape(c.why)} Fuente: {links}.</p>'
            + (f'<div class="shots">{figures}</div>' if figures else "") + "</article>")


def load_throw(directory: Path, rules: Rules) -> tuple[MotionSignature, Optional[str], list[Comment]]:
    """(signature, reason to say nothing or None, comments)."""
    sig = MotionSignature.model_validate(read_json(directory / "motion_signature.json"))
    events = PredictedEvents.model_validate(read_json(directory / "predicted_events.json"))
    if events.handedness_check is None:
        raise ValueError(f"{directory} has no handedness check; analyze the video again with this version")
    reason = blocked(sig, events.handedness_check)
    if reason:
        return sig, reason, []
    pose = NormalizedPose.model_validate(read_json(directory / "normalized_pose.json"))
    return sig, None, comment_on(sig, pose, rules)


def build_page(directories: list[Path], rules: Rules) -> str:
    sections = []
    for d in directories:
        sig, reason, comments = load_throw(d, rules)
        hand = {"right": "diestro", "left": "zurdo"}.get(sig.context.handedness.value, "mano desconocida")
        body = (f"<article><p>No doy consejos sobre este lanzamiento. {escape(reason)}</p></article>" if reason else "")
        shots = _shots(d, comments)
        body += "".join(_card(c, shots, rules) for c in sorted(comments, key=lambda c: _ORDER.index(c.verdict)))
        sections.append(f'<section><h2>{escape(d.name)} <span class="soft">({hand})</span></h2>{body}</section>')
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Entrenador de disc golf (prueba)</title><style>{_CSS}</style></head><body><main>
<h1>Entrenador de disc golf: primera prueba</h1>
<p>Comentarios automáticos sobre el revés. El programa mide el vídeo y lo compara con lo que recomiendan unas guías de disc golf.
Cuando no ve algo con claridad, lo dice y no aconseja.</p>
<p><strong>Es orientativo.</strong> Nadie ha comprobado todavía que estos consejos acierten o ayuden. Mira las imágenes antes de hacer caso:
si el dibujo no coincide con el cuerpo, ignora el comentario. Si algo te duele, consulta a un profesional.</p>
{"".join(sections)}
<h2>De qué no opina</h2><p>Codo, muñeca, agarre, ángulo del disco y trayectoria del tirón: no se ven o todavía no se miden bien.</p>
<p class="soft">Reglas {escape(rules.rules_version)}. Los límites numéricos son propios y no están validados.</p></main></body></html>"""
