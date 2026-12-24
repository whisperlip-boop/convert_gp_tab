"""Developer tool (not imported by the app): harvest chord-character and stroke-mark crops from the fixture pages.

    python tools/harvest_text.py [video key ...]

For every fixture page (tests/fixtures/<key>.json, truth read by eye) the page frame is read, the text components of
the chord band and the stroke bands are cut as the reader cuts them (gp8tab.annotations), and labelled in x order
from the fixture:
- chord band: the words of a text line are grouped into chord labels (a gap wider than CHORD_GAP x the character
  height starts a new label); when the line has exactly as many labels as the page's chords and a label exactly as
  many components as its name has characters, each component gets its character;
- stroke bands: when a band line has exactly as many stroke-sized components as the page has stroke marks, each gets
  its 'down' / 'up' label.
Anything that does not match is skipped and logged (no guessing). Crops go to
tools/glyph_sources/<key>/<chord|stroke>/<label folder>/<t>_x<x>.png, the real-crop source of tools/build_glyphs.py.
"""
import json
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gp8tab import annotations, glyphs, ink, layout, staff  # noqa: E402
from harvest_glyphs import excluded  # noqa: E402

log = logging.getLogger("harvest_text")
SOURCES = ROOT / "tools" / "glyph_sources"
CHORD_GAP = 1.0             # x the character height: the gap between two chord labels on one line is wider
CHAR_MAX_ASPECT = 1.5       # a single character is at most this x as wide as tall (touching runs are skipped)
HELD_OUT = {("dream", 105.0)}    # held-out fixture pages (lead 2026-12-23): never a reference source
LINE_H = (0.55, 1.3)        # every component of a chord line is within this x the line's median height ('m', '7')


def chord_chars(name: str) -> list[str]:
    """Character labels of a fixture chord name as drawn ('/' is the label 'slash')."""
    return ["slash" if c == "/" else c for c in name]


def _frame(video: Path, frame: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def _save(key: str, group: str, label: str, t: float, box: annotations.Box, mask: np.ndarray) -> bool:
    name = f"t{t:g}_x{box.x}" + (f"_y{box.y}" if group == "meter" else "") + ".png"     # stacked digits share x
    if f"{key}/{name}" in excluded(SOURCES):
        log.info("%s/%s excluded (EXCLUDE.txt)", key, name)
        return False
    folder = SOURCES / key / group / glyphs.folder_from_label(label)
    folder.mkdir(parents=True, exist_ok=True)
    crop = mask[box.y:box.y1, box.x:box.x1].astype(np.uint8) * 255
    cv2.imencode(".png", crop)[1].tofile(str(folder / name))
    return True


def harvest(key: str) -> tuple[int, int]:
    """Chord-character and stroke crops written for one video."""
    fx = json.loads((ROOT / "tests" / "fixtures" / f"{key}.json").read_text(encoding="utf-8"))
    video = ROOT / fx["video"]
    n_chord = n_stroke = 0
    for page in fx["pages"]:
        if (key, float(page["t"])) in HELD_OUT:
            log.info("%s t=%s: held-out page; skipped", key, page["t"])
            continue
        img = _frame(video, page["frame"])
        if img is None:
            log.warning("%s t=%s: frame %d unreadable", key, page["t"], page["frame"])
            continue
        polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        systems = staff.find_systems(img, polarity) if polarity else []
        if len(systems) != 1:
            log.warning("%s t=%s: %d systems; skipped", key, page["t"], len(systems))
            continue
        sy = systems[0]
        s = sy.s
        mask = annotations.text_mask(ink.ink_mask(img, polarity, s), systems)
        boxes = annotations.components(mask, s)
        names = [c[0] for b in page["bars"] for c in sorted(b.get("chords", []), key=lambda c: c[1])]
        strokes = [e["stroke"] for b in page["bars"] for e in b["events"] if e.get("stroke")]
        top, bottom = sy.string_y[0], sy.string_y[-1]
        band = [b for b in boxes if top - layout.CHORD_BAND_S * s <= b.y and b.y1 <= top
                and layout.CHAR_H_S[0] * s <= b.h <= layout.CHAR_H_S[1] * s]
        n_chord += _chords(key, page["t"], band, names, mask)
        n_stroke += _strokes(key, page["t"], boxes, strokes, top, bottom, s, mask)
        meter = page["text"].get("time_sig")
        if isinstance(meter, list):
            _meter(key, page["t"], img, polarity, sy, meter)
    return n_chord, n_stroke


def _chords(key: str, t: float, band: list[annotations.Box], names: list[str], mask: np.ndarray) -> int:
    if not names:
        return 0
    for line in annotations.lines_of([b for b in band if b.w <= CHAR_MAX_ASPECT * b.h]):
        height = float(np.median([b.h for b in line]))
        if any(not LINE_H[0] * height <= b.h <= LINE_H[1] * height for b in line):
            continue                # not one line of chord text (live-video edges, other text)
        labels: list[list[annotations.Box]] = []
        for b in line:
            if labels and b.x - labels[-1][-1].x1 < CHORD_GAP * height:
                labels[-1].append(b)
            else:
                labels.append([b])
        if len(labels) != len(names):
            continue
        n = 0
        for label, name in zip(labels, names):
            chars = chord_chars(name)
            if len(label) != len(chars):
                log.info("%s t=%s: chord %s has %d components; skipped", key, t, name, len(label))
                continue
            n += sum(_save(key, "chord", c, t, b, mask) for b, c in zip(label, chars))
        return n
    log.info("%s t=%s: no chord line with %d labels; skipped", key, t, len(names))
    return 0


def _strokes(key: str, t: float, boxes: list[annotations.Box], strokes: list[str], top: float, bottom: float,
             s: float, mask: np.ndarray) -> int:
    if not strokes:
        return 0
    sized = [b for b in boxes if layout.STROKE_H_S[0] * s <= b.h <= layout.STROKE_H_S[1] * s]
    above = [b for b in sized if top - layout.STROKE_ABOVE_S * s <= b.y and b.y1 <= top]
    below = [b for b in sized if bottom + layout.STROKE_BELOW_S[0] * s <= b.y
             and b.y1 <= bottom + layout.STROKE_BELOW_S[1] * s]
    for side in (above, below):
        for line in annotations.lines_of(side):
            if len(line) == len(strokes):
                return sum(_save(key, "stroke", label, t, b, mask) for b, label in zip(line, strokes))
    log.info("%s t=%s: no stroke line with %d marks; skipped", key, t, len(strokes))
    return 0


def _meter(key: str, t: float, img: np.ndarray, polarity: str, sy: staff.System, meter: list[int]) -> None:
    """Time-signature digits of the page's first bar (fixture text 'time_sig'), in the TAB or the 5-line staff:
    the stack whose numerator has as many components as the fixture's numerator digits."""
    mask = ink.ink_mask(img, polarity, sy.s)
    staves = [(sy.string_y, sy.s)]
    if sy.notation is not None:
        staves.append(([sy.notation[0] + k * sy.notation[2] for k in range(5)], sy.notation[2]))
    a, b = sy.bars[0]
    num, den = str(meter[0]), str(meter[1])
    for ys, unit in staves:
        clean = annotations._without_lines(mask, ys, unit)
        y0, y1 = max(0, int(ys[0] - unit)), min(mask.shape[0], int(np.ceil(ys[-1] + unit)) + 1)
        end = min(b, int(a + layout.TIME_SIG_WINDOW_S * sy.s + annotations._clef_width(clean, a, b, ys, sy.s)))
        for ups, low in annotations._stacks(annotations._digit_boxes(clean, a, end, y0, y1, unit)):
            if len(ups) == len(num) and len(den) == 1:
                for box, digit in zip(ups + [low], num + den):
                    _save(key, "meter", digit, t, box, clean)
                return
    log.info("%s t=%s: time signature %s/%s not found as stacked digits; skipped", key, t, num, den)


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for key in argv or ["summer", "mishiranu", "dream", "chauchau", "interstellar"]:
        n_chord, n_stroke = harvest(key)
        log.info("%s: %d chord-character and %d stroke crops", key, n_chord, n_stroke)


if __name__ == "__main__":
    main(sys.argv[1:])
