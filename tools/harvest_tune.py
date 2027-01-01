"""Developer tool (not imported by the app): harvest tuning-phrase letters for the 'tune' glyph group (WP6).

    python tools/harvest_tune.py KEY VIDEO "PHRASE" FRAME [FRAME ...]

For each frame the text lines are cut as gp8tab.annotations reads them (line_images), the line the phrase fits best
(annotations.phrase_fits: letters cut at column minima, the cut maximising the expected letters' scores) is taken,
and each letter's tight crop goes to tools/glyph_sources/<KEY>/tune/<label folder>/f<frame>_<i>.png. The whole line
image goes to tools/glyph_sources/<KEY>/tune_lines/f<frame>.png (the test input of tests/test_annotations.py), with
a contact sheet of the cuts for a visual check (analysis/verify_fix/harvest_tune_<KEY>_f<frame>.png). Harvest from a few
frames and keep others held out; rebuild with `python tools/build_glyphs.py build tune`.
"""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gp8tab import annotations, glyphs, ink, staff, video  # noqa: E402

log = logging.getLogger("harvest_tune")
SOURCES = ROOT / "tools" / "glyph_sources"


def _write(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", img)[1].tofile(str(path))


def harvest(key: str, path: str, phrase: str, frames: list[int]) -> None:
    profile = video.probe(path)
    cap = cv2.VideoCapture(path)
    try:
        for f in frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                log.error("frame %d not read", f)
                continue
            img = video._work(img, profile.work_scale)
            mask = annotations.text_mask(ink.ink_mask(img, profile.polarity, profile.s),
                                         staff.find_systems(img, profile.polarity))
            fits = [(float(np.mean(letters)), line, spans) for line, h in annotations.line_images(mask, profile.s)
                    for p, letters, spans in annotations.phrase_fits(line, h) if p == phrase]
            if not fits:
                log.error("frame %d: '%s' fits no line", f, phrase)
                continue
            mean, line, spans = max(fits, key=lambda x: x[0])
            log.info("frame %d: '%s' mean %.2f", f, phrase, mean)
            _write(SOURCES / key / "tune_lines" / f"f{f}.png", line * 255)
            sheet = cv2.cvtColor(line * 255, cv2.COLOR_GRAY2BGR)
            letters = [c for c in phrase if c != " "]
            for i, ((a, b), ch) in enumerate(zip(spans, letters)):
                part = line[:, a:b]
                ys, xs = np.nonzero(part)
                crop = part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                label = annotations._TUNE_LABEL.get(ch, ch)
                _write(SOURCES / key / "tune" / glyphs.folder_from_label(label) / f"f{f}_{i:02d}.png", crop * 255)
                cv2.line(sheet, (a, 0), (a, line.shape[0] - 1), (0, 0, 255), 1)
            _write(ROOT / "analysis" / "verify_fix" / f"harvest_tune_{key}_f{f}.png",
                   cv2.resize(sheet, None, fx=3, fy=3, interpolation=cv2.INTER_NEAREST))
    finally:
        cap.release()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    harvest(sys.argv[1], sys.argv[2], sys.argv[3], [int(f) for f in sys.argv[4:]])
