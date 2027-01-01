"""WP4 part 1: generic fret recognition (recognize.read_system / consensus / finalize) on real video frames.

- Line-fragment gate (architecture §8 WP4): stems, barline pieces, beams, line remnants and other non-glyph marks
  labelled by qa-glyph on real pages (tests/fixtures/fragments/<video>.json) never become notes, and every real '1'
  labelled there is read as '1'.
- Fixture frets (tests/fixtures/<video>.json, frets and strings only; rhythm is WP5): every fixture note is read
  exactly, no extra note appears, and a missed note always sits at an 'unexplained mark' of its bar (never silent).

Frames are decoded from the videos; a test is skipped if its video is not present.
"""
import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gp8tab import glyphs, ink, layout, pipeline, recognize, rhythm, staff, stems, video

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fixture_cmp  # noqa: E402
import render_glyphs  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"
VIDEOS = ("summer", "interstellar", "mishiranu", "dream", "chauchau")


def _frames(video: Path, numbers: list[int]) -> dict[int, np.ndarray]:
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    out = {}
    try:
        for n in sorted(set(numbers)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, img = cap.read()
            assert ok, (video, n)
            out[n] = img
    finally:
        cap.release()
    return out


def _work_k(s: float, w: int, h: int) -> float:
    """The working scale video.probe chooses for native line spacing s (ADR 0006: down above WORK_S_MAX, up below
    WORK_S_MIN within WORK_MAX_PIXELS)."""
    if s > layout.WORK_S_MAX:
        return max(layout.WORK_SCALE_MIN, layout.WORK_S_TARGET / s)
    if s < layout.WORK_S_MIN:
        return max(1.0, min(layout.WORK_S_TARGET / s, (layout.WORK_MAX_PIXELS / (w * h)) ** 0.5))
    return 1.0


def _read(images: list[np.ndarray], t: float = 0.0) -> list[recognize.SystemRead]:
    """Systems of the middle image, ink mask = AND over the images (as the pipeline's page mask), after the same
    working-scale step as the pipeline (video.probe's k, video._work; k = 1 for every Phase 1 video)."""
    return _read_with_mask(images, t)[0]


def _read_with_mask(images: list[np.ndarray], t: float = 0.0) -> tuple[list[recognize.SystemRead], np.ndarray]:
    """`_read` plus the page mask it read."""
    mid = images[len(images) // 2]
    polarity = staff.detect_polarity(cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY))
    assert polarity is not None
    native = staff.find_systems(mid, polarity)
    assert native
    k = _work_k(native[0].s, mid.shape[1], mid.shape[0])
    images = [video._work(i, k) for i in images]
    mid = images[len(images) // 2]
    systems = staff.find_systems(mid, polarity) if k != 1.0 else native
    mask = np.logical_and.reduce([ink.ink_mask(i, polarity, systems[0].s) for i in images])
    reads = [recognize.read_system(mask, sy, 0, j, t, k) for j, sy in enumerate(systems)]
    recognize.consensus(reads)
    return reads, mask


def _touch_warnings_only(messages: list[str], img: np.ndarray, digits_only: np.ndarray, blank: np.ndarray) -> list[str]:
    """Lead (WP4.1 decision a): the WARNINGs that are NOT a located "uncertain fret" / "fret cut by the ring" on a
    digit whose ink touches its ring in the working mask. Ring ink = the page's working mask minus that of the same
    page drawn without rings; digit ink = that minus the bare staff (blank); a digit touches when its ink, grown by
    one pixel, meets ring ink."""
    polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    k = _work_k(staff.find_systems(img, polarity)[0].s, img.shape[1], img.shape[0])
    work = video._work(img, k)
    system = staff.find_systems(work, polarity)[0]
    full, bare, staff_ = (ink.ink_mask(video._work(i, k) if i is not img else work, polarity, system.s) > 0
                          for i in (img, digits_only, blank))
    ring, digits = full & ~bare, bare & ~staff_
    n, labels = cv2.connectedComponents(digits.astype(np.uint8), connectivity=8)
    bad = []
    for text in messages:
        spots = fixture_cmp.warned([text])
        ok = bool(spots) and ("uncertain" in text or "cut by the ring" in text)
        for string, x in spots:
            y = system.string_y[string - 1]
            near = labels[int(y - 0.5 * system.s):int(y + 0.5 * system.s), int(x - 0.5 * system.s):int(x + 0.5 * system.s)]
            touching = False
            for lab in set(near[near > 0].tolist()):
                grown = cv2.dilate((labels == lab).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                touching |= bool((grown & ring).any())
            ok &= touching
        if not ok:
            bad.append(text)
    return bad


def _overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Box a covers at least 30 % of box b (x0, y0, x1, y1)."""
    ix, iy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return ix > 0 and iy > 0 and ix * iy >= 0.3 * (b[2] - b[0]) * (b[3] - b[1])


@pytest.mark.parametrize("key", ["interstellar", "mishiranu", "dream", "chauchau"])
def test_line_fragment_gate(key: str) -> None:
    spec = json.loads((FIXTURES / "fragments" / f"{key}.json").read_text(encoding="utf-8"))
    images = _frames(ROOT / spec["video"], [f["frame"] for f in spec["frames"]])
    accepted, lost, fragments = [], [], 0
    for f in spec["frames"]:
        reads = _read([images[f["frame"]]])
        notes = []
        for r in reads:
            recognize.finalize(r)
            notes += [((g.x, g.y, g.x + g.w, g.y + g.h), g.match.label) for g in r.glyphs
                      if g.match.label in recognize.NOTE_LABELS and g.match.readable]
        for mark in f["marks"]:
            x, y, w, h = mark["box"]
            box = (x, y, x + w, y + h)
            hit = [label for b, label in notes if _overlaps(b, box)]
            if mark["kind"] == "fragment":
                fragments += 1
                if hit:
                    accepted.append((f["frame"], mark["qa_file"], hit))
            elif "1" not in hit:
                lost.append((f["frame"], mark["qa_file"], hit))
    assert len(spec["frames"]) >= 2 and fragments > 0
    assert not accepted, f"fragments read as frets: {accepted}"
    assert not lost, f"real '1's not read: {lost}"


@pytest.mark.parametrize("key", VIDEOS)
def test_fixture_frets(key: str, caplog: pytest.LogCaptureFixture) -> None:
    fixture = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    pages = fixture["pages"]
    images = _frames(ROOT / fixture["video"], [p["frame"] + d for p in pages for d in (-2, 0, 2)])
    problems = []
    read_masks = {p["t"]: _read_with_mask([images[p["frame"] + d] for d in (-2, 0, 2)], p["t"]) for p in pages}
    reads_of = {t: reads for t, (reads, _) in read_masks.items()}
    bars_of = {}
    for p in pages:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gp8tab"):
            bars_of[p["t"]] = [recognize.finalize(r) for r in reads_of[p["t"]]]
        bars_of[p["t"]].append([r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING])
    # hidden barlines (§4.2) as the pipeline sets them over the video, here over the pages read
    pipeline.set_spans([(r.system, bars, r) for t, reads in reads_of.items() for r, bars in zip(reads, bars_of[t])])
    # the geometric span is a hypothesis the rhythm confirms (WP5b, ADR 0004 §3a): resolve as the pipeline does
    for t, (reads, mask) in read_masks.items():
        for r, bars in zip(reads, bars_of[t]):
            stems.mark_bars(r, bars, stems.read_marks(mask, r.system), 16, False)
            for bar in bars:
                k = r.system.bars.index((bar.x0, bar.x1)) if (bar.x0, bar.x1) in r.system.bars else None
                rhythm.to_bars(bar, (4, 4), None, 1, f"t={t}", r.system.span[k] if k is not None else 1)
    for p in pages:
        *per, messages = bars_of[p["t"]]
        bars = [b for system_bars in per for b in system_bars]
        located = fixture_cmp.warned(messages)
        spans = fixture_cmp.spans_of(bars, [r.system for r in reads_of[p["t"]]])
        exp = fixture_cmp.collapse(fixture_cmp.expected(p), spans)
        problems += fixture_cmp.compare(exp, fixture_cmp.got(bars, spans), fixture_cmp.printed_bars(bars, spans),
                                        f"t={p['t']}", located, len(p["bars"]))
    assert not problems, "\n".join(problems)


# --- two-digit merge rule (architecture §4.3, ADR 0002 §5) ---------------------------------------------------------

def _digit_crop(label: str) -> np.ndarray:
    folder = ROOT / "tools" / "glyph_sources" / "summer" / "fret" / label
    return (glyphs.read_png(sorted(folder.glob("*.png"))[0]) > 0).astype(np.uint8)


def _pair_read(a: str, b: str, gap_w: float, stems: list[str]) -> recognize.SystemRead:
    """A synthetic system with digits a, b on line 2 at gap gap_w x digit width; stems at 'a', 'mid', 'b'."""
    s = 35.0
    sy = staff.System([100 + k * s for k in range(6)], s, 0, 1000, [(0, 1000)], None, [], [1])
    ca, cb = _digit_crop(a), _digit_crop(b)
    w_d = 21
    xa = 400
    xb = xa + ca.shape[1] + round(gap_w * w_d)
    ga = recognize.FretGlyph(0, 0, 2, xa, 155, ca.shape[1], ca.shape[0], ca, glyphs.match(ca, "fret"))
    gb = recognize.FretGlyph(0, 0, 2, xb, 155, cb.shape[1], cb.shape[0], cb, glyphs.match(cb, "fret"))
    at = {"a": ga.cx, "b": gb.cx, "mid": (xa + xb + cb.shape[1]) / 2}
    read = recognize.SystemRead(0, 0, sy, 0.0, [ga, gb], [], stem_xs=[at[k] for k in stems])
    read.digit_w = w_d
    return read


def _notes(read: recognize.SystemRead) -> list[tuple[int, bool]]:
    return [(n.fret, n.uncertain) for b in recognize.finalize(read) for e in b.events for n in e.notes]


def test_pair_no_cue_is_uncertain_and_names_both_readings(caplog: pytest.LogCaptureFixture) -> None:
    read = _pair_read("1", "2", 0.35, [])
    assert _notes(read) == [(12, True)]          # 0.35 is nearer the join threshold 0.15 than the split one 0.6
    assert any("fret 12, or frets 1 and 2" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_pair_centred_stem_joins_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    assert _notes(_pair_read("1", "2", 0.35, ["mid"])) == [(12, False)]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_pair_own_stems_split_without_warning(caplog: pytest.LogCaptureFixture) -> None:
    assert sorted(_notes(_pair_read("1", "2", 0.51, ["a", "b"]))) == [(1, False), (2, False)]
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_pair_impossible_merge_splits_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    assert sorted(_notes(_pair_read("3", "4", 0.35, ["mid"]))) == [(3, False), (4, False)]
    assert any("34" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


# --- architect amendments (2026-12-23) -----------------------------------------------------------------------------

def _page(marks: list[tuple[np.ndarray, int, int]], stem: tuple[int, int, int] | None = None) -> tuple[np.ndarray, staff.System]:
    """Synthetic ink mask: 6 lines 35 px apart, glyph crops pasted centred at (x, line), line knocked out around them;
    optional stem (x, y0, y1), 2 px wide."""
    s = 35.0
    ys = [120 + round(k * s) for k in range(6)]
    mask = np.zeros((500, 1000), bool)
    for y in ys:
        mask[y:y + 2, 50:950] = True
    for crop, x, line in marks:
        h, w = crop.shape
        y0 = ys[line] + 1 - h // 2
        mask[y0 - 3:y0 + h + 3, x - 6:x + w + 6] = False
        mask[y0:y0 + h, x:x + w] |= crop > 0
    if stem is not None:
        x, a, b = stem
        mask[a:b, x:x + 2] = True
    sy = staff.System([y + 0.5 for y in ys], s, 50, 949, [(50, 949)], None, [], [1])
    return mask, sy


def test_plain_bar_without_stem_is_kept_as_one_candidate() -> None:
    """A flagless '1' (no stem continuing in its columns) reaches the matcher instead of being dropped silently."""
    bar = np.ones((30, 5), np.uint8)
    mask, sy = _page([(bar, 400, 2)])
    read = recognize.read_system(mask, sy)
    assert [(g.line, g.match.label) for g in read.glyphs] == [(2, "1")]


def test_plain_bar_on_a_stem_is_dropped() -> None:
    bar = np.ones((30, 5), np.uint8)
    mask, sy = _page([(bar, 400, 2)], stem=(401, 212, 400))     # the stem resumes just below the piece (rule 1)
    assert not recognize.read_system(mask, sy).glyphs


def test_clef_cut_of_a_confident_fret_warns(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    mask, sy = _page([(_digit_crop("3"), 300, 2)])
    monkeypatch.setattr(recognize, "_clef_end", lambda *a: 400)
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        read = recognize.read_system(mask, sy)
    assert not read.glyphs
    assert any("clef" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_plain_bar_with_line_junction_on_a_stem_is_dropped() -> None:
    """F1 (summer frame 3319, x=1332): a stem piece crossing an empty string line is 1 px wider at the crossing (line
    junction); it is still a plain bar, and with the stem continuing beyond it, not a fret."""
    bar = np.ones((25, 2), np.uint8)
    bar[11:14, :] = 1
    piece = np.zeros((25, 3), np.uint8)
    piece[:, :2] = bar
    piece[11:14, 2] = 1                       # junction with the string line at the piece's centre row
    mask, sy = _page([(piece, 400, 3)], stem=(400, 245, 450))
    assert not recognize.read_system(mask, sy).glyphs


def test_digit_with_tie_arc_attached_is_read() -> None:
    """F2 (dream t=105, x~1364): a tie arc leaving the G-string '4' is welded to it (one component 1.5 s wide); the
    digit is read at the component's end."""
    fixture = json.loads((FIXTURES / "dream.json").read_text(encoding="utf-8"))
    page = next(p for p in fixture["pages"] if p["t"] == 105.0)
    images = _frames(ROOT / fixture["video"], [page["frame"] + d for d in (-2, 0, 2)])
    reads = _read([images[page["frame"] + d] for d in (-2, 0, 2)], page["t"])
    assert ("4", 2) in [(g.match.label, g.line) for r in reads for g in r.glyphs
                        if 1340 <= g.x <= 1375 and g.match.confident]


def test_discarded_fret_shaped_mark_warns_with_location(caplog: pytest.LogCaptureFixture) -> None:
    """F2 guarantee: a digit-high mark centred on a string line that no rule reads leaves a WARNING naming the string
    and x (never only a bar-level one)."""
    blob = np.zeros((28, 56), np.uint8)
    for x in range(56):                       # a zigzag wider than any digit, with no long horizontal run
        y = abs((x % 14) * 2 - 14) * 27 // 14
        blob[max(0, y - 3):y + 3, max(0, x - 2):x + 3] = 1
    mask, sy = _page([(blob, 400, 2)])
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        read = recognize.read_system(mask, sy)
    assert not read.glyphs
    assert any(re.search(r"string 3, x=4[0-9][0-9]: \[note\] fret-shaped mark", r.getMessage()) for r in caplog.records)


def test_digit_touching_its_ring_is_read() -> None:
    """F3 (dream t=8, x~1456): the '3' at the foot of a circled chord column touches the ring, which is drawn with a
    stroke about twice the digits'; the digit is read. Rule 12b (architect, user rule): the ellipse around the column
    is a ring, every note of the column is ringed, and the ring is no unexplained mark."""
    fixture = json.loads((FIXTURES / "dream.json").read_text(encoding="utf-8"))
    page = next(p for p in fixture["pages"] if p["t"] == 8.0)
    images = _frames(ROOT / fixture["video"], [page["frame"] + d for d in (-2, 0, 2)])
    reads = _read([images[page["frame"] + d] for d in (-2, 0, 2)], page["t"])
    column = [g for r in reads for g in r.glyphs if 1440 <= g.x <= 1470]
    assert ("3", 5) in [(g.match.label, g.line) for g in column if g.match.confident]
    bars = [b for r in reads for b in recognize.finalize(r)]
    chord = [e for b in bars for e in b.events if 1440 <= e.x <= 1470]
    assert [sorted(n.fret for n in e.notes) for e in chord] == [[0, 0, 0, 0, 2, 3]]
    assert all(n.ringed for e in chord for n in e.notes)
    assert not [x for b in bars for x in b.unexplained if 1420 <= x <= 1500]


SUMMER_VIDEO = "Summer time [サマータイム].mp4"


def _summer_page(frame: int) -> list[recognize.RawBar]:
    images = _frames(ROOT / SUMMER_VIDEO, [frame - 2, frame, frame + 2])
    reads = _read([images[frame + d] for d in (-2, 0, 2)])
    return [b for r in reads for b in recognize.finalize(r)]


def test_paren_with_tie_arc_tail_is_a_tie_destination() -> None:
    """Summer page 5 (f~616): the tie arcs end inside the stacked '(' of the next bar's "(n)" column; each '(' with
    its arc tail must still read '(' so the notes are tie destinations (lead approval: end window on uncertain marks)."""
    bars = _summer_page(616)
    column = [n for b in bars for e in b.events if 1030 <= e.x <= 1070 for n in e.notes]
    assert sorted((5 - n.string, n.fret, n.tie_dest) for n in column) == [
        (1, 3, True), (2, 2, True), (3, 0, True), (4, 2, True)]


def test_paren_with_tie_arc_tail_adds_no_fret() -> None:
    """Summer page 40 (f~3668, golden bar 82): the '(' + arc tail must not be read as an extra fret '1'."""
    bars = _summer_page(3668)
    assert not [(e.x, n.fret) for b in bars for e in b.events if 1000 <= e.x <= 1040
                for n in e.notes if n.fret == 1 and not n.tie_dest]


def test_pair_split_under_doubt_marks_both_notes_uncertain(caplog: pytest.LogCaptureFixture) -> None:
    """Architect (WP4 conformance 2): a doubtful two-digit reading written as two frets counts both as uncertain."""
    read = _pair_read("1", "2", 0.5, [])          # 0.5 w_d, no cue: nearer the split threshold 0.6
    assert sorted(_notes(read)) == [(1, True), (2, True)]
    assert any("frets 1 and 2" in r.getMessage() for r in caplog.records if r.levelname == "WARNING")


def test_plain_bar_with_unrelated_ink_before_a_stem_is_kept(caplog: pytest.LogCaptureFixture) -> None:
    """Rule 1 (architect wording, 2026-12-23): a plain bar is a stem piece only if the gap between it and the stem
    run in the same columns holds nothing but fret glyphs of that column. Here the gap holds an unrelated mark (a rest
    of another voice), so the bar is kept as a '1' candidate and warned."""
    bar = np.ones((30, 5), np.uint8)
    mask, sy = _page([(bar, 400, 2)], stem=(401, 330, 450))
    mask[236:250, 395:411] = True                 # an unrelated solid mark (a rest of another voice) in the gap
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        read = recognize.read_system(mask, sy)
        recognize.finalize(read)
    assert [(g.line, g.match.label) for g in read.glyphs] == [(2, "1")]
    assert any("string 3" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


# --- cr-frets round 1 (B1-B3, M1-M3) and minors ----------------------------------------------------------------------

def _sure(label: str, score: float = 0.95) -> glyphs.Match:
    return glyphs.Match(label, score, "7", 0.5)


def _glyph(line: int, x: int, label: str, w: int = 18) -> recognize.FretGlyph:
    return recognize.FretGlyph(0, 0, line, x, 150, w, 30, np.ones((30, w), np.uint8), _sure(label))


def _system(bars: list[tuple[int, int]], barlines: list[tuple[int, int]], x0: int = 50, x1: int = 1700) -> staff.System:
    return staff.System([100 + k * 35.0 for k in range(6)], 35.0, x0, x1, bars, None, barlines, [1] * len(bars))


def _welded(a: str, b: str) -> np.ndarray:
    ca, cb = _digit_crop(a), _digit_crop(b)
    crop = np.zeros((max(ca.shape[0], cb.shape[0]), ca.shape[1] + cb.shape[1] - 1), np.uint8)
    crop[:ca.shape[0], :ca.shape[1]] |= ca
    crop[:cb.shape[0], ca.shape[1] - 1:] |= cb
    return crop


@pytest.mark.parametrize("pair", ["13", "10"])
def test_end_window_never_hides_a_digit_sized_rest(pair: str, caplog: pytest.LogCaptureFixture) -> None:
    """B1: two welded digits must not become one confident single digit with the other digit silently lost."""
    mask, sy = _page([(_welded(*pair), 400, 2)])
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        read = recognize.read_system(mask, sy)
        recognize.consensus([read])
        notes = [(n.fret, n.match.confident and not n.uncertain) for b in recognize.finalize(read)
                 for e in b.events for n in e.notes]
    warned = [r for r in caplog.records if r.levelno == logging.WARNING and "string 3" in r.getMessage()]
    assert notes == [(int(pair), True)] or warned, (notes, [r.getMessage() for r in caplog.records])
    assert not (len(notes) == 1 and notes[0][0] in (int(pair[0]), int(pair[1])) and notes[0][1])


def test_reject_label_on_a_string_line_warns(caplog: pytest.LogCaptureFixture) -> None:
    """B2: a fret-shaped mark whose label is not a fret ('B') leaves a located WARNING."""
    sy = _system([(60, 1600)], [(58, 60), (1600, 1602)])
    read = recognize.SystemRead(0, 0, sy, 0.0, [_glyph(2, 400, "B"), _glyph(3, 400, "3")], [], digit_w=18)
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        recognize.finalize(read)
    assert any(re.search(r"string 3, x=4\d\d.*'B'", r.getMessage()) for r in caplog.records
               if r.levelno == logging.WARNING)


def test_notes_in_a_staff_end_segment_are_restored(caplog: pytest.LogCaptureFixture) -> None:
    """B3: a fret between the staff start and the first barline (no edge barline) is kept, as a restored bar."""
    sy = _system([(200, 900), (902, 1600)], [(198, 200), (900, 902), (1600, 1602)])
    read = recognize.SystemRead(0, 0, sy, 0.0, [_glyph(2, 140, "3")], [], digit_w=18)
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        bars = recognize.finalize(read)
    assert [(n.fret, b.restored) for b in bars for e in b.events for n in e.notes] == [(3, True)]
    assert any("restored" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_unpaired_parenthesis_warns(caplog: pytest.LogCaptureFixture) -> None:
    """M1 (and qa F-A): a '(' too far from its digit leaves a located WARNING (the tie mark is lost)."""
    sy = _system([(60, 1600)], [(58, 60), (1600, 1602)])
    read = recognize.SystemRead(0, 0, sy, 0.0, [_glyph(2, 400, "(", w=8), _glyph(2, 436, "3")], [],
                                digit_w=18)
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        recognize.finalize(read)
    assert any(re.search(r"string 3, x=4\d\d.*parenthesis", r.getMessage()) for r in caplog.records
               if r.levelno == logging.WARNING)


def test_flagless_one_above_its_own_stem_is_kept_and_warned(caplog: pytest.LogCaptureFixture) -> None:
    """M2 (cr-frets probe B): a plain bar on string 1 whose stem starts below the staff, with only empty rows in
    between, is not a stem piece: it reaches the matcher and is warned."""
    bar = np.ones((30, 5), np.uint8)
    mask, sy = _page([(bar, 400, 0)], stem=(401, 310, 360))
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        read = recognize.read_system(mask, sy)
        notes = [n for b in recognize.finalize(read) for e in b.events for n in e.notes]
    assert [(g.line, g.match.label) for g in read.glyphs] == [(0, "1")]
    assert [(n.string, n.fret) for n in notes] == [(5, 1)]
    assert any("string 1" in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_fixture_compare_checks_bar_membership_and_count() -> None:
    """M3: a note in the wrong bar, or a different number of bars, is a difference."""
    exp = [(0, ("-", "-", "3", "-", "-", "-"), False, False), (1, ("-", "2", "-", "-", "-", "-"), False, False)]
    bars = [recognize.RawBar(0, 0, k, k * 100, k * 100 + 100, [], [], []) for k in range(2)]
    moved = [(0, ("-", "-", "3", "-", "-", "-")), (0, ("-", "2", "-", "-", "-", "-"))]
    assert fixture_cmp.compare(exp, moved, fixture_cmp.printed_bars(bars), "t", [])
    assert fixture_cmp.compare(exp, [(0, e[1]) for e in exp[:1]] + [(1, exp[1][1])],
                               fixture_cmp.printed_bars(bars[:1]), "t", [])


def _raw_page(index: int, notes: list[tuple[int, int, bool]]) -> tuple[SimpleNamespace, list[recognize.RawBar]]:
    """A page with one bar of single-note events (string, fret, tie_dest) at x 100, 200, ..."""
    events = [recognize.RawEvent(100 * (k + 1), "notes", [recognize.RawNote(st, fr, False, tie, _sure(str(fr % 10)))])
              for k, (st, fr, tie) in enumerate(notes)]
    page = SimpleNamespace(index=index, t0=10.0 * index, repeat=1)
    return page, [recognize.RawBar(index, 0, 0, 0, 1000, events, [], [])]


def test_tie_to_a_different_fret_is_cleared_with_a_located_warning(caplog: pytest.LogCaptureFixture) -> None:
    """§4.6 + minor: the WARNING names page and x; the parenthesised note becomes a ghost note (interstellar WP4)."""
    pages = [_raw_page(0, [(3, 5, False), (3, 7, True)])]
    with caplog.at_level(logging.WARNING, logger="gp8tab.pipeline"):
        pipeline.check_ties(pages, 1.0)
    assert not pages[0][1][0].events[1].notes[0].tie_dest
    assert [e.notes[0].ghost for e in pages[0][1][0].events] == [False, True]
    assert any(re.search(r"page 1 @ .*string 3, x=200", r.getMessage()) for r in caplog.records)


def test_tie_does_not_link_across_a_skipped_page(caplog: pytest.LogCaptureFixture) -> None:
    pages = [_raw_page(0, [(3, 5, False)]), _raw_page(2, [(3, 5, True)])]   # page 1 had no staff and was skipped
    with caplog.at_level(logging.WARNING, logger="gp8tab.pipeline"):
        pipeline.check_ties(pages, 1.0)
    assert not pages[1][1][0].events[0].notes[0].tie_dest and pages[1][1][0].events[0].notes[0].ghost
    assert any("page 3 @" in r.getMessage() for r in caplog.records)


SPAN_PAGES = {"mishiranu": [(1416, 2), (2160, 2), (3140, 2), (3888, 2), (5444, 2)],      # all 5 hidden-barline pages
              "interstellar": [(1344, 1), (2040, 1), (3398, 1), (5508, 1), (5016, 1)]}  # pages with former false spans


@pytest.mark.parametrize("key", list(SPAN_PAGES))
def test_hidden_barline_needs_a_column(key: str) -> None:
    """Architect span rule (§4.2): a double-width bar stands for 2 bars only with a >= 5-string fret column at the
    hidden barline (mishiranu t=59); interstellar's wide bars (former false spans, qa-glyph F-B) stay single bars."""
    fixture = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    frames = [f for f, _ in SPAN_PAGES[key]] + [p["frame"] for p in fixture["pages"]]
    images = _frames(ROOT / fixture["video"], [f + d for f in frames for d in (-2, 0, 2)])
    reads_of = {f: _read([images[f + d] for d in (-2, 0, 2)]) for f in frames}
    items = [(r.system, recognize.finalize(r), r) for reads in reads_of.values() for r in reads]
    pipeline.set_spans(items)
    for frame, want in SPAN_PAGES[key]:
        spans = [s for r in reads_of[frame] for s in r.system.span]
        assert max(spans) == want, (frame, spans)


def _scaled_read(key: str, t: float, factor: float) -> tuple[list[recognize.SystemRead], float, list[str]]:
    """A fixture page rescaled by `factor` (INTER_CUBIC up, INTER_AREA down) and normalised to the working scale as video.probe/_work do
    (ADR 0006); returns the reads, the native->working x factor and the WARNING texts."""
    fixture = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    page = next(p for p in fixture["pages"] if p["t"] == t)
    images = _frames(ROOT / fixture["video"], [page["frame"] + d for d in (-2, 0, 2)])
    interp = cv2.INTER_CUBIC if factor > 1 else cv2.INTER_AREA
    imgs = [cv2.resize(images[page["frame"] + d], None, fx=factor, fy=factor, interpolation=interp)
            for d in (-2, 0, 2)]
    polarity = staff.detect_polarity(cv2.cvtColor(imgs[1], cv2.COLOR_BGR2GRAY))
    s = staff.find_systems(imgs[1], polarity)[0].s
    k = max(layout.WORK_SCALE_MIN, layout.WORK_S_TARGET / s) if s > layout.WORK_S_MAX else 1.0
    imgs = [video._work(i, k) for i in imgs]
    systems = staff.find_systems(imgs[1], polarity)
    mask = np.logical_and.reduce([ink.ink_mask(i, polarity, systems[0].s) for i in imgs])
    reads = [recognize.read_system(mask, sy, 0, i, t, k) for i, sy in enumerate(systems)]
    recognize.consensus(reads)
    return reads, factor * k, []


def test_ringed_digit_at_2x_scale_is_read_or_warned(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph F-E: chauchau t=262 upscaled 2x and normalised (k 0.77): the low-E '3' at the foot of the ringed
    final chord (native x~1640) is read, or leaves a located WARNING; never only a bar-level one."""
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        reads, scale, _ = _scaled_read("chauchau", 262.0, 2.0)
        bars = [b for r in reads for b in recognize.finalize(r)]
    low_e = [n.fret for b in bars for e in b.events if 1600 <= e.x / scale <= 1680 for n in e.notes if n.string == 0]
    located = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "string 6" in r.getMessage()]
    assert low_e == [3] or located, (low_e, [r.getMessage() for r in caplog.records])


def test_weak_digit_at_2x_scale_is_read_or_warned(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph F-D: dream t=105 upscaled 2x and normalised (k 0.55): the G-string '5' (native x~1782, native score
    0.57) scores 0.549 at working scale, below MATCH_FLOOR (genuine softening by the resampling; every scale-dependent
    kernel is the same size at both scales). It must be read or dropped with a located WARNING, never silently."""
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        reads, scale, _ = _scaled_read("dream", 105.0, 2.0)
        bars = [b for r in reads for b in recognize.finalize(r)]
    g_string = [n.fret for b in bars for e in b.events if 1760 <= e.x / scale <= 1800 for n in e.notes if n.string == 3]
    located = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "string 3" in r.getMessage()]
    assert g_string == [5] or located


def test_parentheses_at_0_9x_scale_are_read_or_warned(caplog: pytest.LogCaptureFixture) -> None:
    """Architect (F-A family, qa-glyph s 22.9): interstellar t=115 at 0.9x, the "(0)" on string 1 (native x~818):
    the '(' halves must not be merged into the arc piece above them; the tie mark is read, or a located WARNING says
    the parenthesis beside the fret was not read."""
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        reads, scale, _ = _scaled_read("interstellar", 115.0, 0.9)
        bars = [b for r in reads for b in recognize.finalize(r)]
    top = [(n.fret, n.tie_dest) for b in bars for e in b.events if 800 <= e.x / scale <= 840 for n in e.notes
           if n.string == 5]
    located = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
               and "string 1" in r.getMessage() and "parenthesis" in r.getMessage()]
    assert top == [(0, True)] or located, (top, [r.getMessage() for r in caplog.records])


def test_fixture_compare_harmonic_ignores_parentheses_only_there() -> None:
    """A fixture "harmonic" event is compared without parentheses (§4.6 decides the tie); a plain event is not."""
    page = {"bars": [{"events": [{"kind": "notes", "frets": ["(7)", "-", "-", "-", "-", "-"], "harmonic": True},
                                 {"kind": "notes", "frets": ["5", "-", "-", "-", "-", "-"]}]}]}
    exp = fixture_cmp.expected(page)
    ranges = [(0, 100)]
    assert not fixture_cmp.compare(exp, [(0, ("7",) + ("-",) * 5), (0, ("5",) + ("-",) * 5)], ranges, "t", [])
    assert not fixture_cmp.compare(exp, [(0, ("(7)",) + ("-",) * 5), (0, ("5",) + ("-",) * 5)], ranges, "t", [])
    assert fixture_cmp.compare(exp, [(0, ("7",) + ("-",) * 5), (0, ("(5)",) + ("-",) * 5)], ranges, "t", [])


def test_fixture_compare_fails_on_an_extra_bar() -> None:
    """Lead cleanup (1): a recognised page with one bar more than the fixture page fails, even if it is empty."""
    page = {"bars": [{"events": [{"kind": "notes", "frets": ["3", "-", "-", "-", "-", "-"]}]}]}
    exp = fixture_cmp.expected(page)
    rec = [(0, ("3",) + ("-",) * 5)]
    assert not fixture_cmp.compare(exp, rec, [(0, 100)], "t", [], len(page["bars"]))
    assert fixture_cmp.compare(exp, rec, [(0, 100), (100, 200)], "t", [], len(page["bars"]))


def test_welded_mark_gives_one_warning_naming_both_readings(caplog: pytest.LogCaptureFixture) -> None:
    """Lead cleanup (3): a welded '13' (uncertain whole, confident end with a digit-sized rest) is reported once."""
    mask, sy = _page([(_welded("1", "3"), 400, 2)])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        read = recognize.read_system(mask, sy)
        recognize.consensus([read])
        recognize.finalize(read)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "string 3" in warnings[0] and "'3'" in warnings[0], warnings


CHAUCHAU = "sample_data/델리스파이스 - 챠우챠우 (너의 목소리가 들려).mp4"


def test_circled_two_digit_fret_is_one_ringed_note(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph F-F + architect rule 12 (ring = long note): chauchau page 21 (f~5440), bar 85, the circled "15" on
    the high-e string is one note, fret 15, ringed, with no two-digit or unexplained-mark WARNING."""
    images = _frames(ROOT / CHAUCHAU, [5438, 5440, 5442])
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        reads = _read([images[f] for f in (5438, 5440, 5442)])
        bars = [b for r in reads for b in recognize.finalize(r)]
    first = [(n.string, n.fret, n.ringed) for e in bars[0].events for n in e.notes]
    assert first[:1] == [(5, 15, True)], first
    assert not [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
                and ("two-digit" in r.getMessage() or "marks not converted" in r.getMessage())
                and bars[0].x0 <= float(re.search(r"x=(\d+)", r.getMessage()).group(1)) < bars[0].x1]


def test_rest_exemption_needs_a_confident_rest(caplog: pytest.LogCaptureFixture) -> None:
    """Lead (a): an uncertain 'rest' label on a string line gets the located WARNING; a confident one is exempt
    (counted at INFO)."""
    sy = _system([(60, 1600)], [(58, 60), (1600, 1602)])
    unsure = recognize.FretGlyph(0, 0, 2, 400, 150, 18, 30, np.ones((30, 18), np.uint8),
                                 glyphs.Match("rest", 0.74, "7", 0.73))
    sure = recognize.FretGlyph(0, 0, 4, 800, 220, 18, 30, np.ones((30, 18), np.uint8), _sure("rest"))
    read = recognize.SystemRead(0, 0, sy, 0.0, [unsure, sure], [], digit_w=18)
    with caplog.at_level(logging.INFO, logger="gp8tab.recognize"):
        recognize.finalize(read)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("string 3" in m and "'rest'" in m for m in warned) and not any("string 5" in m for m in warned)
    assert any("1 confident rest" in r.getMessage() for r in caplog.records if r.levelno == logging.INFO)


def test_fixture_compare_checks_ringed() -> None:
    """Architect gate: fixture events with "ringed": true must match exactly (and a ringed reading of a plain one fails)."""
    page = {"bars": [{"events": [{"kind": "notes", "frets": ["3", "-", "-", "-", "-", "-"], "ringed": True},
                                 {"kind": "notes", "frets": ["5", "-", "-", "-", "-", "-"]}]}]}
    exp = fixture_cmp.expected(page)
    ok = [(0, ("3",) + ("-",) * 5, True), (0, ("5",) + ("-",) * 5, False)]
    assert not fixture_cmp.compare(exp, ok, [(0, 100)], "t", [], 1)
    assert fixture_cmp.compare(exp, [(0, ok[0][1], False), ok[1]], [(0, 100)], "t", [], 1)
    assert fixture_cmp.compare(exp, [ok[0], (0, ok[1][1], True)], [(0, 100)], "t", [], 1)


# --- rule 12b: rings around one digit or a whole chord column (synthetic renderings of the user's references) --------

def _arial_digit(digit: str, s: float) -> np.ndarray:
    """Binary Arial digit with a cap height of 0.85 s (the Phase 1 videos: 0.82-0.94 s)."""
    spec = "arial.ttf"
    font = render_glyphs._font(spec, render_glyphs._size_for_cap(spec, round(0.85 * s)))
    return render_glyphs.tight(render_glyphs.render(digit, font) >= 128).astype(bool)


def _reference(s: float, light: bool, bars: list[dict]) -> np.ndarray:
    """A synthetic TAB page: 6 lines s apart, len(bars) + 1 barlines, columns of digits spread evenly in each bar.

    bar dict: one column {"frets": {line: digit}, "ring": bool, "stem": None | "short" | "full", "overshoot": bool}
    or {"columns": [column dicts]}. Digits are Arial at 0.85 s; rings are ellipses around a column, stroke 0.12 s.
    """
    bar_w = int(10 * s)
    top = int(4 * s)
    width, height = int(len(bars) * bar_w + 4 * s), int(top + 5 * s + 6 * s)
    ink, paper = (235, 235, 235), (30, 30, 30)
    if not light:
        ink, paper = paper, ink
    img = np.full((height, width, 3), paper, np.uint8)
    lines = [top + round(k * s) for k in range(6)]
    x0 = int(2 * s)
    t = max(1, round(0.05 * s))
    for y in lines:
        img[y:y + t, x0:x0 + len(bars) * bar_w + t] = ink
    for k in range(len(bars) + 1):
        img[lines[0]:lines[-1] + t, x0 + k * bar_w:x0 + k * bar_w + t] = ink
    for k, bar in enumerate(bars):
        columns = bar.get("columns", [bar])
        for j, col in enumerate(columns):
            cx = x0 + k * bar_w + round((j + 1) * bar_w / (len(columns) + 1))
            _draw_column(img, col, cx, lines, s, t, ink, paper)
    return img


def _draw_column(img: np.ndarray, col: dict, cx: int, lines: list[int], s: float, t: int, ink: tuple,
                 paper: tuple) -> None:
    used = sorted(col["frets"])
    crops = {line: _arial_digit(col["frets"][line], s) for line in used}
    pad = round(0.15 * s)
    for line in used:
        x = cx - crops[line].shape[1] // 2
        img[lines[line]:lines[line] + t, x - pad:x + crops[line].shape[1] + pad] = paper   # line knocked out
    for line in used:
        h = crops[line].shape[0]
        y0, x = lines[line] - h // 2, cx - crops[line].shape[1] // 2
        img[y0:y0 + h, x:x + crops[line].shape[1]][crops[line]] = ink
    if col.get("ring"):
        hw, margin, stroke = col.get("ring_shape", (0.8, 0.6, 0.12))    # half-width, vertical margin, stroke (s)
        ya, yb = lines[used[0]] - margin * s, lines[used[-1]] + margin * s
        if col.get("overshoot"):
            ya, yb = lines[0] - 0.9 * s, lines[-1] + 0.9 * s
        cv2.ellipse(img, (cx, round((ya + yb) / 2)), (round(hw * s), round((yb - ya) / 2)), 0, 0, 360, ink,
                    max(1, round(stroke * s)), cv2.LINE_AA)
    if col.get("stem"):                         # TAB-style stem below the staff, short (half) or full length
        length = round((1.2 if col["stem"] == "short" else 2.5) * s)
        img[lines[-1] + round(0.3 * s):lines[-1] + round(0.3 * s) + length, cx:cx + t + 1] = ink


REF_B = [{"frets": {1: "1", 2: "0", 3: "2", 4: "3"}, "ring": True},
         {"frets": {1: "1", 2: "2", 3: "3"}, "ring": True},
         {"frets": {0: "3", 1: "0", 2: "0", 3: "0", 4: "2", 5: "3"}, "ring": True, "overshoot": True}]


def _read_page(img: np.ndarray) -> tuple[list[recognize.RawBar], list[staff.System]]:
    """A synthetic page through the pipeline's working scale (s = 20 is upscaled, WP2.2) and reader."""
    reads = _read([img])
    return [b for r in reads for b in recognize.finalize(r)], [r.system for r in reads]


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_reference_b_column_rings(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """Rule 12b, reference B: one tall ellipse around each chord, no stems -> one ringed event per bar with exactly
    those frets, no ties or parentheses, no extra barlines, no WARNING. At s = 20 (upscaled) a digit within ~2 px of
    its ring merges with it, so only a located uncertain WARNING on a digit touching its ring is allowed (§4.3)."""
    img = _reference(s, light, REF_B)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        reads = _read([img])
        bars = [b for r in reads for b in recognize.finalize(r)]
    assert len(reads) == 1 and len(bars) == 3
    assert not [g for g in reads[0].glyphs if g.match is not None and g.match.label in recognize.PAREN_LABELS]
    for bar, spec in zip(bars, REF_B):
        events = [e for e in bar.events if e.kind == "notes"]
        want = sorted((5 - line, int(d)) for line, d in spec["frets"].items())
        assert [sorted((n.string, n.fret) for n in e.notes) for e in events] == [want]
        assert all(n.ringed and not n.tie_dest for e in events for n in e.notes)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    if s >= 35:
        assert not warnings
    else:
        assert not _touch_warnings_only(warnings, img, _reference(s, light, [dict(c, ring=False) for c in REF_B]),
                                        _reference(s, light, [{"frets": {}}] * 3))


REF_A = [{"frets": {2: "3"}, "ring": True},
         {"frets": {2: "3"}, "ring": True, "stem": "short"},
         {"frets": {2: "3"}, "stem": "full"}]


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_reference_a_single_rings(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """Rule 12b, reference A (one column per bar here): a circled '3' is a ringed note with or without a stem; a plain
    '3' with a stem is not ringed; no WARNING."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars, _ = _read_page(_reference(s, light, REF_A))
    got = [[(n.string, n.fret, n.ringed) for e in b.events if e.kind == "notes" for n in e.notes] for b in bars]
    assert got == [[(3, 3, True)], [(3, 3, True)], [(3, 3, False)]]
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


REF_A_FULL = [{"frets": {2: "3"}, "ring": True},
              {"columns": [{"frets": {2: "3"}, "ring": True, "stem": "short"}] * 2},
              {"columns": [{"frets": {2: "3"}, "stem": "full"}] * 4}]


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_reference_a_full_layout(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """Rule 12b, reference A as drawn (architect): bar 1 one circled '3', bar 2 two circled '3's with short stems,
    bar 3 four plain '3's with full stems -> 1 + 2 ringed and 4 unringed notes, no WARNING."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars, _ = _read_page(_reference(s, light, REF_A_FULL))
    got = [[(n.string, n.fret, n.ringed) for e in b.events if e.kind == "notes" for n in e.notes] for b in bars]
    assert got == [[(3, 3, True)], [(3, 3, True)] * 2, [(3, 3, False)] * 4]
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


COUNTERS = [{"frets": {0: "0", 1: "6", 2: "8", 3: "9", 4: "4"}}, {"frets": {1: "8", 2: "0", 3: "6"}}]


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_digit_counters_are_not_rings(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """Architect (WP4.1): an unringed stacked column of 0, 6, 8, 9, 4 (merged into one tall component by the ring
    closing) is no ring: every digit is read, none is ringed, no WARNING."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars, _ = _read_page(_reference(s, light, COUNTERS))
    for bar, spec in zip(bars, COUNTERS):
        notes = [(n.string, n.fret, n.ringed) for e in bar.events if e.kind == "notes" for n in e.notes]
        assert sorted(notes) == sorted((5 - line, int(d), False) for line, d in spec["frets"].items())
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("key", VIDEOS)
def test_ring_removal_keeps_every_counter_digit(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Lead (WP4.1): on every fixture page, each 0/6/8/9/4 read without rule 12b is still read with it (a digit's
    own counter is never taken for a ring)."""
    fixture = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    images = _frames(ROOT / fixture["video"], [p["frame"] + d for p in fixture["pages"] for d in (-2, 0, 2)])

    def counters(reads: list[recognize.SystemRead]) -> list[tuple[int, int, str]]:
        return sorted((g.line, round(g.cx / 4), g.match.label) for r in reads for g in r.glyphs
                      if g.match.label in set("04689"))

    for p in fixture["pages"]:
        frames = [images[p["frame"] + d] for d in (-2, 0, 2)]
        with_rings = counters(_read(frames, p["t"]))
        monkeypatch.setattr(recognize, "_column_rings", lambda *a, **k: (None, None, None))
        without = counters(_read(frames, p["t"]))
        monkeypatch.undo()
        missing = [c for c in without if c not in with_rings]
        assert not missing, (p["t"], missing)


RING_CASES = {
    "tight 0.5": [{"frets": {0: "0", 1: "8", 2: "6", 3: "9", 4: "4", 5: "0"}, "ring": True,
                   "ring_shape": (0.5, 0.6, 0.12)}],
    "tight 0.6": [{"frets": {0: "8", 1: "0", 2: "6", 3: "9", 4: "4", 5: "8"}, "ring": True,
                   "ring_shape": (0.6, 0.6, 0.12)}],
    "thick touching": [{"frets": {2: "8"}, "ring": True, "ring_shape": (0.45, 0.45, 0.2)},
                       {"frets": {1: "1", 2: "0", 3: "2"}, "ring": True, "ring_shape": (0.6, 0.45, 0.2)}],
    "overshoot": [{"frets": {0: "3", 1: "0", 2: "0", 3: "0", 4: "2", 5: "3"}, "ring": True, "overshoot": True}],
}


def _notes_of(bars: list[recognize.RawBar]) -> list[list[tuple[int, int, bool, bool]]]:
    return [[(n.string, n.fret, n.ringed, n.tie_dest) for e in b.events if e.kind == "notes" for n in e.notes]
            for b in bars]


@pytest.mark.parametrize("case", list(RING_CASES))
@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_rings_never_cost_a_note_silently(case: str, s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets R1/R2 (lead): for every synthetic ring case, the notes read with the ring are those read without it,
    now ringed; a note that cannot be separated from its ring is read uncertain or dropped with a located WARNING,
    never silently, and a ring side is never a parenthesis (no tie)."""
    spec = RING_CASES[case] + [{"frets": {2: "5"}}] * max(0, 3 - len(RING_CASES[case]))   # a page of 3 bars
    plain, _ = _read_page(_reference(s, light, [dict(c, ring=False) for c in spec]))
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        ringed, _ = _read_page(_reference(s, light, spec))
    located = fixture_cmp.warned([r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING])
    for bar_plain, bar_ring in zip(_notes_of(plain), _notes_of(ringed)):
        assert not [n for n in bar_ring if n[3]], bar_ring                       # no tie from a ring side
        have = {(st, fr) for st, fr, *_ in bar_ring}
        for st, fr, _, _ in bar_plain:
            assert (st, fr) in have or any(line == 6 - st for line, _ in located), (case, st, fr, bar_ring)
    for bar_ring, col in zip(_notes_of(ringed), spec):
        assert all(r == bool(col.get("ring")) for _, _, r, _ in bar_ring), bar_ring


def test_ink_inside_a_barline_always_warns_located(monkeypatch: pytest.MonkeyPatch,
                                                   caplog: pytest.LogCaptureFixture) -> None:
    """Lead (WP4.1): frets that fall inside a barline group (whatever made the group) always leave a located WARNING
    naming their string (rule 11). Here staff reports a barline group over a tightly ringed chord column (as it did
    for cr-frets' tight ellipse after the WP2.2 upscale): digits split by the ring and the line must still warn."""
    s = 35.0
    img = _reference(s, True, RING_CASES["tight 0.5"] + [{"frets": {2: "5"}}] * 2)
    polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    sy = staff.find_systems(img, polarity)[0]
    cx = int(2 * s) + int(10 * s) // 2
    sy.barlines = sorted(sy.barlines + [(cx - 12, cx + 12)])           # a false barline group over the first column
    mask = ink.ink_mask(img, polarity, sy.s)
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        recognize.read_system(mask, sy)
    located = fixture_cmp.warned([r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING])
    assert {line for line, x in located if abs(x - cx) <= s} == {1, 2, 3, 4, 5, 6}


def _placed(s: float, light: bool, placements: list[tuple[float, dict]]) -> np.ndarray:
    """qa-glyph's ring variants: two bars with a far '0' each (so both bars exist), then columns drawn at
    x = middle barline + dx * s."""
    img = _reference(s, light, [{"frets": {5: "0"}}, {"frets": {5: "0"}}])
    ink_, paper = ((235,) * 3, (30,) * 3) if light else ((30,) * 3, (235,) * 3)
    lines = [int(4 * s) + round(k * s) for k in range(6)]
    for dx, col in placements:
        _draw_column(img, col, int(2 * s + 10 * s + dx * s), lines, s, max(1, round(0.05 * s)), ink_, paper)
    return img


QA_CHORD = {1: "1", 2: "0", 3: "2", 4: "3"}


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_ring_touching_a_barline_is_a_ring(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph G1: a ringed chord whose ellipse touches the barline is read exactly, ringed, bar count unchanged,
    no WARNING (the barline is removed from the ring search, the ring's contour is not cut by it). At s = 20
    (upscaled) only a located uncertain WARNING on a digit touching its ring is allowed (§4.3)."""
    img = _placed(s, light, [(-0.85, {"frets": QA_CHORD, "ring": True})])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        reads = _read([img])
        bars = [b for r in reads for b in recognize.finalize(r)]
    assert not [g for g in reads[0].glyphs if g.match is not None and g.match.label in recognize.PAREN_LABELS]
    chord = sorted((5 - line, int(d), True, False) for line, d in QA_CHORD.items())
    assert [sorted(b) for b in _notes_of(bars)] == [sorted(chord + [(0, 0, False, False)]), [(0, 0, False, False)]]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    if s >= 35:
        assert not warnings
    else:
        assert not _touch_warnings_only(warnings, img, _placed(s, light, [(-0.85, {"frets": QA_CHORD})]),
                                        _reference(s, light, [{"frets": {}}] * 2))


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_parenthesised_note_beside_a_ring(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph G2: "(5)" on high e right of a ringed chord (its '(' touching the ellipse) is read as a tie
    destination, or at least gets a located WARNING on string 1; the ringed chord is read exactly."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars, _ = _read_page(_placed(s, light, [(2.5, {"frets": QA_CHORD, "ring": True}),
                                                (3.6, {"frets": {0: "(5)"}})]))
    notes = _notes_of(bars)[1]
    chord = sorted((5 - line, int(d), True, False) for line, d in QA_CHORD.items())
    assert sorted(n for n in notes if n[0] != 5) == sorted(chord + [(0, 0, False, False)])
    located = fixture_cmp.warned([r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING])
    assert [n for n in notes if n[0] == 5] == [(5, 5, False, True)] or any(line == 1 for line, _ in located)


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("light", [True, False])
def test_parenthesised_note_beside_a_plain_chord(s: float, light: bool, caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph G2 control: without a ring, "(5)" is a tie destination and nothing is warned (the ring-side guard
    must not fire)."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars, _ = _read_page(_placed(s, light, [(2.5, {"frets": QA_CHORD}), (3.6, {"frets": {0: "(5)"}})]))
    assert (5, 5, False, True) in _notes_of(bars)[1]
    assert not [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


# --- P2-3: edge bars of tape views (ADR 0007 §3) ---------------------------------------------------------------------

def _tape_view(barlines: tuple[int, ...], digits: list[tuple[str, int, int]], w: int = 1400,
               start: int = 0) -> np.ndarray:
    """Light-on-dark view whose staff lines run from x `start` to the right frame edge (marlboro: both edges),
    barlines only inside, summer digit crops pasted on the lines at (x, line)."""
    s = 35                                      # the scale of the summer crops (as _page)
    ys = [100 + s * k for k in range(6)]
    img = np.full((400, w, 3), 20, np.uint8)
    for y in ys:
        cv2.line(img, (start, y), (w - 1, y), (230,) * 3, 1)
    for x in barlines:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (230,) * 3, 1)
    for label, x, line in digits:
        crop = _digit_crop(label)
        h, cw = crop.shape
        y0 = ys[line] - h // 2
        img[y0 - 2:y0 + h + 2, x - 3:x + cw + 3] = 20
        img[y0:y0 + h, x:x + cw][crop > 0] = 230
    return img


def _edge_bars(img: np.ndarray, tape: bool) -> list[recognize.RawBar]:
    reads = _read([img] * 3)
    for read in reads:
        read.tape = tape
    return [b for r in reads for b in recognize.finalize(r)]


def test_partial_bars_at_both_view_edges_are_edge_bars(caplog: pytest.LogCaptureFixture) -> None:
    """P2-3 gate: a view cut out of a tape has partial bars at both edges, bounded by the end of the staff lines and not
    by a barline. They are flagged `edge` (tape.merge never emits them); the bars between two barlines are not. A
    narrow sliver at the left edge holding a note is neither restored nor warned in tape mode: 0 WARNINGs."""
    img = _tape_view((40, 600, 1160), [("3", 14, 2), ("1", 300, 1), ("0", 880, 3), ("2", 1300, 4)])
    with caplog.at_level(logging.WARNING):
        bars = _edge_bars(img, tape=True)
    assert [(b.edge, b.restored) for b in bars] == [(True, False), (False, False), (False, False), (True, False)]
    assert [[n.fret for e in b.events for n in e.notes] for b in bars] == [[3], [1], [0], [2]]
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []


def test_edge_sliver_outside_tape_mode_is_restored_as_before(caplog: pytest.LogCaptureFixture) -> None:
    """Phase 1 behaviour is unchanged: the narrow sliver holding a note is restored as a bar with its WARNING; it is
    flagged `edge` too, and so is the wide last bar ending at the line end (no edge barline in an unseen video)."""
    img = _tape_view((40, 600, 1160), [("3", 14, 2), ("1", 300, 1), ("0", 880, 3), ("2", 1300, 4)])
    with caplog.at_level(logging.WARNING):
        bars = _edge_bars(img, tape=False)
    assert [(b.edge, b.restored) for b in bars] == [(True, True), (False, False), (False, False), (True, False)]
    assert any("narrow segment holds 1 note/rest events; restored as a bar" in r.getMessage() for r in caplog.records)


MARLBORO = ROOT / "sample_data" / "tuki. - マルボロ.mp4"


@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
def test_stacked_tie_parentheses_column_is_four_tie_destinations() -> None:
    """marlboro bar 25 (view 8, frames 4378-4498; qa-glyph's fixture view 7): the column '(1)(1)(1)(0)' has its
    parentheses joined into two wavy chains; the stem opening took a 1-px sliver out of each, splitting the
    parentheses. They are one stroke's slivers, not stems: all four notes are tie destinations."""
    frames = _frames(MARLBORO, [4378, 4438, 4498])
    images = [video._work(frames[n], 1.875) for n in (4378, 4438, 4498)]
    sy = staff.find_systems(images[1], "light")[0]
    mask = np.logical_and.reduce([ink.ink_mask(i, "light", sy.s) for i in images])
    read = recognize.read_system(mask, sy, 7, 0, 69.2, 1.875)
    recognize.consensus([read])
    column = [e for b in recognize.finalize(read) for e in b.events if 1590 < e.x < 1650]
    assert len(column) == 1
    assert sorted((5 - n.string, n.fret, n.tie_dest) for n in column[0].notes) == [
        (0, 1, True), (1, 1, True), (2, 1, True), (3, 0, True)]



def test_staff_start_inside_the_frame_is_the_tape_start(caplog: pytest.LogCaptureFixture) -> None:
    """cr-p2 M2: in a tape view only a staff end AT the frame edge is a cut (edge bar). A staff that starts inside the
    frame without a start barline is the tape's start: its first bar is complete and written."""
    img = _tape_view((600, 1160), [("3", 300, 2), ("1", 880, 1), ("2", 1300, 4)], start=150)
    bars = _edge_bars(img, tape=True)
    assert [b.edge for b in bars] == [False, False, True]


def test_fixture_strokes_are_compared_per_event() -> None:
    """Lead (F-P24e/g): the tape fixture gate scores pick strokes - an event whose stroke differs from the fixture's
    (up written down, or none) is a difference; matching strokes and events the fixture leaves without one are not."""
    page = {"bars": [{"events": [{"kind": "notes", "stroke": "down"}, {"kind": "slash", "stroke": "up"},
                                 {"kind": "slash", "stroke": "down"}, {"kind": "rest", "stroke": None}]}]}
    events = [recognize.RawEvent(10, "notes", [], stroke="down"), recognize.RawEvent(20, "slash", [], stroke="down"),
              recognize.RawEvent(30, "slash", [], stroke=None), recognize.RawEvent(40, "rest", [])]
    bar = recognize.RawBar(0, 0, 0, 0, 100, events, [], [])
    problems = fixture_cmp.compare_strokes(page, [bar], "view 0")
    assert problems == ["view 0 bar 0: slash event stroke down, expected up",
                        "view 0 bar 0: slash event stroke None, expected down"]


def test_stem_beside_a_broken_column_stays_a_stem() -> None:
    """cr-p2 R2-2: a 1-px stem across the strings with an anti-aliased partner column (ink on 90 % of its rows, broken
    every 10 rows) is a straight stroke, not a scalloped parenthesis chain: it stays a stem."""
    s = 30.0
    ys = [100 + s * k for k in range(6)]
    region = np.zeros((300, 300), np.uint8)
    for y in ys:
        region[int(y), :] = 1
    region[90:260, 100] = 1                                    # the stem
    partner = np.ones(170, np.uint8)
    partner[::10] = 0                                          # broken every 10 rows: runs shorter than the opening
    region[90:260, 101] = partner
    glyph, vertical = recognize._structure(region, s)
    before = int(vertical[:, 100].sum())
    recognize._stroke_slivers(region, glyph, vertical, [y for y in ys])
    assert before > 0 and int(vertical[:, 100].sum()) == before


def _sliver_region(width: int, scalloped: bool) -> tuple[np.ndarray, list[float]]:
    """Six lines (s 30); a vertical run of `width` px at x 100 across the strings; beside it either a scalloped chain
    (ink 2 px wide left of it on alternate 15-row stretches, right of it on the others) or a straight anti-aliased
    partner column on its right broken every 10 rows."""
    ys = [100 + 30.0 * k for k in range(6)]
    region = np.zeros((300, 300), np.uint8)
    for y in ys:
        region[int(y), :] = 1
    region[90:260, 100:100 + width] = 1
    for r in range(90, 260):
        if scalloped:
            if (r // 15) % 2:
                region[r, 98:100] = 1
            else:
                region[r, 100 + width:102 + width] = 1
        elif r % 10:
            region[r, 100 + width] = 1
    return region, ys


@pytest.mark.parametrize("width", [1, 2])
def test_scalloped_sliver_goes_back_to_the_glyph_mask(width: int) -> None:
    """marlboro bar 13 (the page mask of view 4): the stem opening took a 2-px sliver out of the "(1)(1)(1)(3)" chain; a
    run up to 2 px wide with scalloped side ink is given back; a stem of that width beside a straight partner column
    stays a stem."""
    region, ys = _sliver_region(width, True)
    glyph, vertical = recognize._structure(region, 30.0)
    assert vertical[:, 100].sum() > 0
    recognize._stroke_slivers(region, glyph, vertical, ys)
    assert vertical[90:260, 100:100 + width].sum() == 0
    region, ys = _sliver_region(width, False)
    glyph, vertical = recognize._structure(region, 30.0)
    before = int(vertical[:, 100].sum())
    recognize._stroke_slivers(region, glyph, vertical, ys)
    assert before > 0 and int(vertical[:, 100].sum()) == before
