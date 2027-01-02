"""WP5a part 1: TAB-style rhythm marks (stems.py) on synthetic staves and on the fixture pages (ADR 0004 §1)."""
import json
import logging
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from conftest import ROOT, load_fixture

from gp8tab import glyphs, ink, layout, recognize, rhythm, staff, stems

sys.path.insert(0, str(ROOT / "tools"))
import fixture_cmp  # noqa: E402
import render_glyphs  # noqa: E402

log = logging.getLogger(__name__)
FIXTURES = ROOT / "tests" / "fixtures"
DOT = {0: 1.0, 1: 1.5, 2: 1.75}
HEAD = {"notes": "note", "slash": "slash", "tie": "none"}


def fixture_page_mask(video: str, frame: int) -> tuple[np.ndarray, list[staff.System], str]:
    """AND of the ink masks of 3 frames around `frame` (live video drops out), the page's systems and polarity."""
    cap = cv2.VideoCapture(str(ROOT / video))
    frames = []
    for f in (frame - 2, frame, frame + 2):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            frames.append(img)
    cap.release()
    image = frames[len(frames) // 2]
    polarity = staff.detect_polarity(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    systems = staff.find_systems(image, polarity)
    s = systems[0].s if systems else 20.0
    mask = np.logical_and.reduce([ink.ink_mask(f, polarity, s) for f in frames])
    return mask, systems, polarity


def expected(page: dict) -> tuple[list[tuple[str, int, int, bool]], list[tuple[int, bool]]]:
    """Stem events (head, value, dots, uncertain) and rests (value, uncertain) of a fixture page, in reading order.
    Uncertain events and events without TAB rhythm (dur null) take part in the alignment but are not scored
    (architecture §9); whole notes have no stem."""
    stem_events, rests = [], []
    for bar in page["bars"]:
        for e in bar["events"]:
            unsure = "uncertain" in e or e.get("rhythm_src") != "tab_stems" or e.get("dur") is None
            if unsure and e["kind"] == "rest":
                continue
            value = round(16 / (e["dur"] / DOT[e.get("dots", 0)])) if e.get("dur") else 0
            if e["kind"] == "rest":
                rests.append((value, unsure))
            elif not (value == 1 and e["kind"] == "notes"):
                head = "muted" if e.get("muted") else HEAD[e["kind"]]
                stem_events.append((head, value, e.get("dots", 0), unsure))
    return stem_events, rests


def align(a: list, b: list, weak: list[bool] | None = None) -> list[tuple[int | None, int | None]]:
    """Global alignment (Needleman-Wunsch) of two sequences of kinds: match +2 (+1 for a weak item of `a`, so certain
    items are preferred when scores tie), substitution -1, gap -1."""
    n, m = len(a), len(b)
    weak = weak or [False] * n

    def hit(i: int, j: int) -> int:
        return (1 if weak[i] else 2) if a[i] == b[j] else -1

    score = np.zeros((n + 1, m + 1))
    score[:, 0] = -np.arange(n + 1)
    score[0, :] = -np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = score[i - 1, j - 1] + hit(i - 1, j - 1)
            score[i, j] = max(diag, score[i - 1, j] - 1, score[i, j - 1] - 1)
    out, i, j = [], n, m
    while i or j:
        if i and j and score[i, j] == score[i - 1, j - 1] + hit(i - 1, j - 1):
            out.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and score[i, j] == score[i - 1, j] - 1:
            out.append((i - 1, None))
            i -= 1
        else:
            out.append((None, j - 1))
            j -= 1
    return out[::-1]


def compare(found: list[tuple[str, int, int]], want: list[tuple[str, int, int, bool]]) -> dict:
    """Align detected and expected stem events by head kind (both in x order) and score them. Same-kind pairs with a
    certain event are found (value and dots checked); any pair with an uncertain event is neutral; a different-kind
    pair with a certain event counts as one missing and one spurious."""
    pairs = align([w[0] for w in want], [f[0] for f in found], [w[3] for w in want])
    matched = [(want[i], found[j]) for i, j in pairs
               if i is not None and j is not None and not want[i][3] and want[i][0] == found[j][0]]
    neutral = sum(1 for i, j in pairs if i is not None and j is not None and want[i][3])
    certain = [w for w in want if not w[3]]
    spurious = len(found) - len(matched) - neutral
    return {"expected": len(certain), "found": len(matched), "spurious": spurious,
            "value_ok": sum(w[1] == f[1] and w[2] == f[2] for w, f in matched),
            "kinds": {k: (sum(w[0] == k for w in certain), sum(w[0] == k for w, _ in matched),
                          sum(f[0] == k for f in found) - sum(f[0] == k for _, f in matched)
                          - sum(1 for i, j in pairs
                                if i is not None and j is not None and want[i][3] and found[j][0] == k))
                      for k in ("note", "slash", "muted", "none")}}


def page_report(key: str) -> list[dict]:
    """Per fixture page: stems/rests read with the video's style (estimated over the fixture pages first)."""
    fx = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    pages = []
    for page in fx["pages"]:
        frame = page.get("frame") or int(round(page["t"] * fx["fps"]))
        mask, systems, _ = fixture_page_mask(fx["video"], frame)
        pages.append((page, mask, systems))
    style = stems.estimate_style([stems.read_marks(m, sy) for _, m, systems in pages for sy in systems])
    out = []
    for page, mask, systems in pages:
        found, rests = [], []
        for sy in systems:
            marks = stems.read_marks(mask, sy, style)
            found += [(st.head, st.value, st.dots) for st in marks.stems]
            rests += [r.value for r in marks.rests]
        want, want_rests = expected(page)
        rep = compare(found, want)
        rep.update(t=page["t"], style=style, rests=(len(want_rests), len(rests)), rest_values=(want_rests, rests))
        out.append(rep)
    return out


# --- synthetic staves ------------------------------------------------------------------------------------------------
S = 20
Y0 = 60
LINES = [Y0 + S * k for k in range(6)]
TIP = int(LINES[-1] + 2.5 * S)


def _system(w: int = 900) -> staff.System:
    return staff.System([float(y) for y in LINES], float(S), 40, w - 40, [(40, w - 40)], None,
                        [(40, 40), (w - 40, w - 40)],
                        [1])


def _canvas(w: int = 900) -> np.ndarray:
    img = np.zeros((TIP + 3 * S, w), np.uint8)
    for y in LINES:
        img[y, 40:w - 40] = 255
    return img


def _digit(img: np.ndarray, x: int, line: int, text: str = "3") -> None:
    y = LINES[line]
    img[y - 9:y + 10, x - 8:x + 9] = 0
    cv2.putText(img, text, (x - 6, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 2)


def _stem(img: np.ndarray, x: int, top: int) -> None:
    img[top:TIP + 1, x:x + 2] = 255


def test_values_from_beams_and_short_stem() -> None:
    """Quarter (no beam), 8th pair (1 beam), 16th pair (2 beams), half (short detached stem), whole (no stem)."""
    img = _canvas()
    for x in (100, 160, 220, 280, 340, 400):
        _digit(img, x, 3)
    for x in (100, 160, 220, 280, 340):
        _stem(img, x, LINES[3] + 11)
    img[TIP - 2:TIP + 1, 160:222] = 255                                # 8th beam
    img[TIP - 2:TIP + 1, 280:342] = 255                                # 16th beams
    img[TIP - 9:TIP - 6, 280:342] = 255
    img[TIP - 12:TIP + 1, 460:462] = 255                               # half note: short stem near the tip only
    _digit(img, 460, 3)
    marks = stems.read_marks(img > 0, _system(), stems.Style("below", 2.5, True))
    got = [(round(st.x), st.value, st.head) for st in marks.stems]
    assert [v for _, v, _ in got] == [4, 8, 8, 16, 16, 2], got
    assert all(h == "note" for _, _, h in got)


def test_slash_head_and_stem_only_tie() -> None:
    """A diagonal between lines 2 and 3 on its stem is a slash; a stem with nothing above it is a stem-only tie."""
    img = _canvas()
    for k in range(3):
        _digit(img, 100 + 60 * k, 4)
        _stem(img, 100 + 60 * k, LINES[4] + 11)
    cv2.line(img, (400, LINES[3] - 2), (420, LINES[2] + 2), 255, 3)    # slash, lower end at x 400
    _stem(img, 400, LINES[3] - 2)
    _stem(img, 480, LINES[-1] + int(0.9 * S))                          # tie: starts below the staff, no mark above
    heads = [st.head for st in stems.read_marks(img > 0, _system(), stems.Style("below", 2.5, True)).stems]
    assert heads == ["note", "note", "note", "slash", "none"], heads


def test_no_stems_without_tab_rhythm() -> None:
    """A TAB without stems (interstellar) gives no style and no stems; stems above a system with a 5-line staff over
    it belong to that staff."""
    img = _canvas()
    _digit(img, 100, 2)
    m = stems.read_marks(img > 0, _system())
    assert m.side is None and m.stems == []
    assert stems.estimate_style([m]) is None
    sy = _system()
    up = np.zeros((TIP + 3 * S + 100, 900), bool)
    up[100:] = img > 0
    for x in (200, 260, 320):
        up[30:100 + LINES[0] - 5, x:x + 2] = True                      # long strokes coming down from above
    shifted = staff.System([y + 100 for y in sy.string_y], sy.s, sy.x0, sy.x1, sy.bars, (100, 140, 10.0),
                           sy.barlines, sy.span)
    assert stems.read_marks(up, shifted).stems == []


# --- fixture gates (architecture §8 WP5a) ----------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["summer", "mishiranu", "dream", "chauchau"])
def test_fixture_marks(key: str) -> None:
    """Per fixture page: every TAB-stem event found with value and dots exact, no spurious stem; slash, muted-slash,
    stem-only tie and rest events: none missing, none extra; rest type exact."""
    fx = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    if not (ROOT / fx["video"]).exists():
        pytest.skip(f"video not found: {fx['video']}")
    for rep in page_report(key):
        where = f"{key} t={rep['t']}"
        assert rep["found"] == rep["expected"] and rep["spurious"] == 0, (where, rep)
        assert rep["value_ok"] == rep["expected"], (where, rep)
        want_rests = [v for v, unsure in rep["rest_values"][0] if not unsure]
        assert rep["rest_values"][1] == want_rests, (where, rep["rest_values"])


def test_interstellar_has_no_tab_marks() -> None:
    fx = json.loads((FIXTURES / "interstellar.json").read_text(encoding="utf-8"))
    if not (ROOT / fx["video"]).exists():
        pytest.skip(f"video not found: {fx['video']}")
    for page in fx["pages"]:
        mask, systems, _ = fixture_page_mask(fx["video"], page.get("frame") or int(round(page["t"] * fx["fps"])))
        for sy in systems:
            m = stems.read_marks(mask, sy)
            assert m.stems == [] and m.rests == [], (page["t"], len(m.stems), len(m.rests))


# --- ring + stem durations (architecture §4.4 "Long notes: ring + stem", user reference pictures A and B) -----------
WHOLE, HALF, QUARTER = 16, 8, 4


def test_reference_a() -> None:
    """A: bar 1 a circled 3 without stem -> whole; bar 2 two circled 3s with short stems -> halves; bar 3 four plain
    3s with full stems -> quarters. No WARNING."""
    assert stems.long_note_duration(True, "none", 0, 0, True, WHOLE, None, True) == (WHOLE, [])
    for _ in range(2):
        assert stems.long_note_duration(True, "short", 0, 0, False, WHOLE, None, True) == (HALF, [])
    for _ in range(4):
        assert stems.long_note_duration(False, "full", 0, 0, False, WHOLE, None, True) == (QUARTER, [])


@pytest.mark.parametrize("bar_len", [16, 12])
def test_reference_b_ringed_chord_fills_the_bar(bar_len: int) -> None:
    """B: one ellipse-enclosed chord per bar, no stems -> it fills the bar (whole in 4/4; dotted half in 3/4)."""
    assert stems.long_note_duration(True, "none", 0, 0, True, bar_len, None, True) == (bar_len, [])


def test_short_stem_with_dot_is_a_dotted_half() -> None:
    assert stems.long_note_duration(True, "short", 0, 1, False, WHOLE, None, True) == (12, [])


def test_population_is_only_a_cross_check_with_stem_evidence() -> None:
    """Stem evidence decides; a bar population that disagrees gives one [rhythm] WARNING."""
    d, warn = stems.long_note_duration(True, "none", 0, 0, False, WHOLE, None, True)
    assert d == WHOLE and len(warn) == 1 and warn[0].startswith("[rhythm]")
    d, warn = stems.long_note_duration(True, "short", 0, 0, True, WHOLE, None, True)
    assert d == HALF and len(warn) == 1 and warn[0].startswith("[rhythm]")


def test_no_stem_evidence_falls_back_to_the_bar_population() -> None:
    assert stems.long_note_duration(True, None, 0, 0, True, 12, None, True) == (12, [])
    assert stems.long_note_duration(True, None, 0, 1, False, WHOLE, None, True) == (12, [])


@pytest.mark.parametrize("rings_in_video, warned", [(True, 1), (False, 0)])
def test_unringed_long_notes_warn_only_where_rings_are_drawn(rings_in_video: bool, warned: int) -> None:
    """Not ringed + no stem -> fills the bar; not ringed + short stem -> half; a WARNING only if the video draws rings
    elsewhere (then a missing ring is suspicious)."""
    d, warn = stems.long_note_duration(False, "none", 0, 0, True, WHOLE, None, rings_in_video)
    assert d == WHOLE and len(warn) == warned
    d, warn = stems.long_note_duration(False, "short", 0, 0, False, WHOLE, None, rings_in_video)
    assert d == HALF and len(warn) == warned


def test_ring_and_full_stem_take_the_reading_that_completes_the_bar() -> None:
    """Ringed + full stem (or beams): the reading that completes the bar wins; if neither or both do, the stem; always
    a WARNING naming both readings."""
    d, warn = stems.long_note_duration(True, "full", 0, 0, False, WHOLE, 8, True)      # ring half completes 8 + 8
    assert d == HALF and len(warn) == 1 and "ring" in warn[0] and "stem" in warn[0]
    d, warn = stems.long_note_duration(True, "full", 1, 0, False, WHOLE, 14, True)     # stem 8th completes 14 + 2
    assert d == 2 and len(warn) == 1
    d, warn = stems.long_note_duration(True, "full", 0, 0, False, WHOLE, 5, True)      # neither: the stem
    assert d == QUARTER and len(warn) == 1
    d, warn = stems.long_note_duration(True, "full", 0, 0, True, WHOLE, None, True)    # sum unknown: the stem
    assert d == QUARTER and len(warn) == 1


# --- event marks (WP5a part 2 prep): stems and rests assigned to events by x -----------------------------------------
def _ev(x: float, ringed: bool = False, kind: str = "notes") -> SimpleNamespace:
    return SimpleNamespace(x=x, kind=kind, ringed=ringed)


def _mark_stem(x: float, short: bool = False, beams: int = 0, dots: int = 0, head: str = "note") -> stems.Stem:
    return stems.Stem(x, 0, 0, "below", short, beams, dots, head, 2 if short else stems.VALUES.get(beams), 1.0)


def _bar(*events: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(events=list(events))


def test_event_marks_reference_a() -> None:
    """Picture A through event_marks: bar 1 circled 3 no stem, bar 2 two circled 3s with short stems, bar 3 four
    plain 3s with full stems."""
    bars = [_bar(_ev(100, True)), _bar(_ev(300, True), _ev(400, True)),
            _bar(_ev(500), _ev(540), _ev(580), _ev(620))]
    marks = stems.Marks("below", [_mark_stem(300, True), _mark_stem(400, True)]
                        + [_mark_stem(x) for x in (500, 540, 580, 620)], [])
    got = stems.event_marks(bars, marks, 30.0, 16, True)
    assert [[(m.value, m.dots, m.rest) for m in bar] for bar in got] == [
        [(1, 0, False)], [(2, 0, False)] * 2, [(4, 0, False)] * 4]
    assert all(not m.warnings for bar in got for m in bar)


def test_event_marks_reference_b_in_three_four() -> None:
    """Picture B: one ringed chord per bar without stems fills the bar: whole in 4/4, dotted half in 3/4."""
    marks = stems.Marks("below", [_mark_stem(900)], [])
    for bar_len, want in ((16, (1, 0)), (12, (2, 1))):
        got = stems.event_marks([_bar(_ev(100, True)), _bar(_ev(900))], marks, 30.0, bar_len, True)
        assert (got[0][0].value, got[0][0].dots) == want


def test_event_marks_stem_values_dots_and_matching_distance() -> None:
    """A stem joins an event within STEM_EVENT_DX_S; beams and dots give the value; farther away: no stem."""
    s = 30.0
    near = layout.STEM_EVENT_DX_S * s - 1
    marks = stems.Marks("below", [_mark_stem(100 + near, beams=1, dots=1), _mark_stem(200, beams=2),
                                  _mark_stem(300, beams=3)], [])
    got = stems.event_marks([_bar(_ev(100), _ev(200), _ev(300), _ev(300 + 2 * layout.STEM_EVENT_DX_S * s + 30))],
                            marks, s, 16, False)[0]
    assert [(m.value, m.dots) for m in got[:3]] == [(8, 1), (16, 0), (32, 0)]
    assert got[3].value == 1 and len(got[3].warnings) == 1    # no stem where stems are drawn: fills the bar; not alone


def test_event_marks_rests_take_their_rest_value() -> None:
    marks = stems.Marks("below", [_mark_stem(100)], [stems.Rest(200, 0, (190, 0, 210, 30), 8, 1.0),
                                                 stems.Rest(300, 0, (290, 0, 310, 30), None, 0.4)])
    got = stems.event_marks([_bar(_ev(100), _ev(200, kind="rest"), _ev(300, kind="rest"))], marks, 30.0, 16, False)[0]
    assert [(m.value, m.rest) for m in got] == [(4, False), (8, True), (None, True)]


def test_event_marks_without_tab_stems_use_the_bar_population() -> None:
    """No TAB-style stems (side None, e.g. interstellar): ringed events by population, others unreadable."""
    got = stems.event_marks([_bar(_ev(100, True)), _bar(_ev(300, True), _ev(400))], stems.Marks(None, [], []),
                            30.0, 16, True)
    assert [[m.value for m in bar] for bar in got] == [[1], [2, None]]


# --- mark_bars (WP5a part 2): stem-defined events into the bars, RhythmMark on every event ---------------------------
def _read(s: float = 30.0) -> recognize.SystemRead:
    sy = staff.System([100.0 + i * s for i in range(6)], s, 0, 2000, [(0, 1000), (1000, 2000)], None,
                      [(0, 0), (1000, 1000), (2000, 2000)], [1, 1])
    return recognize.SystemRead(0, 0, sy, 12.0, [], [])


def _note(x: float, ringed: bool = False) -> recognize.RawEvent:
    match = SimpleNamespace(label="3", score=1.0, confident=True)
    return recognize.RawEvent(x, "notes", [recognize.RawNote(1, 3, False, False, match, ringed=ringed)])


def test_mark_bars_adds_slash_tie_and_rest_events_with_marks(caplog: pytest.LogCaptureFixture) -> None:
    read = _read()
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(100), _note(500)], [], []),
            recognize.RawBar(0, 0, 1, 1000, 2000, [_note(1100, ringed=True)], [], [])]
    marks = stems.Marks("below", [_mark_stem(100), _mark_stem(300, head="slash", beams=1),
                                  _mark_stem(400, head="muted", beams=2), _mark_stem(500, head="none"),
                                  _mark_stem(700, head="note")],
                        [stems.Rest(800, 0, (790, 0, 810, 30), 4, 1.0)])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        stems.mark_bars(read, bars, marks, 16, True)
    got = [(e.x, e.kind, e.muted, e.mark.value, e.mark.rest) for e in bars[0].events]
    assert got == [(100, "notes", False, 4, False), (300, "slash", False, 8, False), (400, "slash", True, 16, False),
                   (500, "notes", False, 4, False), (800, "rest", False, 4, True)]
    assert [(e.kind, e.mark.value) for e in bars[1].events] == [("notes", 1)]
    # a "none" head at a note event is that note's stem; a "note" head without a note event is reported
    assert any("700" in r.getMessage() and "page 1" in r.getMessage() for r in caplog.records)


def test_mark_bars_stem_only_tie_and_located_rhythm_warning(caplog: pytest.LogCaptureFixture) -> None:
    read = _read()
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(100, ringed=True), _note(500)], [], [])]
    marks = stems.Marks("below", [_mark_stem(300, head="none", beams=1), _mark_stem(500)], [])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        stems.mark_bars(read, bars, marks, 16, True)
    assert [(e.x, e.kind, e.mark.value) for e in bars[0].events] == [(100, "notes", 1), (300, "tie", 8),
                                                                      (500, "notes", 4)]
    rhythm = [r.getMessage() for r in caplog.records
              if "[rhythm]" in r.getMessage() and "bar marks" not in r.getMessage()]
    assert len(rhythm) == 1 and rhythm[0].startswith("page 1 @ 00:12.0") and "x=100" in rhythm[0]


# --- fixture_cmp rhythm comparison (WP5a gate) ------------------------------------------------------------------------
def _fx_event(kind: str, dur: int | None, frets: str = "------", **extra: object) -> dict:
    return {"kind": kind, "dur": dur, "frets": list(frets), "dots": 0, "rhythm_src": "tab_stems", **extra}


def _raw(x: float, kind: str, value: int | None, dots: int = 0, muted: bool = False) -> recognize.RawEvent:
    notes = [] if kind != "notes" else _note(x).notes
    return recognize.RawEvent(x, kind, notes, muted, None, recognize.RhythmMark(value, dots, None, kind == "rest"))


def test_fixture_rhythm_compare_exact_and_differences() -> None:
    page = {"bars": [{"events": [_fx_event("notes", 4, "---3--"), _fx_event("slash", 2, muted=True),
                                 _fx_event("tie", 2), _fx_event("rest", 8)]},
                     {"events": [_fx_event("notes", 16, "---3--", ringed=True)]}]}
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_raw(100, "notes", 4), _raw(200, "slash", 8, muted=True),
                                                _raw(300, "tie", 8), _raw(400, "rest", 2)], [], []),
            recognize.RawBar(0, 0, 1, 1000, 2000, [_raw(1100, "notes", 1)], [], [])]
    exp, got = fixture_cmp.expected_rhythm(page), fixture_cmp.got_rhythm(bars, 16)
    assert fixture_cmp.compare_rhythm(exp, got, "t=1") == []
    bars[0].events[1] = _raw(200, "slash", 8)                   # muted lost
    bars[0].events[3] = _raw(400, "rest", 4)                    # wrong rest value
    del bars[0].events[2]                                       # tie missing
    bars[1].events.append(_raw(1500, "slash", 8))               # extra slash
    problems = fixture_cmp.compare_rhythm(exp, fixture_cmp.got_rhythm(bars, 16), "t=1")
    assert len(problems) == 4 and all(p.startswith("t=1") for p in problems), problems


def test_fixture_rhythm_compare_skips_unscored_events() -> None:
    """Events without a read rhythm (rhythm_src neither tab_stems nor std_staff, dur null) or marked uncertain align
    but are not scored; std_staff events are scored since WP5c (interstellar's durations from the standard staff)."""
    page = {"bars": [{"events": [_fx_event("notes", None, "---3--"), {**_fx_event("notes", 4, "---5--"),
                                                                      "rhythm_src": None},
                                 {**_fx_event("notes", 2, "---7--"), "uncertain": "note"}]}]}
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_raw(100, "notes", None), _raw(200, "notes", 8),
                                                _raw(300, "notes", 16)], [], [])]
    assert fixture_cmp.compare_rhythm(fixture_cmp.expected_rhythm(page), fixture_cmp.got_rhythm(bars, 16),
                                      "t=1") == []
    page["bars"][0]["events"][1]["rhythm_src"] = "std_staff"
    assert len(fixture_cmp.compare_rhythm(fixture_cmp.expected_rhythm(page), fixture_cmp.got_rhythm(bars, 16),
                                          "t=1")) == 1
    # an uncertain event read as another kind in its place (dream t=105: slash-shaped head on a tie stem)
    page = {"bars": [{"events": [{**_fx_event("tie", 2), "uncertain": "slash-shaped head"}, _fx_event("rest", 8)]}]}
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_raw(100, "slash", 8), _raw(300, "rest", 2)], [], [])]
    assert fixture_cmp.compare_rhythm(fixture_cmp.expected_rhythm(page), fixture_cmp.got_rhythm(bars, 16),
                                      "t=1") == []


def test_marks_near_stem_events_are_explained(caplog: pytest.LogCaptureFixture) -> None:
    """Architect (WP5a): marks within MARK_EVENT_CLEAR_S of a slash/tie/rest event from stems.py are that event; the
    per-bar mark WARNING (recognize.warn_marks) names only the rest, after the events exist."""
    read = _read()
    s = read.system.s
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(100)], [], [300.0, 810.0, 300 - 0.6 * s])]
    marks = stems.Marks("below", [_mark_stem(100), _mark_stem(300, head="slash", beams=1)],
                        [stems.Rest(800, 0, (790, 0, 810, 30), 4, 1.0)])
    stems.mark_bars(read, bars, marks, 16, False)
    assert bars[0].unexplained == [300 - 0.6 * s]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        recognize.warn_marks(read, bars)
    got = [r.getMessage() for r in caplog.records if "marks not converted" in r.getMessage()]
    assert len(got) == 1 and "1 marks" in got[0] and f"x={300 - 0.6 * s:.0f}" in got[0]


def test_a_slash_glyph_right_of_its_stem_is_explained() -> None:
    """The slash leaves its stem's top up-right: its glyph centre lies up to ~0.66 s right of the stem (dream t=71.5,
    mishiranu 0.57 s), so the slash explains marks up to MARK_SLASH_REACH_S right of it, MARK_EVENT_CLEAR_S left."""
    read = _read()
    s = read.system.s
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [], [], [300 + 0.66 * s, 300 + 0.9 * s, 300 - 0.6 * s, 300 + 1.2 * s])]
    stems.mark_bars(read, bars, stems.Marks("below", [_mark_stem(300, head="slash", beams=1)], []), 16, False)
    assert bars[0].unexplained == [300 - 0.6 * s, 300 + 1.2 * s]


CHAUCHAU = load_fixture("chauchau") or {"video": "chauchau.mp4", "pages": []}   # absent: its tests skip


@pytest.mark.skipif(not (ROOT / CHAUCHAU["video"]).exists(), reason="chauchau video not found")
def test_clef_and_time_signature_are_not_technique_marks(caplog: pytest.LogCaptureFixture) -> None:
    """Architect (WP5a follow-up a): chauchau page 1 starts with an instrument label left of the first barline, the
    T/A/B clef and a 4/4 time signature. The clef column is the one after that barline (rule 6), and the stacked time
    signature digits at the bar start are counted at INFO, not as unexplained marks."""
    page = CHAUCHAU["pages"][0]
    mask, systems, _ = fixture_page_mask(CHAUCHAU["video"], page["frame"])
    with caplog.at_level(logging.INFO, logger="gp8tab.recognize"):
        read = recognize.read_system(mask, systems[0], 0, 0, page["t"])
    assert [round(x) for x, *_ in read.marks if x < 160] == []
    assert any("clef/time signature" in r.getMessage() for r in caplog.records)


def test_mark_pieces_close_together_count_once(caplog: pytest.LogCaptureFixture) -> None:
    """Architect (WP5a follow-up b): mark pieces within MARK_MERGE_S of each other are one mark (chauchau x 596/604)."""
    read = _read()
    s = read.system.s
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [], [], [600.0, 600 + 0.25 * s, 600 + 0.5 * s, 900.0])]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        recognize.warn_marks(read, bars)
    got = [r.getMessage() for r in caplog.records if "marks not converted" in r.getMessage()]
    assert len(got) == 1 and ": [technique] 2 marks not converted" in got[0], got


def test_mark_pieces_merge_by_the_gap_between_their_boxes(caplog: pytest.LogCaptureFixture) -> None:
    """Pieces of one mark lie 0.39 s apart centre to centre (chauchau x 596/604, 0.3 s wide): the gap between their
    boxes decides."""
    read = _read()
    s = read.system.s
    read.marks = [(596.0, 150.0, int(0.3 * s), 10), (596 + 0.39 * s, 150.0, int(0.3 * s), 10), (900.0, 150.0, 5, 10)]
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [], [], [x for x, *_ in read.marks])]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        recognize.warn_marks(read, bars)
    got = [r.getMessage() for r in caplog.records if "marks not converted" in r.getMessage()]
    assert len(got) == 1 and ": [technique] 2 marks not converted" in got[0], got


# --- WP5a fix round 1 (cr-frets W1/W2, lead, architect, qa-staff) ----------------------------------------------------
def _marks_of(bars: list[recognize.RawBar]) -> list[tuple]:
    return [(e.x, e.kind, e.mark.value, e.mark.dots, e.mark.fixed, e.mark.confidence) for b in bars for e in b.events]


def test_rhythm_mark_confidence_and_fixed() -> None:
    """Architect: confidence = the stem's/rest's measured confidence; fixed = the value comes from the long-note
    rules."""
    read = _read()
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(100), _note(500, ringed=True)], [], [])]
    stem = _mark_stem(100)
    stem.confidence = 0.7
    stems.mark_bars(read, bars, stems.Marks("below", [stem], [stems.Rest(800, 0, (790, 0, 810, 30), 8, 0.6)]), 16,
                    True)
    assert _marks_of(bars) == [(100, "notes", 4, 0, False, 0.7), (500, "notes", 1, 0, True, 1.0),
                               (800, "rest", 8, 0, False, 0.6)]


def test_four_beams_and_shared_stems_warn(caplog: pytest.LogCaptureFixture) -> None:
    """Lead: >= 4 beams -> value None + located [rhythm] WARNING; one stem per event (the farther event gets None +
    WARNING); a second stem within reach of a note is named in a WARNING."""
    read = _read()
    s = read.system.s
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(100), _note(100 + 0.3 * s), _note(500), _note(800)], [], [])]
    marks = stems.Marks("below", [_mark_stem(100 + 0.05 * s), _mark_stem(500, beams=4), _mark_stem(800),
                                  _mark_stem(800 + 0.3 * s, beams=1)], [])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        stems.mark_bars(read, bars, marks, 16, False)
    assert [e.mark.value for e in bars[0].events] == [4, None, None, 4]
    text = [r.getMessage() for r in caplog.records if "[rhythm]" in r.getMessage()]
    assert any(f"x={100 + 0.3 * s:.0f}" in t and "stem" in t for t in text)          # the farther event
    assert any("x=500" in t and "4 beams" in t for t in text)
    assert any("x=800" in t and f"{800 + 0.3 * s:.0f}" in t for t in text)           # second stem named


def test_a_stem_under_a_fret_glyph_never_becomes_a_slash(caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets W2: a parenthesised or ringed note's stem can read as a muted head; with a note glyph right above the
    stem top it is that note's stem: no slash event, the 'stem with a note head' WARNING instead."""
    read = _read()
    s = read.system.s
    match = glyphs.Match("3", 0.95, "8", 0.4)
    read.glyphs = [recognize.FretGlyph(0, 0, 2, 290, 150, 20, 25, np.ones((25, 20), np.uint8), match)]
    stem = stems.Stem(300, 175 + int(0.2 * s), 400, "below", False, 0, 0, "muted", 4, 1.0)
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(700)], [], [])]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        stems.mark_bars(read, bars, stems.Marks("below", [stem, _mark_stem(700)], []), 16, False)
    assert [e.kind for e in bars[0].events] == ["notes"]
    assert any("note head" in r.getMessage() and "x=300" in r.getMessage() for r in caplog.records)


def test_bar_whose_marks_do_not_fill_the_meter_warns_once_from_the_resolver(caplog: pytest.LogCaptureFixture) -> None:
    """Lead (WP5b): a bar whose marks do not sum to the meter carries exactly one located [rhythm] WARNING, from the
    rhythm resolver (WP5a's own per-bar check is replaced by it); a bar without readable marks is spacing mode."""
    read = _read()
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_note(100), _note(500)], [], [])]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        stems.mark_bars(read, bars, stems.Marks("below", [_mark_stem(100), _mark_stem(500, short=True)], []), 16,
                        False)
        assert not [r for r in caplog.records if "[rhythm]" in r.getMessage()]
        rhythm.to_bars(bars[0], (4, 4), None, 1, "page 1 @ 00:12.0")
    text = [r.getMessage() for r in caplog.records if "[rhythm]" in r.getMessage()]
    assert len(text) == 1 and text[0].startswith("[rhythm] Bar 1 (page 1 @ 00:12.0)") and "12/16" in text[0]


SUMMER_VIDEO = "Summer time [サマータイム].mp4"


@pytest.mark.skipif(not (ROOT / SUMMER_VIDEO).exists(), reason="summer video not found")
def test_rest_takes_its_augmentation_dot() -> None:
    """qa-staff: summer scan page 54 (frame 4891) bar 2: a half rest with an oval dot 0.65 s to its right, 0.23 s
    above its centre (0.37 x 0.26 s) is a dotted half rest."""
    mask, systems, _ = fixture_page_mask(SUMMER_VIDEO, 4891)
    marks = stems.read_marks(mask, systems[0], stems.Style("below", 2.52, True))
    assert [(round(r.x), r.value, r.dots) for r in marks.rests] == [(1240, 2, 1)]


@pytest.mark.skipif(not (ROOT / SUMMER_VIDEO).exists(), reason="summer video not found")
def test_unconfident_rest_type_disagreeing_with_the_shape_warns(monkeypatch: pytest.MonkeyPatch,
                                                                caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets W1: a rest the references do not know confidently, whose label differs from the shape rule, gets a
    located [rhythm] WARNING naming both readings (summer t=21: two rests)."""
    page = next(p for p in json.loads((FIXTURES / "summer.json").read_text(encoding="utf-8"))["pages"]
                if p["t"] == 21.0)
    mask, systems, _ = fixture_page_mask(SUMMER_VIDEO, page["frame"])
    monkeypatch.setattr(stems.glyphs, "match", lambda crop, group: glyphs.Match("16", 0.5, "8", 0.45))
    marks = stems.read_marks(mask, systems[0], stems.Style("below", 2.52, True))
    assert marks.rests and all(r.doubt and "references say 16" in r.doubt for r in marks.rests)
    bars = [recognize.RawBar(0, 0, 0, a, b, [], [], []) for a, b in systems[0].bars]
    read = recognize.SystemRead(0, 0, systems[0], 21.0, [], [])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        stems.mark_bars(read, bars, marks, 16, False)
    assert sum("references say 16" in r.getMessage() for r in caplog.records) == len(marks.rests)


# --- rule 13 (architect): a tie/slur arc on a string line is not a fret ----------------------------------------------
ARC_LABELS = [str(d) for d in range(10)] + ["X", "(", ")"]


@pytest.mark.parametrize("s", [20.0, 35.0])
def test_no_digit_is_taken_for_a_tie_arc(s: float) -> None:
    """Every real fret crop of 0-9, X, ( and ) (tools/glyph_sources, all videos), scaled to s, sitting on a string
    line, fails rule 13 (stroke test disabled: the shape tests alone must keep every digit)."""
    checked = 0
    for label in ARC_LABELS:
        for path in sorted((ROOT / "tools" / "glyph_sources").glob(f"*/fret/{label}/*.png"))[::5]:
            crop = (glyphs.read_png(path) > 0).astype(np.uint8)
            k = 0.85 * s / crop.shape[0]
            crop = (cv2.resize(crop * 255, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)
            line = crop.shape[0] // 2
            crop[line:line + max(1, round(0.05 * s))] = 1           # the string line through the digit
            assert not recognize.tie_arc(crop, 0, line, s, np.inf), (label, path.name)
            checked += 1
    assert checked >= 100


@pytest.mark.skipif(not (ROOT / CHAUCHAU["video"]).exists(), reason="chauchau video not found")
def test_tie_arc_after_a_note_is_no_phantom_fret(caplog: pytest.LogCaptureFixture) -> None:
    """chauchau p29 (frame 7190): the tie arc leaving the string-2 '0' (x 734) read as an uncertain '4' at x 751 is a
    tie arc (rule 13): no phantom note, the '0' keeps its stem (8th), the stem at 786 stays a stem-only tie."""
    mask, systems, _ = fixture_page_mask(CHAUCHAU["video"], 7190)
    sy = systems[0]
    read = recognize.read_system(mask, sy, 28, 0, 235.8)
    arc = next(g for g in read.glyphs if 745 <= g.x <= 760 and g.line == 1)
    assert recognize.tie_arc(arc.crop, arc.y, sy.string_y[1], sy.s, recognize.stroke_width(read.glyphs))
    with caplog.at_level(logging.WARNING, logger="gp8tab.recognize"):
        bars = recognize.finalize(read, defer_marks=True)
    assert any("[technique] tie/slur arc not converted" in r.getMessage() and "string 2, x=761" in r.getMessage()
               for r in caplog.records)
    stems.mark_bars(read, bars, stems.read_marks(mask, sy, stems.Style("below", 2.5, True)), 16, True)
    near = [(round(e.x), e.kind, e.mark.value) for b in bars for e in b.events if 700 <= e.x <= 800]
    assert near == [(740, "notes", 8), (786, "tie", 8)], near


@pytest.mark.parametrize("s", [20.0, 35.0])
@pytest.mark.parametrize("font", [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_PLAIN])
def test_no_thin_rendered_digit_is_taken_for_a_tie_arc(s: float, font: int) -> None:
    """Architect (rule 13 revised): thin single-stroke digits (a thin '7', a footed '1' in the serif font, '2'), X and
    parentheses on a string line are never arcs; only the shape tests count (stroke test disabled)."""
    for label in ARC_LABELS:
        img = np.zeros((int(2 * s), int(2 * s)), np.uint8)
        scale = cv2.getFontScaleFromHeight(font, int(0.85 * s), 1)
        (w, h), _ = cv2.getTextSize(label, font, scale, 1)
        cv2.putText(img, label, (int(0.5 * s), int(0.5 * s) + h), font, scale, 255, 1)
        ys, xs = np.nonzero(img)
        crop = (img[ys.min():ys.max() + 1, xs.min():xs.max() + 1] > 0).astype(np.uint8)
        line = crop.shape[0] // 2
        crop[line] = 1
        assert not recognize.tie_arc(crop, 0, line, s, np.inf), (label, font)


def _weak(crop: np.ndarray, line: int, x: int, label: str = "4") -> recognize.FretGlyph:
    """A candidate on string line 1 of `_arc_read` with an uncertain match."""
    return recognize.FretGlyph(0, 0, 1, x, 0, crop.shape[1], crop.shape[0], crop, glyphs.Match(label, 0.55, "A", 0.5))


def _arc_read(s: float, glyph_list: list[recognize.FretGlyph], stem_xs: list[float]) -> recognize.SystemRead:
    sy = staff.System([0.0] + [i * s for i in range(1, 6)], s, 0, 2000, [(0, 2000)], None, [], [1])
    return recognize.SystemRead(0, 0, sy, 0.0, glyph_list, [], stem_xs)


def _digit_variants(s: float) -> list[tuple[str, np.ndarray]]:
    out = []
    for label in ARC_LABELS:
        for path in sorted((ROOT / "tools" / "glyph_sources").glob(f"*/fret/{label}/*.png")):
            crop = (glyphs.read_png(path) > 0).astype(np.uint8)
            k = 0.85 * s / crop.shape[0]
            out.append((f"{label}:{path.name}", (cv2.resize(crop * 255, None, fx=k, fy=k,
                                                            interpolation=cv2.INTER_AREA) > 127).astype(np.uint8)))
    for spec in [v if isinstance(v, str) else v[0] for v in render_glyphs.FONTS.values()]:
        font = render_glyphs._font(spec, render_glyphs._size_for_cap(spec, round(0.85 * s)))
        for label in "0123456789X":
            crop = render_glyphs.tight(render_glyphs.render(label, font) >= 128)
            out.append((f"{label}:{spec}", crop.astype(np.uint8)))
    return out


@pytest.mark.parametrize("s", [20.0, 28.0, 35.0])
def test_no_digit_is_removed_as_a_tie_arc_in_context(s: float) -> None:
    """Lead (W3): every real crop and every font digit, with and without its string line, plain and 2x2-eroded
    (a faint digit), isolated or next to a confident digit with a stem under each, is never removed as an arc."""
    sure = glyphs.Match("3", 0.95, "8", 0.4)
    removed = []
    for name, crop in _digit_variants(s):
        for with_line in (True, False):
            for erode in (False, True):
                c = crop.copy()
                line = c.shape[0] // 2
                if with_line:
                    c[line:line + max(1, round(0.05 * s))] = 1
                if erode and min(c.shape) > 6:
                    c = cv2.erode(c, np.ones((2, 2), np.uint8))
                y = int(s) - line
                cand = _weak(c, line, 600)
                cand.y = y
                alone = _arc_read(s, [cand], [600 + c.shape[1] / 2])
                left = recognize.FretGlyph(0, 0, 1, 600 - int(0.9 * s), y, c.shape[1], c.shape[0], c, sure)
                pair = _arc_read(s, [left, cand], [left.cx, cand.cx])
                if recognize.tie_arcs(alone, np.inf) or recognize.tie_arcs(pair, np.inf):
                    removed.append((name, with_line, erode))
    assert removed == []


def test_an_arc_needs_a_note_beside_it_and_no_stem_under_it() -> None:
    """Lead (W3): the arc shape alone removes nothing: it must leave a confident fret on its line (within
    ARC_NOTE_GAP_S) and have no stem within STEM_EVENT_DX_S of its centre."""
    s = 20.0
    arc = np.zeros((10, 18), np.uint8)
    cv2.ellipse(arc, (9, 9), (8, 8), 0, 180, 360, 1, 2)
    digit = np.zeros((17, 12), np.uint8)
    cv2.ellipse(digit, (6, 8), (5, 7), 0, 0, 360, 1, 2)
    y = int(s) - 9
    note = recognize.FretGlyph(0, 0, 1, 500, int(s) - 8, 12, 17, digit, glyphs.Match("0", 0.97, "9", 0.6))
    cand = _weak(arc, 9, 516)
    cand.y = y
    assert recognize.tie_arcs(_arc_read(s, [note, cand], [506.0]), np.inf) == [cand]
    assert recognize.tie_arcs(_arc_read(s, [cand], []), np.inf) == []                          # no note beside it
    assert recognize.tie_arcs(_arc_read(s, [note, cand], [506.0, cand.cx]), np.inf) == []      # a stem under it
    far = _weak(arc, 9, 500 + 12 + int(0.6 * s))
    far.y = y
    assert recognize.tie_arcs(_arc_read(s, [note, far], [506.0]), np.inf) == []               # too far from the note


@pytest.mark.skipif(not (ROOT / CHAUCHAU["video"]).exists(), reason="chauchau video not found")
def test_no_cluster_warning_points_at_a_removed_arc(caplog: pytest.LogCaptureFixture) -> None:
    """qa-staff/lead: the uncertain-cluster WARNING never names a crop that rule 13 removes (no note exists there)."""
    mask, systems, _ = fixture_page_mask(CHAUCHAU["video"], 7190)
    read = recognize.read_system(mask, systems[0], 28, 0, 235.8)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        recognize.consensus([read])
        recognize.finalize(read, defer_marks=True)
    assert any("tie/slur arc not converted" in r.getMessage() for r in caplog.records)
    assert not [r.getMessage() for r in caplog.records if "cluster" in r.getMessage() and "x=761" in r.getMessage()]


def test_fixture_rhythm_compare_reports_mismatches_in_uncertain_bars_too() -> None:
    """cr-rhythm M6 / lead: a bar-level 'uncertain' note does not hide duration differences."""
    page = {"bars": [{"uncertain": "about a bracket", "events": [_fx_event("notes", 4, "---3--")]}]}
    bars = [recognize.RawBar(0, 0, 0, 0, 1000, [_raw(100, "notes", 2)], [], [])]
    exp, got = fixture_cmp.expected_rhythm(page), fixture_cmp.got_rhythm(bars, 16)
    assert len(fixture_cmp.compare_rhythm(exp, got, "t")) == 1

# --- WP5b round 2: hollow slash heads (qa-staff M1, ADR 0004 §4) ----------------------------------------------
def _hollow(img: np.ndarray, x: int, upper: int) -> None:
    """A hollow slash head as in mishiranu p39 (scaled to S): a parallelogram outline 1.3 s tall crossing lines
    `upper` and `upper` + 1, edges 0.95 s, stroke 0.25 s; lower-left corner at x."""
    y0, y1 = LINES[upper] - 3, LINES[upper + 1] + 3
    pts = np.array([[x, y1], [x + 19, y1], [x + 35, y0], [x + 16, y0]], np.int32)
    cv2.polylines(img, [pts], True, 255, 5)


def test_hollow_slash_without_stem_is_a_whole_strum(caplog: pytest.LogCaptureFixture) -> None:
    """mishiranu p39: a hollow slash head with no stem, alone in its bar after a chord -> a slash event that fills
    the bar (D2 copies the chord), not an empty bar."""
    img = _canvas()
    _hollow(img, 500, 2)
    marks = stems.read_marks(img > 0, _system(), stems.Style("below", 2.5, False))
    assert len(marks.hollow) == 1 and abs((marks.hollow[0][0] + marks.hollow[0][2]) / 2 - 517) <= 8
    read = recognize.SystemRead(0, 0, _system(), 12.0, [], [(513.0, 100.0, 26, 20)])
    bars = [recognize.RawBar(0, 0, 0, 450, 860, [], [], [513.0])]
    stems.mark_bars(read, bars, marks, 16, False)
    assert [(e.kind, e.mark.value) for e in bars[0].events] == [("slash", 1)] and bars[0].unexplained == []


def test_hollow_slash_on_a_stem_is_a_half(caplog: pytest.LogCaptureFixture) -> None:
    img = _canvas()
    _hollow(img, 500, 2)
    _stem(img, 502, LINES[3] + 10)                                      # just under the lower-left corner
    marks = stems.read_marks(img > 0, _system(), stems.Style("below", 2.5, False))
    read = recognize.SystemRead(0, 0, _system(), 12.0, [], [])
    bars = [recognize.RawBar(0, 0, 0, 450, 860, [], [], [])]
    stems.mark_bars(read, bars, marks, 16, False)
    assert [(e.kind, e.mark.value) for e in bars[0].events] == [("slash", 2)]



def test_one_slash_event_per_hollow_head(caplog: pytest.LogCaptureFixture) -> None:
    """Lead (round 3): a hollow head seen twice (its counter split) or next to a stem-made slash gives one event."""
    read = recognize.SystemRead(0, 0, _system(), 12.0, [], [])
    hollow = [(507.0, 122.0, 528, 98), (509.0, 121.0, 529, 99)]
    marks = stems.Marks("below", [_mark_stem(700, head="slash")], [], hollow=hollow + [(690.0, 122.0, 712, 98)])
    bars = [recognize.RawBar(0, 0, 0, 450, 860, [], [], [])]
    stems.mark_bars(read, bars, marks, 16, False)
    assert [round(e.x) for e in bars[0].events if e.kind == "slash"] == [518, 700]


def test_event_marks_take_each_bars_own_length() -> None:
    """Architect (WP7 minor): the ring rules use the bar's actual meter. A ringed note alone in a 3/4 bar is a dotted
    half, in a 12/8 bar a dotted whole, while a 4/4 bar beside them keeps a whole note."""
    marks = stems.Marks(None, [], [])
    got = stems.event_marks([_bar(_ev(100, True)), _bar(_ev(900, True)), _bar(_ev(1700, True))], marks, 30.0,
                            [12, 24, 16], True)
    assert [(bar[0].value, bar[0].dots) for bar in got] == [(2, 1), (1, 1), (1, 0)]


@pytest.mark.parametrize("size_s, dots", [(0.14, 1), (0.33, 1), (0.6, 0)])
def test_dot_beside_a_stem_tip(size_s: float, dots: int) -> None:
    """P2-4 (marlboro, light ink on a glow, upscaled x1.875): its augmentation dots measure 0.31-0.34 s (10-11 px at
    s 32): a filled disc up to DOT_DISC_MAX_S is a dot; summer's 0.14 s. A blob of half a staff space is no dot."""
    s, x, tip = 32.0, 100, 200
    marks = np.zeros((300, 200), bool)
    marks[140:tip + 1, x - 2:x + 3] = True                                   # the stem, 5 px wide
    d = int(round(size_s * s))
    cv2.circle(marks.view(np.uint8), (x + 14, tip - d // 2), d // 2, 1, -1)
    assert stems._dots(marks, x, 5, tip, s) == dots


MARLBORO_VIDEO = ROOT / "sample_data" / "tuki. - マルボロ.mp4"


@pytest.mark.skipif(not MARLBORO_VIDEO.exists(), reason="marlboro video not found")
def test_short_stem_without_a_fret_above_is_a_stem_only_tie() -> None:
    """marlboro bar 25 (view 8, frames 4378-4498, qa-glyph's fixture): after the tied 3/1/1/3 column a short stem
    stands under an empty column - a stem-only tie of a half note, not a note head without a fret."""
    from gp8tab import ink, staff, video
    cap = cv2.VideoCapture(str(MARLBORO_VIDEO))
    frames = []
    try:
        for n in (4378, 4438, 4498):
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, frame = cap.read()
            assert ok
            frames.append(video._work(frame, 1.875))
    finally:
        cap.release()
    sy = staff.find_systems(frames[1], "light")[0]
    mask = np.logical_and.reduce([ink.ink_mask(f, "light", sy.s) for f in frames])
    got = {round(st.x): (st.short, st.head, st.value) for st in stems.read_marks(mask, sy).stems if 1600 < st.x < 2000}
    assert got.get(1944) == (True, "none", 2), got


def test_large_blob_is_a_dot_only_as_a_filled_disc_beside_thick_stems() -> None:
    """Above DOT_SIZE_S (0.3 s) a blob is a dot only as a filled disc and only where the system's stems are thick
    (DOT_STEM_W x their median width: marlboro's 5-px stems and 10-11-px glowing dots). Thin-stem videos (summer,
    chauchau: 1-3 px) keep the 0.3 s limit exactly (cr-p2: chauchau bars 16/56 hold such blobs); an L-shaped piece of
    a beam or flag is no dot anywhere."""
    s, x, tip = 21.0, 100, 200
    disc = np.zeros((300, 200), bool)
    disc[150:tip + 1, x - 1:x + 1] = True
    cv2.circle(disc.view(np.uint8), (x + 9, tip - 4), 3, 1, -1)               # a 7-px disc = 0.33 s
    assert stems._dots(disc, x, 2, tip, s, stem_w=2) == 0                      # thin stems: no
    assert stems._dots(disc, x, 2, tip, s, stem_w=3.5) == 1                    # thick stems (7.5 px allowed): yes
    marks = np.zeros((300, 200), bool)
    marks[150:tip + 1, x - 1:x + 1] = True
    marks[tip - 7:tip, x + 4:x + 6] = True                                    # an L: 7 px tall, 7 px wide ...
    marks[tip - 2:tip, x + 4:x + 11] = True                                   # ... filling 0.43 of its box
    assert stems._dots(marks, x, 2, tip, s, stem_w=3.5) == 0


def test_no_stem_whole_beside_other_events_is_low_confidence() -> None:
    """Lead (F-P24c, marlboro bar 25/58): 'no stem = whole' contradicts a bar holding other marked events, so that
    reading is a low-confidence mark the resolver may correct (its WARNING stays); alone in its bar it is fixed."""
    s = 30.0
    marks = stems.Marks("below", [_mark_stem(100, beams=1)], [])
    got = stems.event_marks([_bar(_ev(100), _ev(400)), _bar(_ev(900))], marks, s, 16, False)
    crowded, alone = got[0][1], got[1][0]
    assert crowded.value == 1 and crowded.confidence < 1.0 and not crowded.fixed and crowded.warnings
    assert alone.value == 1 and alone.confidence == 1.0 and alone.fixed


def test_stem_width_is_its_median_row_width() -> None:
    """F-P24d (marlboro bar 47): a 5-px stem whose flag start widens its box to 11 px (> STEM_MAX_W_S) is still a
    stem - its width is the median width of its rows; a 12-px wide bar of ink is not."""
    s = 32.0
    ys = [100 + s * k for k in range(6)]
    sy = staff.System(ys, s, 0, 1000, [(0, 1000)], None, [], [1])
    mask = np.zeros((400, 1000), bool)
    for y in ys:
        mask[int(y), :] = True
    for x in (200, 400, 600):                                  # three plain 5-px stems from 0.6 s to 2.5 s below
        mask[280:340, x:x + 5] = True
    mask[280:340, 800:805] = True                              # the flagged one: its flag start widens the box
    mask[318:340, 805:811] = True
    mask[280:340, 900:912] = True                              # a 12-px wide vertical bar: no stem
    xs = sorted(round(st.x) for st in stems.read_marks(mask, sy).stems)
    assert 802 in xs and all(abs(x - 905) > 3 for x in xs), xs


def test_dot_beside_a_stem_widened_by_its_beam() -> None:
    """Bar 49 (marlboro view 16): a 5-px stem whose beam start widens its box keeps its 11-px dot (a dotted 8th):
    the dot allowance uses the stem's own (median row) width, not the core columns' narrower span."""
    s = 32.0
    ys = [100 + s * k for k in range(6)]
    sy = staff.System(ys, s, 0, 1000, [(0, 1000)], None, [], [1])
    mask = np.zeros((400, 1000), bool)
    for y in ys:
        mask[int(y), :] = True
    for x in (200, 400, 600):
        mask[280:340, x:x + 5] = True
    mask[280:340, 800:805] = True                              # the dotted chord's stem ...
    mask[322:340, 805:809] = True                              # ... its beam start widens the box
    cv2.circle(mask.view(np.uint8), (816, 330), 5, 1, -1)      # an 11-px dot 14 px right of the stem centre
    got = {round(st.x): st.dots for st in stems.read_marks(mask, sy).stems}
    assert [d for x, d in got.items() if 798 <= x <= 808] == [1], got


# --- WP7: strum / arpeggio arrow drawn inside the TAB staff (chauchau bar 120) ----------------------------------------


def _arrow_staff(head: str | None, x: int = 300, out: int = 8, stem_below: bool = False) -> tuple[np.ndarray,
                                                                                                    staff.System]:
    """A 6-line TAB (s = 20) with a 4-px vertical line at x from `out` px above the top line to 12 px below the
    bottom one, a triangle head (14 px wide, 15 px tall) at its top / bottom end or none, a barline at 200, and
    optionally a stem hanging from the 3rd string far below the staff (as TAB stems do) at x + 60."""
    s, ys = 20, [100 + 20 * k for k in range(6)]
    mask = np.zeros((330, 700), np.uint8)
    for y in ys:
        mask[y:y + 2, 50:650] = 1
    mask[ys[0]:ys[-1] + 2, 200:203] = 1                              # barline: exactly top to bottom
    a, b = ys[0] - out, ys[-1] + 12
    mask[a:b, x - 2:x + 2] = 1
    if head is not None:
        tip = a if head == "top" else b
        step = 1 if head == "top" else -1
        for r in range(15):
            half = 1 + r * 6 // 14
            mask[tip + step * r, x - half:x + half + 1] = 1
    if stem_below:
        mask[ys[2]:ys[-1] + 60, x + 60:x + 63] = 1
    sy = staff.System([float(y) + 0.5 for y in ys], float(s), 50, 650, [(50, 200), (203, 650)], None,
                      [(48, 50), (200, 203), (650, 652)], [1, 1])
    return mask.astype(bool), sy


def _arrow_events(xs: list[float], strings: int = 5) -> tuple[list, list]:
    events = [recognize.RawEvent(x, "notes", [recognize.RawNote(k, 0, False, False, None) for k in range(strings)])
              for x in xs]
    return events, [SimpleNamespace(events=events)]


def _arrow_read(sy: staff.System) -> SimpleNamespace:
    return SimpleNamespace(system=sy, at=lambda x, line=None: f"x={x:.0f}")


@pytest.mark.parametrize("head, brush", [("top", "down"), ("bottom", "up")])
def test_a_strum_arrow_in_the_staff_sets_the_brush_of_the_chord_right_of_it(head: str, brush: str) -> None:
    """WP7: head at the top (towards the high strings) = Brush Down, as GP8 stores chauchau bar 120; head at the bottom
    = Up (convention; no real sample). Only the chord just right of the arrow gets it, not the barline or the stem."""
    mask, sy = _arrow_staff(head, stem_below=True)
    events, bars = _arrow_events([316.0, 360.0, 420.0])
    stems.strum_arrows(_arrow_read(sy), bars, mask)
    assert [e.brush for e in events] == [brush, None, None]


def test_lines_that_are_no_arrow_are_not_converted_and_a_headless_one_is_warned(caplog) -> None:
    """WP7 guards: a barline, a stem hanging far below the staff and a short stroke give nothing and no WARNING; a
    line across the staff without a head is a [note] WARNING (not converted), as is an arrow with no chord of
    >= 2 notes right of it."""
    mask, sy = _arrow_staff(None, stem_below=True)
    events, bars = _arrow_events([316.0])
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.strum_arrows(_arrow_read(sy), bars, mask)
    warned = [r.getMessage() for r in caplog.records]
    assert events[0].brush is None
    assert len(warned) == 1 and warned[0].startswith("x=300: [note] vertical line across the staff"), warned
    short = np.zeros_like(mask)
    short[:, :] = mask[:, :]
    short[:, 298:303] = False
    short[125:160, 299:302] = True                                   # a '1'-high stroke between two strings
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.strum_arrows(_arrow_read(sy), bars, short)
    assert events[0].brush is None and not caplog.records
    mask, sy = _arrow_staff("top")
    events, bars = _arrow_events([316.0], strings=1)                 # a single note is no strummed chord
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.strum_arrows(_arrow_read(sy), bars, mask)
    assert events[0].brush is None
    assert any("strum arrow ('down') with no chord right of it" in r.getMessage() for r in caplog.records)


def test_a_line_starting_far_above_the_staff_is_no_arrow() -> None:
    """WP7: a stem above the staff longer than ARROW_OUT_S (and cut by the band) is not read as an arrow."""
    mask, sy = _arrow_staff("top", out=40)
    events, bars = _arrow_events([316.0])
    stems.strum_arrows(_arrow_read(sy), bars, mask)
    assert events[0].brush is None


def test_an_arrow_head_wholly_above_the_staff_is_read() -> None:
    """Marlboro: the head sits above the top line, its tip 1.3 s above it (more than the old 1.2 s gate)."""
    mask, sy = _arrow_staff("top", out=26)
    events, bars = _arrow_events([316.0])
    stems.strum_arrows(_arrow_read(sy), bars, mask)
    assert events[0].brush == "down"


def test_an_arrow_head_on_a_thick_string_line_is_read() -> None:
    """Marlboro (s = 32): string lines 5 px thick (ys on the centre row), the head overlaps the top line and the tail
    ends below the bottom line; the line's outer rows are 2 px from ys, beyond the old literal 1.5 px skip."""
    s, ys = 32, [100 + 32 * k for k in range(6)]
    mask = np.zeros((420, 700), np.uint8)
    for y in ys:
        mask[y - 2:y + 3, 50:650] = 1
    x, a, b = 300, ys[0] - 10, ys[-1] + 13
    mask[a:b, x - 3:x + 3] = 1
    for r in range(27):
        half = 3 + r * 7 // 26
        mask[a + r, x - half:x + half + 1] = 1
    sy = staff.System([float(y) for y in ys], float(s), 50, 650, [(50, 200), (203, 650)], None,
                      [(48, 50), (200, 203), (650, 652)], [1, 1])
    events, bars = _arrow_events([330.0])
    stems.strum_arrows(_arrow_read(sy), bars, mask.astype(bool))
    assert events[0].brush == "down"


def test_a_wavy_arpeggio_line_is_warned_and_not_a_brush(caplog) -> None:
    """I See The Light: a zigzag line (runs 0.36 s wide) with an arrowhead is an arpeggio line, not a straight strum
    arrow: a [note] WARNING, no Brush."""
    mask, sy = _arrow_staff("top")
    a, b = 100 - 8, 200 + 12
    mask[a + 15:b, 290:312] = False
    for i, r in enumerate(range(a + 15, b)):
        off = (0, 2, 4, 2)[i % 4]
        mask[r, 294 + off:301 + off] = True
    events, bars = _arrow_events([316.0])
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.strum_arrows(_arrow_read(sy), bars, mask)
    assert events[0].brush is None
    assert [r.getMessage() for r in caplog.records] == ["x=300: [note] wavy line across the staff (arpeggio arrow?) "
                                                         "not converted"]


# --- WP8: hairpins under the TAB (chauchau bars 16/40/56) ------------------------------------------------------------


def _hairpin_staff(shape: str) -> tuple[np.ndarray, staff.System]:
    """A 6-line TAB (s = 20, bottom line y = 200) with one mark 3 s under it between x 300 and 690: a crescendo
    (lines meeting at the left, 30 px open at the right), a decrescendo, the continued part of a crescendo (14 px
    open at the left, 30 at the right), a beam (a straight 6-px bar), a slur (a curved
    arc) or an accent ('>' 20 px long)."""
    s, ys = 20, [100 + 20 * k for k in range(6)]
    mask = np.zeros((330, 800), np.uint8)
    for y in ys:
        mask[y:y + 2, 50:750] = 1
    mid = 275
    if shape in ("crescendo", "decrescendo"):
        a, b = ((300, mid), (690, mid)) if shape == "crescendo" else ((690, mid), (300, mid))
        far = b[0]
        cv2.line(mask, a, (far, mid - 15), 1, 2)
        cv2.line(mask, a, (far, mid + 15), 1, 2)
    elif shape == "continued":
        cv2.line(mask, (300, mid - 7), (690, mid - 15), 1, 2)
        cv2.line(mask, (300, mid + 7), (690, mid + 15), 1, 2)
    elif shape == "beam":
        mask[mid - 3:mid + 3, 300:690] = 1
    elif shape == "slur":
        cv2.ellipse(mask, (495, mid + 12), (195, 24), 0, 180, 360, 1, 2)
    elif shape == "accent":
        cv2.line(mask, (480, mid - 8), (500, mid), 1, 2)
        cv2.line(mask, (480, mid + 8), (500, mid), 1, 2)
    sy = staff.System([float(y) + 0.5 for y in ys], float(s), 50, 750, [(50, 750)], None, [(48, 50), (750, 752)], [1])
    return mask.astype(bool), sy


@pytest.mark.parametrize("shape, kind", [("crescendo", "Crescendo"), ("decrescendo", "Decrescendo")])
def test_a_hairpin_under_the_tab_marks_every_event_in_its_extent(shape: str, kind: str) -> None:
    """WP8: every event within the hairpin's x extent (+- HAIRPIN_PAD_S) gets it, as GP8 marks every beat under it
    (chauchau bar 16, its opening rest included); closed at the left = Crescendo, at the right = Decrescendo (no
    real decrescendo sample)."""
    mask, sy = _hairpin_staff(shape)
    events, bars = _arrow_events([250.0, 295.0, 500.0, 698.0, 740.0])
    stems.read_hairpins(_arrow_read(sy), bars, mask)
    assert [e.hairpin for e in events] == [None, kind, kind, kind, None]


@pytest.mark.parametrize("shape", ["beam", "slur", "accent"])
def test_beams_slurs_and_accents_are_no_hairpins(shape: str, caplog) -> None:
    """WP8 guards: a straight bar does not open, a slur curves, an accent is short - none is a hairpin, silently."""
    mask, sy = _hairpin_staff(shape)
    events, bars = _arrow_events([500.0])
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.read_hairpins(_arrow_read(sy), bars, mask)
    assert events[0].hairpin is None and not caplog.records


def test_a_hairpin_part_open_at_both_ends_is_warned_not_dropped_silently(caplog) -> None:
    """cr-final m3: the half of a hairpin continued on the next system meets at neither end; it is not converted
    (as before) but is a [note] WARNING, so 'Notes to check' lists it."""
    mask, sy = _hairpin_staff("continued")
    events, bars = _arrow_events([500.0])
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.read_hairpins(_arrow_read(sy), bars, mask)
    assert events[0].hairpin is None
    assert any("[note] hairpin part open at both ends" in r.getMessage() for r in caplog.records), caplog.text


def test_a_hairpin_with_nothing_over_it_is_warned(caplog) -> None:
    mask, sy = _hairpin_staff("crescendo")
    events, bars = _arrow_events([100.0])
    with caplog.at_level(logging.WARNING, logger="gp8tab.stems"):
        stems.read_hairpins(_arrow_read(sy), bars, mask)
    assert events[0].hairpin is None
    assert any("[note] crescendo hairpin with no note or rest over it" in r.getMessage() for r in caplog.records)



# --- WP8: slide into a note (chauchau: '/' before the fret) ----------------------------------------------------------


def _slide_case(stroke: str, notes_x: list[float]) -> tuple[SimpleNamespace, SimpleNamespace, np.ndarray]:
    """A 6-line TAB (s = 20, lines y 100-200) with a 17 x 17 px stroke centred at (320, 180) on the 5th line - rising
    '/', falling '\\' or a curved arc piece - recorded as one unexplained mark, and notes on GP string 1 (that line)
    at `notes_x`."""
    s, ys = 20, [100 + 20 * k for k in range(6)]
    mask = np.zeros((330, 700), np.uint8)
    for y in ys:
        mask[y:y + 2, 50:650] = 1
    if stroke == "rising":
        cv2.line(mask, (312, 188), (328, 172), 1, 3)
    elif stroke == "falling":
        cv2.line(mask, (312, 172), (328, 188), 1, 3)
    else:
        cv2.ellipse(mask, (320, 188), (9, 14), 0, 180, 360, 1, 3)
    sy = staff.System([float(y) + 0.5 for y in ys], float(s), 50, 650, [(50, 650)], None, [(48, 50), (650, 652)], [1])
    events = [recognize.RawEvent(x, "notes", [recognize.RawNote(1, 5, False, False, None)]) for x in notes_x]
    bar = SimpleNamespace(events=events, unexplained=[320.0])
    read = SimpleNamespace(system=sy, at=lambda x, line=None: f"x={x:.0f}", marks=[(320.0, 180.0, 17, 17)])
    return read, bar, mask.astype(bool)


@pytest.mark.parametrize("stroke, flags", [("rising", 16), ("falling", 32)])
def test_a_slide_stroke_before_a_fret_slides_into_that_note(stroke: str, flags: int) -> None:
    """WP8: '/' just left of a fret = slide in from below (GP8 Slide Flags 16, as chauchau's corrected file), '\\' =
    from above (32; no real sample); the mark is then explained (no [technique] WARNING for it)."""
    read, bar, mask = _slide_case(stroke, [345.0, 420.0])
    stems.read_slides(read, [bar], mask)
    assert [e.notes[0].slide for e in bar.events] == [flags, 0] and bar.unexplained == []


@pytest.mark.parametrize("stroke, notes_x", [("arc", [345.0]), ("rising", [295.0, 345.0]), ("rising", [420.0])])
def test_marks_that_are_no_slide_into_a_note_stay_unexplained(stroke: str, notes_x: list[float]) -> None:
    """WP8 guards: a curved piece (a tie) is no slide; a stroke between two notes (a slide from one to the other) and
    one with no note right of it are not written and keep their unexplained-mark WARNING."""
    read, bar, mask = _slide_case(stroke, notes_x)
    stems.read_slides(read, [bar], mask)
    assert all(e.notes[0].slide == 0 for e in bar.events) and bar.unexplained == [320.0]


# --- ADR 0008: a small grace fret between two notes on its string (marlboro bars 3/7: "0 (1) 0" under an H-P arc) ------


def _grace_case(notes: list[tuple[float, int]], arc_piece: bool = False, digit: str = "1"
                ) -> tuple[SimpleNamespace, SimpleNamespace, np.ndarray]:
    """A 6-line TAB (s = 32, lines y 100-260) with an Arial `digit` 0.53 s tall centred at (320, 132) on the 2nd line
    (GP string 4), recorded as one unexplained mark; `notes` = (x, GP string) of notes events. With `arc_piece`, the
    end of a flat arc on the top line just left of the digit is a second unexplained mark (within MARK_MERGE_S)."""
    s, ys = 32, [100 + 32 * k for k in range(6)]
    mask = np.zeros((300, 700), bool)
    for y in ys:
        mask[y:y + 2, 50:650] = True
    font = render_glyphs._font("arial.ttf", render_glyphs._size_for_cap("arial.ttf", round(0.53 * s)))
    glyph = render_glyphs.tight(render_glyphs.render(digit, font) >= 128).astype(bool)
    h, w = glyph.shape
    x0, y0 = 320 - w // 2, 133 - h // 2
    mask[y0 - 2:y0 + h + 2, x0 - 3:x0 + w + 3] = False      # the TAB's white box around a fret
    mask[y0:y0 + h, x0:x0 + w] |= glyph
    marks = [(x0 + w / 2, y0 + h / 2, w, h)]
    if arc_piece:
        mask[96:100, x0 - 20:x0 - 4] = True
        marks.append((x0 - 12.0, 98.0, 16, 4))
    sy = staff.System([float(y) + 0.5 for y in ys], float(s), 50, 650, [(50, 650)], None, [(48, 50), (650, 652)], [1])
    events = [recognize.RawEvent(x, "notes", [recognize.RawNote(string, 0, False, False, None)]) for x, string in notes]
    bar = SimpleNamespace(events=events, unexplained=[m[0] for m in marks])
    read = SimpleNamespace(system=sy, at=lambda x, line=None: f"x={x:.0f}", marks=marks)
    return read, bar, mask


@pytest.mark.parametrize("arc_piece", [False, True])
def test_a_small_digit_between_two_notes_on_its_string_is_a_grace_candidate(arc_piece: bool) -> None:
    """ADR 0008 §1.2 step 1: the small '1' (0.53 s) between two notes on its string rides on the right note as a grace
    fret; it is taken on its own, not merged with an arc end beside it. Its mark stays unexplained until an H/P arc
    confirms it (pipeline._settle_graces)."""
    read, bar, mask = _grace_case([(270.0, 4), (370.0, 4), (450.0, 3)], arc_piece)
    x = read.marks[0][0]
    stems.read_graces(read, [bar], mask)
    left, right, last = bar.events
    assert left.grace is None and last.grace is None
    assert (right.grace.string, right.grace.fret, right.grace.match.confident, right.grace_x) == (4, 1, True, x)
    assert bar.unexplained == [m[0] for m in read.marks]


@pytest.mark.parametrize("notes", [[(270.0, 4), (370.0, 3)], [(270.0, 3), (370.0, 4)], [(370.0, 4)],
                                   [(270.0, 4), (300.0, 3), (370.0, 4)]])
def test_a_small_digit_without_a_same_string_note_right_before_and_after_is_no_grace(notes) -> None:
    """ADR 0008 guards: the notes on each side must both be on the digit's string, with no event between them."""
    read, bar, mask = _grace_case(notes)
    stems.read_graces(read, [bar], mask)
    assert all(e.grace is None for e in bar.events) and bar.unexplained == [read.marks[0][0]]


def test_settle_drops_an_unconfirmed_grace_and_keeps_a_confirmed_one() -> None:
    """ADR 0008 §1.2 step 5: a candidate no H/P arc confirmed (hopo_dest unset) is gone from its event and
    `unexplained` is exactly as before read_graces (cr-grace: a second piece with the same centre x, order kept); a
    confirmed one stays and exactly one occurrence of its x leaves `unexplained`."""
    from gp8tab import pipeline
    for confirmed in (False, True):
        read, bar, mask = _grace_case([(270.0, 4), (370.0, 4), (420.0, 4)])
        x = read.marks[0][0]
        bar.unexplained = [x, x, 500.0]
        stems.read_graces(read, [bar], mask)
        assert bar.unexplained == [x, x, 500.0] and bar.events[1].grace is not None
        bar.events[1].grace.hopo_dest = confirmed
        pipeline._settle_graces([(None, [read], [[bar]])])
        if confirmed:
            assert bar.events[1].grace.fret == 1 and bar.events[1].grace_x == x and bar.unexplained == [x, 500.0]
        else:
            assert [(e.grace, e.grace_x) for e in bar.events] == [(None, None)] * 3 and bar.unexplained == [x, x, 500.0]


@pytest.mark.parametrize("height, digit", [(0.40, "1"), (0.65, "1"), (0.53, "-")])
def test_a_small_mark_too_short_too_tall_or_no_digit_is_no_grace(height: float, digit: str, monkeypatch) -> None:
    """ADR 0008 guards: only a mark GRACE_H_S tall (0.45-0.6 s) that reads as a confident digit is a candidate."""
    read, bar, mask = _grace_case([(270.0, 4), (370.0, 4)])
    cx, cy, w, h = read.marks[0]
    read.marks = [(cx, cy, w, round(height * read.system.s))]
    if digit != "1":
        monkeypatch.setattr(stems.glyphs, "match", lambda crop, group: glyphs.Match("slash", 0.9, "1", 0.3))
    stems.read_graces(read, [bar], mask)
    assert all(e.grace is None for e in bar.events) and bar.unexplained == [cx]
