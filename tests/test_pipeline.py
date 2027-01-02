"""WP7: pipeline wiring of annotations (7.2) - time signatures over the vote, late repeats, no legacy Summer code."""
import logging
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from gp8tab import glyphs, pipeline, staff
from gp8tab.recognize import RawBar, RawChord, RawEvent, RawNote, RhythmMark

ROOT = Path(__file__).resolve().parents[1]
SURE = glyphs.Match("3", 1.0, "", 0.0)


def _page(index: int, bars: list[tuple[int, int]], repeat: int = 1) -> SimpleNamespace:
    sy = staff.System([100.0 + 20 * k for k in range(6)], 20.0, 0, 3200, list(bars), None, [], [1] * len(bars))
    return SimpleNamespace(index=index, t0=10.0 * index, repeat=repeat, systems=[sy])


def _raw(page: int, x0: int, x1: int, lengths: list[int]) -> RawBar:
    events, x = [], x0 + 10
    for v in lengths:
        events.append(RawEvent(x, "notes", [RawNote(1, 3, False, False, SURE)], mark=RhythmMark(v)))
        x += 100
    return RawBar(page, 0, 0, x0, x1, events, [], [])


def test_read_time_signature_sets_the_meter_from_its_bar_on() -> None:
    """A time signature read at a bar (annotations.read_time_signatures) overrides the voted meter from that bar on."""
    p0, p1 = _page(0, [(0, 1600), (1600, 3200)]), _page(1, [(0, 1600), (1600, 3200)])
    four = [4, 4, 4, 4]
    three = [4, 4, 4]
    raw = [(p0, [_raw(0, 0, 1600, four), _raw(0, 1600, 3200, four)]),
           (p1, [_raw(1, 0, 1600, three), _raw(1, 1600, 3200, three)])]
    for page, bars in raw:
        for k, b in enumerate(bars):
            b.slot = k
    text = pipeline._Text()
    text.meters[(1, 0, 0)] = (3, 4)
    bars = pipeline._resolve_rhythm(raw, 1.0, text)
    assert [b.time_sig for b in bars] == [(4, 4), (4, 4), (3, 4), (3, 4)]


def test_late_annotations_play_on_the_later_repeats() -> None:
    """ADR 0003 §10: a page played twice whose text changes within it plays its second time with the late bars."""
    page = _page(0, [(0, 1600)], repeat=2)
    first = _raw(0, 0, 1600, [4, 4, 4, 4])
    late = _raw(0, 0, 1600, [4, 4, 4, 4])
    late.events[0].stroke = "down"
    text = pipeline._Text()
    text.late[0] = [late]
    bars = pipeline._resolve_rhythm([(page, [first])], 1.0, text)
    assert [b.beats[0].stroke for b in bars] == [None, "down"]


LEGACY = ("_summer_geometry", "_summer_marks", "summer_strokes", "summer_chords", "band_glyphs", "glyphs.load",
          "glyphs.classify", "staff.measure", "PageGeometry", "StaffError", "white_mask", "EXPECTED_SIZE", "STRING_Y",
          "BAR_X", "STRING_SNAP", "STROKE_BAND", "CHORD_BAND", "glyphs.GROUPS", "BARS_PER_PAGE", "scan.tempo_bpm",
          "MASK_TOP", "CUT_MIN", "DIGIT_HALF_BAND", "DIGIT_H", "CUT_STABLE_FRAMES")


def test_no_legacy_summer_code_is_left() -> None:
    """WP7 7.2 gate: the old Summer-only readers and their constants are gone from the package (BARS_PER_PAGE and
    the scan's tempo_bpm with 7.4); the PNG chord/stroke template folders too."""
    found = []
    for path in (ROOT / "gp8tab").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        found += [f"{path.name}: {name}" for name in LEGACY if re.search(rf"\b{re.escape(name)}\b", text)]
        found += [f"{path.name}: Page.white" for _ in re.findall(r"\bpage\.white\b|\bseg\.white\b", text)]
    assert found == []
    assert not (ROOT / "gp8tab" / "resources" / "glyphs" / "chord").is_dir()
    assert not (ROOT / "gp8tab" / "resources" / "glyphs" / "stroke").is_dir()


def _unmarked(page: int, x0: int, n: int, step: int = 50) -> RawBar:
    events = [RawEvent(x0 + step * k + 25, "notes", [RawNote(k % 2 * 3, k % 5, False, False, SURE)],
                       mark=RhythmMark(None)) for k in range(n)]
    return RawBar(page, 0, 0, x0, x0 + step * n, events, [], [])


def test_read_time_signature_holds_until_the_bars_overflow_it(caplog) -> None:
    """Lead ruling (F-72a): in a video without rhythm marks, 3/4 read at bar 1 holds over spacing-mode bars (12 steps
    = 16ths, 6 steps = 8ths); a bar whose columns overflow it even at 32nds takes its own meter with one
    'meter change without a time signature?' WARNING, and that meter then carries on without another."""
    bars_x = [(0, 600), (600, 900), (900, 2400), (2400, 3900)]
    page = _page(0, bars_x)
    raws = [_unmarked(0, 0, 12), _unmarked(0, 600, 6), _unmarked(0, 900, 30), _unmarked(0, 2400, 30)]
    for k, b in enumerate(raws):
        b.slot = k
    text = pipeline._Text()
    text.meters[(0, 0, 0)] = (3, 4)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    assert [b.time_sig for b in bars[:2]] == [(3, 4), (3, 4)]
    assert [len([b for b in bar.beats if b.notes]) for bar in bars[:2]] == [12, 6]
    assert {b.value for b in bars[1].beats} == {8}                                       # 8ths fill the bar
    assert bars[2].time_sig != (3, 4) and bars[3].time_sig == bars[2].time_sig
    changes = [r.getMessage() for r in caplog.records if "without a time signature" in r.getMessage()]
    assert len(changes) == 1 and "Bar 3 " in changes[0]


def _bar_with(xs: list[int]) -> RawBar:
    return RawBar(0, 0, 0, 0, 1600, [RawEvent(x, "notes", [RawNote(1, 3, False, False, SURE)], mark=RhythmMark(4))
                                     for x in xs], [], [])


def test_chord_goes_to_the_nearest_event_at_or_after_it(caplog) -> None:
    """Lead (WP7 7.2): a chord name belongs to the nearest event at or after its x within the bar (a name a little
    right of its note's centre still belongs to it); two chords on one event keep the first and WARN the second."""
    page = _page(0, [(0, 1600)])
    bar = _bar_with([100, 500, 900, 1300])
    chords = [RawChord(508.0, "Am", 1.0), RawChord(560.0, "G7", 1.0), RawChord(880.0, "Dm", 1.0),
              RawChord(890.0, "E", 1.0)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._attach_chords(page, [[bar]], [chords])
        out = pipeline._resolve_rhythm([(page, [bar])], 1.0, pipeline._Text())
    assert [(k, b.chord) for k, b in enumerate(out[0].beats) if b.chord] == [(1, "Am"), (2, "G7")]
    text = [r.getMessage() for r in caplog.records if "two chords" in r.getMessage()]
    assert len(text) == 2 and "Dm" in text[0] and "x=880" in text[0] and "E" in text[1]


def test_chord_with_a_left_edge_goes_to_the_event_at_or_after_that_edge() -> None:
    """WP-B (light): a name read over a 5-line staff is left-aligned with its note: its left edge, not its centre,
    picks the event ('D7' from x=650 to 706 over the note at x=658; the centre rule would take the next one)."""
    page = _page(0, [(0, 1600)])
    bar = _bar_with([658, 715, 900])
    pipeline._attach_chords(page, [[bar]], [[RawChord(679.0, "D7", 1.0, left=650.0)]])
    assert bar.chords[0].at == 658


TAG = re.compile(r"\[(note|rhythm|technique|text|page)\]")


def test_every_conversion_warning_has_exactly_one_category_tag() -> None:
    """WP7 7.3 (architecture §6): every log.warning of the conversion carries one of [note] [rhythm] [technique]
    [text] [page]. A message whose text is built elsewhere ('%s: %s') is checked where that text is made (stems'
    EventMark warnings all start with a tag). app.py's GUI-setup warnings are not part of a conversion."""
    import ast
    bad = []
    for path in sorted((ROOT / "gp8tab").glob("*.py")):
        if path.name == "app.py":
            continue
        src = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "warning":
                seg = ast.get_source_segment(src, node)
                if len(TAG.findall(seg)) != 1 and seg != 'log.warning("%s: %s", read.at(e.x), text)':
                    bad.append(f"{path.name}:{node.lineno}")
    assert bad == []


# --- 7.3: settings, result counters, notices -------------------------------------------------------------------


def _meta(capo=None, tempo=None, tuning=False, evidence=(), tuning_line=None):
    from gp8tab import annotations
    return annotations.MetaText(capo, tempo, tuning, list(evidence), tuning_line=tuning_line)


def test_precedence_user_over_video_text_over_estimate() -> None:
    """§4.0: tempo user > on-screen tempo > page timing; capo user > on-screen capo > 0. A typed 0 is a user value."""
    o = pipeline.Options
    assert pipeline._settings(o(), _meta(6, 71.0), 35) == (pipeline.Setting(71, "video text"),
                                                           pipeline.Setting(6, "video text"))
    assert pipeline._settings(o(bpm=120, capo=0), _meta(6, 71.0), 35) == (pipeline.Setting(120, "user"),
                                                                          pipeline.Setting(0, "user"))
    assert pipeline._settings(o(), _meta(), 132) == (
        pipeline.Setting(132, "page timing"), pipeline.Setting(0, "default"))
    assert pipeline._settings(o(capo=2), _meta(), 132)[1] == pipeline.Setting(2, "user")


def test_tally_counts_each_warning_under_its_tag_and_lists_note_warnings() -> None:
    """The counting handler (§4.0): WARNING records per category; every [note] one is listed under 'Notes to check';
    INFO records and records outside the gp8tab logger are not counted; an untagged one is 'other'."""
    log = logging.getLogger("gp8tab.test73")
    with pipeline._tallied() as tally:
        log.warning("page 1 @ 00:01.0, string 2, x=10: [note] uncertain fret '5'")
        log.warning("[rhythm] Bar 3 (page 1 @ 00:01.0): no readable marks")
        log.warning("page 2 @ 00:09.0, x=40: [technique] 2 marks not converted")
        log.info("page 2: [note] not counted (INFO)")
        log.warning("untagged")
        logging.getLogger("elsewhere").warning("[note] not ours")
    log.warning("[note] after the conversion")
    assert tally.by == {"note": 1, "rhythm": 1, "technique": 1, "other": 1}
    assert len(tally.messages) == 4
    assert tally.messages[0] == "page 1 @ 00:01.0, string 2, x=10: [note] uncertain fret '5'"


def test_notices_for_decode_stop_tuning_small_notation_and_clipped_chords(caplog) -> None:
    """D8 and the WP7 notices: each once, in the result and the summary; the clipped chord line is one WARNING for the
    whole video (dream: 41 clipped chords, rows cut on 3 pages), not one per system."""
    profile = SimpleNamespace(frames=1000, fps=25.0)
    scan = SimpleNamespace(profile=profile, frames_decoded=500, notices=["Notation is small (...)."])
    text = pipeline._Text()
    text.cut = [(0, 1463.0, 1), (2, 297.0, 7), (2, 300.0, 7), (8, 1096.0, 1)]
    text.clipped_uncertain = 41
    meta = _meta(tuning=True, evidence=["Capo 2", "Tune down 1/2 step"], tuning_line="Tune down 1/2 step")
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        notices = pipeline._notices(scan, meta, text)
    assert notices[0] == "Notation is small (...)."
    assert notices[1].startswith("The video could be read only up to 00:20.0 (500 of 1000 frames)")
    assert "Tune down 1/2 step" in notices[2] and "standard tuning" in notices[2]
    shifted = _meta(tuning=True, evidence=["Tune down 1/2 step"], tuning_line="Tune down 1/2 step")
    shifted.tuning = -1
    assert pipeline._notices(SimpleNamespace(profile=None, notices=[]), shifted, pipeline._Text()) == [
        "Tuning text found in the video (Tune down 1/2 step); the file is written in Tune down 1/2 step."]
    # cr-final m6: the line that gave the shift is quoted, not the first line with a tuning word
    other = _meta(tuning=True, evidence=["Tuning: see below", "Half step down"], tuning_line="Half step down")
    other.tuning = -1
    assert pipeline._notices(SimpleNamespace(profile=None, notices=[]), other, pipeline._Text()) == [
        "Tuning text found in the video (Half step down); the file is written in Tune down 1/2 step."]
    assert "41 chord names" in notices[3] and "pages 1, 3, 9" in notices[3]
    clipped = [r.getMessage() for r in caplog.records if "top edge" in r.getMessage()]
    assert len(clipped) == 1 and clipped[0].startswith("[text] ")


def test_result_counters_from_the_score_and_the_recognised_bars() -> None:
    """notes (repeats included, tie continuations not), uncertain notes and chords, estimated bars (solved/spacing),
    technique marks (unexplained + arcs), dropped marks; summary lines name each with its source."""
    from gp8tab.model import Bar, Beat, Note, Score
    weak = glyphs.Match("5", 0.6, "6", 0.5)
    page = _page(0, [(0, 1600)], repeat=2)
    raw = _raw(0, 0, 1600, [4, 4, 4, 4])
    raw.events[1].notes = [RawNote(1, 5, False, False, weak)]
    raw.events[2].notes = [Note(1, 5)]          # a strum slash's copied chord notes (fill_slashes) have no glyph
    raw.unexplained = [300.0, 900.0]
    bars = [Bar([Beat([Note(1, 3)], 4, chord="Dm", chord_uncertain=True), Beat([Note(1, 3, tie_dest=True)], 4),
                 Beat([], 2)], (4, 4), "marks"),
            Bar([Beat([Note(1, 3), Note(2, 5)], 1)], (4, 4), "spacing")]
    score = Score("t", 71, (4, 4), bars, capo=6)
    text = pipeline._Text()
    text.arcs, text.dropped = 3, 2
    tally = pipeline._Tally()
    tally.by.update({"note": 4, "text": 1})
    tally.messages = ["n1", "n2", "n3", "n4", "t1"]
    run = pipeline._Run(SimpleNamespace(pages=[page]), [(page, [raw])], text,
                        pipeline.Setting(71, "video text"), pipeline.Setting(6, "video text"),
                        pipeline.Setting((4, 4), "rhythm vote"), ["a notice"])
    r = pipeline._result(score, run, tally, Path("o.gp"), Path("o.log"))
    assert (r.pages, r.bars, r.notes, r.uncertain_notes, r.uncertain_chords, r.estimated_bars) == (1, 2, 3, 2, 1, 1)
    assert (r.technique_marks, r.dropped_marks, r.staff_confirmed, r.warnings) == (5, 2, 0, 5)
    assert r.warnings_by_category == {"note": 4, "rhythm": 0, "technique": 0, "text": 1, "page": 0}
    assert str(r) == "o.gp"
    lines = pipeline.summary_lines(r)
    assert "Tempo 71 (video text), Capo 6 (video text), 4/4 (rhythm vote)" in lines
    assert "2 uncertain notes, 2 unreadable marks dropped, 1 bars with estimated rhythm - see o.log" in lines
    assert "5 technique marks not converted (slides, bends, ...)" in lines and "a notice" in lines
    for line in lines:                  # lead: console/GUI text is plain ASCII (cp949 consoles); the log stays UTF-8
        line.encode("ascii")


def test_a_video_mostly_in_spacing_mode_gets_one_notice_not_a_warning_per_bar(caplog) -> None:
    """Lead (WP7 7.4): >= SPACING_NOTICE_SHARE of the bars in spacing mode is a per-video condition: one [rhythm]
    WARNING + notice; per-bar WARNINGs only where a bar differs from the norm (here the overflowing bar), the plain
    ones stay in the log at INFO."""
    bars_x = [(0, 600), (600, 1200), (1200, 1800), (1800, 2400), (2400, 3900)]
    page = _page(0, bars_x)
    raws = [_unmarked(0, 600 * k, 12) for k in range(4)] + [_unmarked(0, 2400, 30)]
    for k, b in enumerate(raws):
        b.slot = k
    text = pipeline._Text()
    text.meters[(0, 0, 0)] = (3, 4)
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(bars) == 5 and len(text.notices) == 1 and "durations of 5 bars" in text.notices[0]
    assert len(warned) == 2 and "Bar 5 " in warned[0] and warned[1] == "[rhythm] " + text.notices[0]
    quiet = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO and "estimated from spacing" in
             r.getMessage()]
    assert len(quiet) == 4


def test_a_few_spacing_bars_keep_their_warnings(caplog) -> None:
    """Below the share every spacing-mode bar keeps its WARNING and no notice is made."""
    page = _page(0, [(0, 1600), (1600, 3200), (3200, 3800)])
    raws = [_raw(0, 0, 1600, [4, 4, 4, 4]), _raw(0, 1600, 3200, [4, 4, 4, 4]), _unmarked(0, 3200, 12)]
    for k, b in enumerate(raws):
        b.slot = k
    text = pipeline._Text()
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    assert text.notices == [] and any("Bar 3 " in r.getMessage() for r in caplog.records)


# --- 7.4: tempo and repeats from the bars written, D2 across repeats, D5, wide bars ---------------------------------


def _timed(index: int, t0: float, t1: float) -> SimpleNamespace:
    page = _page(index, [(0, 1600)])
    page.t0, page.t1, page.repeat = t0, t1, 1
    return page


def test_tempo_and_repeats_from_the_beats_of_each_page(caplog) -> None:
    """§4.5: bpm = median over interior pages of 60 * beats / duration (beats = sum of the bars' meters in quarter
    beats); an interior page >= REPEAT_GAP_RATIO times its beats' time plays round(ratio) times, WARNed; pages of
    different bar counts give one tempo (interstellar). First and last pages are never repeated."""
    pages = [_timed(0, 0.0, 20.0), _timed(1, 20.0, 24.0), _timed(2, 24.0, 32.0), _timed(3, 32.0, 36.0),
             _timed(4, 36.0, 44.0), _timed(5, 44.0, 60.0)]
    beats = {0: 8.0, 1: 8.0, 2: 16.0, 3: 8.0, 4: 8.0, 5: 8.0}          # page 4: 2 bars in 8 s = played twice at 120
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bpm = pipeline._page_timing(pages, beats)
    assert bpm == 120 and [p.repeat for p in pages] == [1, 1, 1, 1, 2, 1]
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and warned[0].startswith("[page] Page 5 ") and "plays 2 times" in warned[0]


def test_a_repeated_page_refills_its_slashes_from_its_own_end(caplog) -> None:
    """D2 in play order across a repeat: the second play of a page starts after its own last chord, so a slash
    before any chord on the page copies that chord, not the one before the page."""
    from gp8tab.recognize import RawEvent as E
    page = _page(0, [(0, 1600)], repeat=2)
    bar = RawBar(0, 0, 0, 0, 1600, [E(10, "slash", [], mark=RhythmMark(4)),
                                    E(110, "notes", [RawNote(1, 7, False, False, SURE)], mark=RhythmMark(4)),
                                    E(210, "notes", [RawNote(2, 5, False, False, SURE)], mark=RhythmMark(4)),
                                    E(310, "slash", [], mark=RhythmMark(4))], [], [])
    before = _raw(0, 0, 1600, [16])
    before.events[0].notes = [RawNote(1, 3, False, False, SURE)]
    first_page = _page(0, [(0, 1600)])
    page.index = 1
    bar.page = 1
    bars = pipeline._resolve_rhythm([(first_page, [before]), (page, [bar])], 1.0, pipeline._Text())
    frets = [[(n.string, n.fret) for n in b.beats[0].notes] for b in bars]
    assert frets == [[(1, 3)], [(1, 3)], [(2, 5)]]


def test_bar_numbers_out_of_step_with_the_bars_read_are_warned(caplog) -> None:
    """D5 as a secondary check: two confidently read bar numbers whose difference is not the number of bars read
    between them give one located [page] WARNING (a page or bar missed or doubled); continuing numbers none."""
    p0, p1, p2 = _page(0, [(0, 800), (800, 1600)]), _page(1, [(0, 800), (800, 1600)]), _page(2, [(0, 800)])
    raw = [(p0, [_raw(0, 0, 800, [4] * 4), _raw(0, 800, 1600, [4] * 4)]),
           (p1, [_raw(1, 0, 800, [4] * 4), _raw(1, 800, 1600, [4] * 4)]),
           (p2, [_raw(2, 0, 800, [4] * 4)])]
    for _, bars in raw:
        for k, b in enumerate(bars):
            b.slot = k
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._check_bar_numbers(raw, [{0: 1}, {0: 3}, {0: 9}], 1.0)
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and warned[0].startswith("page 3 @ ") and "[page]" in warned[0]
    assert "5" in warned[0] and "9" in warned[0]


def test_a_wide_bar_is_silent_only_when_the_page_timing_agrees(caplog) -> None:
    """A wide bar read as one measure (marks sum to one meter) on a page whose duration fits its beats stays INFO; on a
    page that lasts as long as two such bars it is a located [rhythm] WARNING (the bar may be two bars)."""
    pages = [_timed(0, 0.0, 4.0), _timed(1, 4.0, 12.0)]
    beats = {0: 8.0, 1: 8.0}
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._check_wide_bars(pages, beats, 120, [(0, 5, 0.0), (1, 9, 300.0)], 1.0)
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and "[rhythm] Bar 9 " in warned[0] and "page 2 @ " in warned[0]


def test_text_references_are_checked_but_loaded_only_when_used(monkeypatch, tmp_path) -> None:
    """WP7 7.5: fret and rest references load before the scan; the text groups (chord, stroke, meta, meter) are only
    checked to exist (a missing one still stops the conversion with an English message) and load on first use."""
    loaded = []
    monkeypatch.setattr(glyphs, "references", lambda g: loaded.append(g))
    pipeline._check_references()
    assert loaded == ["fret", "rest"]
    monkeypatch.setattr(glyphs, "reference_path", lambda g: tmp_path / f"{g}.npz")
    import pytest
    with pytest.raises(pipeline.ConversionError, match="Glyph templates are missing"):
        pipeline._check_references()


def test_a_page_shown_much_shorter_than_its_bars_is_warned_and_listed(caplog) -> None:
    """Lead ruling on qa-glyph F-74a (dream pages 7 and 9: 6.7 s on screen for 4 bars = 13.5 s): every printed bar is
    kept; a page shown < SHORT_PAGE_RATIO x its written time gets a located [page] WARNING naming its bars (they go
    into 'Notes to check'). A page shown longer (interstellar's slower pages, 1.18-1.31x) is not warned."""
    pages = [_timed(0, 0.0, 8.0), _timed(1, 8.0, 12.0), _timed(2, 12.0, 22.6)]
    beats = {0: 16.0, 1: 16.0, 2: 16.0}                     # 4 bars of 4/4 = 8 s at 120
    bars_of = {0: (1, 4), 1: (5, 8), 2: (9, 12)}
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._check_page_times(pages, beats, 120, bars_of, 1.0)
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and warned[0].startswith("page 2 @ ") and "[page]" in warned[0]
    assert "shown for 4.0 s but 4 bars = 8.0 s are written" in warned[0] and "check bars 5-8" in warned[0]


def test_notes_to_check_lists_frets_chords_rhythm_and_jumps_by_bar() -> None:
    """Lead: 'Notes to check' is what to look at in Guitar Pro, ordered by bar: uncertain or dropped frets ([note]),
    uncertain chords not covered by the clipped-chord notice, bars with their own [rhythm] WARNING, and pages the video
    may jump over; each entry names the bar, the page time and what to check."""
    page0, page1 = _page(0, [(0, 800), (800, 1600)]), _page(1, [(0, 1600)])
    page1.t0 = 10.0
    b1, b2, b3 = _raw(0, 0, 800, [4] * 4), _raw(0, 800, 1600, [4] * 4), _raw(1, 0, 1600, [4] * 4)
    from gp8tab.annotations import Chord
    b2.chords = [Chord(900, "Dm", 0.6, True), Chord(1200, "G", 1.0)]
    b3.chords = [Chord(100, "C", 0.6, True, True)]           # clipped only: covered by the notice
    text = pipeline._Text()
    text.bar_of = {id(b1): 1, id(b2): 2, id(b3): 3}
    messages = ["page 2 @ 00:10.0, string 3, x=500: [note] uncertain fret '5' (0.58, runner-up '6' 0.45)",
                "[rhythm] Bar 1 (page 1 @ 00:00.0): no readable marks; durations estimated from spacing",
                "page 1 @ 00:00.0, x=100: [technique] 2 marks not converted",
                "page 2 @ 00:10.0: [page] page shown for 4.0 s but 4 bars = 8.0 s are written: the video may jump "
                "(repeat/coda) - check bars 3-3"]
    notes = pipeline._notes_to_check(messages, [(page0, [b1, b2]), (page1, [b3])], text)
    assert notes == ["Bar 1 (page 1 @ 00:00.0): rhythm: no readable marks; durations estimated from spacing",
                     "Bar 2 (page 1 @ 00:00.0, x=900): chord 'Dm' read as uncertain",
                     "Bar 3 (page 2 @ 00:10.0, string 3, x=500): uncertain fret '5' (0.58, runner-up '6' 0.45)",
                     "Bars 3-3 (page 2 @ 00:10.0): page shown for 4.0 s but 4 bars = 8.0 s are written: the video "
                     "may jump (repeat/coda) - check bars 3-3"]
    for line in notes:
        line.encode("ascii")


def test_bar_lengths_follow_the_time_signatures_read() -> None:
    """The ring rules' bar length per bar (architect): the time signature read at or before it in play order, else
    4/4 (the vote comes after the marks)."""
    p0, p1 = _page(0, [(0, 800), (800, 1600)]), _page(1, [(0, 800), (800, 1600)])
    per0 = [[_raw(0, 0, 800, [4]), _raw(0, 800, 1600, [4])]]
    per1 = [[_raw(1, 0, 800, [4]), _raw(1, 800, 1600, [4])]]
    for per in (per0, per1):
        for k, b in enumerate(per[0]):
            b.slot = k
    text = pipeline._Text()
    text.meters[(0, 0, 1)] = (3, 4)
    text.meters[(1, 0, 1)] = (12, 8)
    lengths = pipeline._bar_lengths([(p0, [], per0), (p1, [], per1)], text)
    assert lengths == [[[16, 12]], [[12, 24]]]


def test_fallback_tempo_and_spacing_meter_are_labelled_by_their_source() -> None:
    """Architect (WP7 minor): no page timing -> tempo 120 'default'; a first-bar meter estimated from spacing ->
    'spacing estimate', not 'rhythm vote'."""
    pages = [_timed(0, 0.0, 0.0)]
    assert pipeline._page_timing(pages, {0: 0.0}) is None
    assert pipeline._settings(pipeline.Options(), _meta(), None)[0] == pipeline.Setting(120, "default")
    page = _page(0, [(0, 600)])
    raw = _unmarked(0, 0, 12)
    raw.slot = 0
    text = pipeline._Text()
    pipeline._resolve_rhythm([(page, [raw])], 1.0, text)
    assert text.meter_source == "spacing estimate"


def test_late_annotations_are_decided_by_the_final_repeat(caplog) -> None:
    """cr-wp7 M1: a page whose late frame reads differently plays the late annotations on its later repeats when the
    final repeat (from its beats) is >= 2; when it is played once (the scan's page-length estimate said 2), the late
    annotations are dropped with the located [text] WARNING, not silently."""
    pages = [_timed(0, 0.0, 8.0), _timed(1, 8.0, 16.0), _timed(2, 16.0, 32.0), _timed(3, 32.0, 40.0),
             _timed(4, 40.0, 48.0), _timed(5, 48.0, 56.0)]
    pages[1].repeat, pages[1].text_change, pages[1].first_frame = 2, 300, 192
    pages[2].text_change, pages[2].first_frame = 600, 384
    beats = {k: 16.0 for k in range(6)}                       # 8 s per page at 120: page 3 (16 s) plays twice
    pipeline._page_timing(pages, beats)
    text = pipeline._Text()
    text.late = {1: ["late bars p1"], 2: ["late bars p2"]}
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._settle_late(pages, text, 24.0, 1.0)
    assert [p.repeat for p in pages] == [1, 1, 2, 1, 1, 1] and text.late == {2: ["late bars p2"]}
    warned = [r.getMessage() for r in caplog.records if "annotations change" in r.getMessage()]
    assert len(warned) == 1 and warned[0].startswith("page 2 @ ") and "annotations change within page at 00:12.5" in \
        warned[0]


def test_notes_on_a_multi_system_page_resolve_by_system_then_x() -> None:
    """cr-wp7 M3 (lead ruling): a location names its system when it is not the first ('system 2'); the note is given
    the bar of that system at its x."""
    page = _page(0, [(100, 600)])
    page.systems.append(page.systems[0])
    top, low = _raw(0, 100, 600, [4] * 4), _raw(0, 100, 600, [4] * 4)
    low.system = 1
    text = pipeline._Text()
    text.bar_of = {id(top): 1, id(low): 5}
    notes = pipeline._notes_to_check(["page 1 @ 00:00.0, system 2, string 2, x=300: [note] uncertain fret '5'",
                                      "page 1 @ 00:00.0, string 3, x=200: [note] uncertain fret '7'"],
                                     [(page, [top, low])], text)
    assert notes == ["Bar 1 (page 1 @ 00:00.0, string 3, x=200): uncertain fret '7'",
                     "Bar 5 (page 1 @ 00:00.0, system 2, string 2, x=300): uncertain fret '5'"]


def test_location_names_the_system_after_the_first() -> None:
    from gp8tab import recognize
    assert recognize.where(0, 12.0, 300, 2) == "page 1 @ 00:12.0, string 3, x=300"
    assert recognize.where(0, 12.0, 300, 2, system=1) == "page 1 @ 00:12.0, system 2, string 3, x=300"


def test_bar_numbers_use_the_score_bar_index_past_a_restored_segment(caplog) -> None:
    """cr-wp7 minor: read_bar_numbers keys a number by its index in system.bars; a restored narrow segment (a RawBar
    that is not in system.bars) must not shift that index."""
    page = _page(0, [(0, 800), (820, 1600)])
    r0, r1, r2 = _raw(0, 0, 800, [4] * 4), _raw(0, 800, 820, [16]), _raw(0, 820, 1600, [4] * 4)
    for slot, b in enumerate((r0, r1, r2)):
        b.slot = slot
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._check_bar_numbers([(page, [r0, r1, r2])], [{(0, 0): 1, (0, 1): 3}], 1.0)
    assert not caplog.records


def test_late_frame_chords_are_in_notes_to_check() -> None:
    """cr-wp7 minor: an uncertain chord read on a late frame (played on the page's later repeats) is listed too."""
    from gp8tab.annotations import Chord
    page = _page(0, [(0, 1600)], repeat=2)
    first, late = _raw(0, 0, 1600, [4] * 4), _raw(0, 0, 1600, [4] * 4)
    late.chords = [Chord(500, "Em", 0.6, True)]
    text = pipeline._Text()
    text.late = {0: [late]}
    text.bar_of = {id(first): 1, id(late): 2}
    assert pipeline._notes_to_check([], [(page, [first])], text) == [
        "Bar 2 (page 1 @ 00:00.0, x=500): chord 'Em' read as uncertain"]

def test_clipped_count_leaves_out_late_chords_of_a_page_played_once() -> None:
    """cr-wp7 nit: the clipped-chord notice counts the clipped uncertain chords written - the first play's and the
    late frame's of pages that play them - not the late chords _settle_late dropped."""
    from gp8tab.annotations import Chord
    page = _page(0, [(0, 1600)])
    first, late = _raw(0, 0, 1600, [4] * 4), _raw(0, 0, 1600, [4] * 4)
    first.chords = [Chord(100, "C", 0.9, True, True), Chord(600, "G", 1.0)]
    late.chords = [Chord(100, "Am", 0.9, True, True)]
    text = pipeline._Text()
    text.late = {0: [late]}
    assert pipeline._clipped_uncertain([(page, [first])], text) == 2
    text.late = {}
    assert pipeline._clipped_uncertain([(page, [first])], text) == 1


def test_output_is_checked_before_any_work(tmp_path, monkeypatch) -> None:
    """Gate 3 M2: the output is never the input video; a missing or read-only output folder stops the conversion
    before the scan, naming the path."""
    import os
    import pytest
    monkeypatch.setattr(pipeline, "_build", lambda *a, **k: pytest.fail("work started"))
    video = tmp_path / "song.mp4"
    video.write_bytes(b"x")
    with pytest.raises(pipeline.ConversionError, match=r"^The output file must not be the input video\.$"):
        pipeline.convert(video, tmp_path / "." / "song.mp4", lambda f, m: None)
    with pytest.raises(pipeline.ConversionError, match="output folder does not exist"):
        pipeline.convert(video, tmp_path / "nope" / "song.gp", lambda f, m: None)
    monkeypatch.setattr(os, "access", lambda path, mode: False)
    with pytest.raises(pipeline.ConversionError, match="output folder is not writable"):
        pipeline.convert(video, tmp_path / "song.gp", lambda f, m: None)


def test_tempo_from_one_or_two_pages_is_clamped_and_noticed() -> None:
    """Gate 3 (e): with no interior page the tempo comes from the first/last page: clamped to 20-400 BPM, with a
    notice to set BPM."""
    notices = []
    pages = [_timed(0, 0.0, 1.0), _timed(1, 1.0, 2.0)]
    assert pipeline._page_timing(pages, {0: 16.0, 1: 16.0}, notices) == 400
    assert notices == ["Tempo estimated from 2 page(s); set BPM if it is wrong."]


def test_page_arrays_are_released_after_their_last_reader() -> None:
    """Gate 3 M3: a page's image, ink and late image are dropped when the conversion no longer needs them (the first
    META_TEXT_PAGES images and the screens after read_meta); a tool can keep them."""
    import numpy as np
    from gp8tab import layout
    pages = [SimpleNamespace(index=k, image=np.zeros(3), ink=np.zeros(3), late_image=np.zeros(3), systems=[1])
             for k in range(layout.META_TEXT_PAGES + 2)]
    screens = [SimpleNamespace(image=np.zeros(3))]
    scan = SimpleNamespace(pages=pages, screens=screens)
    pipeline._release(scan, "ink")
    assert all(p.ink is None for p in pages) and all(p.image is not None for p in pages)
    pipeline._release(scan, "text")
    assert [p.image is None for p in pages] == [False] * layout.META_TEXT_PAGES + [True, True]
    assert pages[-1].late_image is None
    pipeline._release(scan, "meta")
    assert all(p.image is None and p.late_image is None for p in pages) and screens[0].image is None



def test_private_data_skip_only_when_the_folder_is_absent(tmp_path, monkeypatch) -> None:
    """cr-final R2-1: a missing file under tests/golden or tests/fixtures is a skip only when the folder itself is not
    in the checkout (the public repository); in the private checkout a deleted fixture fails the gate."""
    import conftest
    present, absent = tmp_path / "fixtures", tmp_path / "golden"
    present.mkdir()
    monkeypatch.setattr(conftest, "PRIVATE_DATA", (absent, present))
    assert conftest.private_data_missing(absent / "summer_time.json")
    assert not conftest.private_data_missing(present / "summer.json")
    assert not conftest.private_data_missing(tmp_path / "elsewhere.json")


def test_tempo_notice_only_when_the_tempo_comes_from_page_timing() -> None:
    """cr-final: the short-video tempo notice is given only when page timing is the tempo's source."""
    meta = _meta(tempo=96.0)
    assert pipeline._timing_notices(pipeline._settings(pipeline.Options(), meta, 400)[0], ["n"]) == []
    assert pipeline._timing_notices(pipeline._settings(pipeline.Options(), _meta(), 400)[0], ["n"]) == ["n"]


def _staff_marked(page: int, x0: int, values: list[int]) -> RawBar:
    bar = _unmarked(page, x0, len(values))
    for e, v in zip(bar.events, values):
        e.mark = RhythmMark(v, staff=True)
    return bar


def test_staff_marked_bars_resolve_from_the_staff_and_a_gap_bar_by_spacing(caplog) -> None:
    """WP5c: bars whose durations come from the standard staff resolve as marked bars with source 'staff' (not
    estimated); a bar the staff could not read keeps the spacing path under the read meter, its WARNING naming the
    unread x; the staff marks do not turn the video into a marked one for that path."""
    page = _page(0, [(0, 150), (150, 300), (300, 900)])
    a, b = _staff_marked(0, 0, [4, 4, 4]), _staff_marked(0, 150, [8, 8, 8, 8, 8, 8])
    gap = _unmarked(0, 300, 12)
    gap.staff_missing = [325.0]
    for k, bar in enumerate((a, b, gap)):
        bar.slot = k
    text = pipeline._Text()
    text.meters[(0, 0, 0)] = (3, 4)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, [a, b, gap])], 1.0, text)
    assert [bar.source for bar in bars] == ["staff", "staff", "spacing"]
    assert [bar.time_sig for bar in bars] == [(3, 4)] * 3
    assert [len(bar.beats) for bar in bars[:2]] == [3, 6]
    warned = [r.getMessage() for r in caplog.records if "Bar 3 " in r.getMessage()]
    assert len(warned) == 1 and "standard staff not read at x=325" in warned[0]


def test_result_counts_bars_read_from_the_standard_staff() -> None:
    """WP5c: bars with durations read from the standard staff are counted (not estimated) and named in the summary."""
    from gp8tab.model import Bar, Beat, Note, Score
    page = _page(0, [(0, 1600)])
    bars = [Bar([Beat([Note(1, 3)], 1)], (4, 4), "staff"), Bar([Beat([Note(1, 3)], 1)], (4, 4), "spacing")]
    run = pipeline._Run(SimpleNamespace(pages=[page]), [(page, [_raw(0, 0, 1600, [16])])], pipeline._Text(),
                        pipeline.Setting(71, "page timing"), pipeline.Setting(0, "default"),
                        pipeline.Setting((4, 4), "time signature"), [])
    r = pipeline._result(Score("t", 71, (4, 4), bars), run, pipeline._Tally(), Path("o.gp"), Path("o.log"))
    assert (r.staff_bars, r.estimated_bars) == (1, 1)
    assert "1 bars with durations read from the standard staff" in pipeline.summary_lines(r)


def test_one_notice_for_bars_with_a_held_lower_voice(caplog) -> None:
    """Lead ruling (WP5c): one per-video notice, not a WARNING per bar; it counts only the bars whose durations are
    written from the staff (a bar that fell back to spacing is not 'written up to the next onset' from the staff,
    cr-wp5c), and each counted bar gets a located INFO line."""
    page = _page(0, [(0, 1600)])
    a, b, c = _raw(0, 0, 1600, [4]), _raw(0, 0, 1600, [4]), _raw(0, 0, 1600, [4])
    a.held_voice = c.held_voice = True
    text = pipeline._Text()
    text.staff_raw = {id(a), id(b)}                 # c fell back to spacing
    text.bar_of = {id(a): 3, id(b): 4, id(c): 5}
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        notices = pipeline._held_voice_notices([(page, [a, b, c])], text)
    assert notices == [
        "At least 1 bars have a held lower voice (e.g. a bass dotted half); its notes are written up to the next "
        "onset."]
    held = [r.getMessage() for r in caplog.records if "held lower voice" in r.getMessage()]
    assert held == ["Bar 3 (page 1 @ 00:00.0): a held lower voice; its notes are written up to the next onset"]
    text.staff_raw = {id(b)}
    assert pipeline._held_voice_notices([(page, [a, b, c])], text) == []


def test_times_round_to_the_minute() -> None:
    """qa-glyph F-5c-a: 179.96 s is 03:00.0, not 02:60.0 (seconds rounded before the minutes are taken)."""
    from gp8tab import recognize
    assert recognize.where(18, 179.96, 10) == "page 19 @ 03:00.0, x=10"
    assert pipeline._clock(179.96) == "03:00.0" and pipeline._clock(59.94) == "00:59.9"


# --- P2-4 lead ruling on F-P24a: a meter change without a printed time signature is not taken from one bar -------
def _marked_bars(quarters: list[int], read: bool = True) -> tuple[SimpleNamespace, list[RawBar], pipeline._Text]:
    """One page, 4/4 read at bar 1 (`read`; else no time signature: the meter is voted), bar k holding quarters[k]
    marked quarter notes."""
    xs = [(600 * k, 600 * (k + 1)) for k in range(len(quarters))]
    page = _page(0, xs)
    raws = []
    for k, (n, (a, b)) in enumerate(zip(quarters, xs)):
        events = [RawEvent(a + 20 + 100 * j, "notes", [RawNote(1, 3, False, False, SURE)], mark=RhythmMark(4))
                  for j in range(n)]
        raws.append(RawBar(0, 0, k, a, b, events, [], []))
    text = pipeline._Text()
    if read:
        text.meters[(0, 0, 0)] = (4, 4)
    return page, raws, text


def test_one_irregular_marked_bar_keeps_the_held_meter(caplog) -> None:
    """A single marked bar summing to 5/4 inside 4/4 is written as 5/4 with its one [rhythm] WARNING; the held 4/4 stays
    (later 4/4 bars are not padded) and no 'meter change without a time signature?' is claimed."""
    page, raws, text = _marked_bars([4, 5, 4, 4])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    assert [b.time_sig for b in bars] == [(4, 4), (5, 4), (4, 4), (4, 4)]
    assert all(len(b.beats) == 4 for b in (bars[2], bars[3]))
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len([m for m in messages if "Bar 2 " in m]) == 1
    assert not any("without a time signature" in m for m in messages), messages


@pytest.mark.parametrize("read, quarters, want, change", [
    (True, [4, 3, 3, 3, 3], [(4, 4)] * 5, None),                       # short under a read 4/4: rests, never a change
    (False, [4, 4, 4, 4, 3, 3, 3], [(4, 4)] * 4 + [(3, 4)] * 3, 5),    # short, voted 4/4: the run changes it
    (True, [4, 5, 5, 5, 5], [(4, 4)] + [(5, 4)] * 4, 2),               # excess under a read 4/4: the run changes it
    (False, [4, 4, 4, 4, 5, 5, 5], [(4, 4)] * 4 + [(5, 4)] * 3, 5)])   # excess, voted 4/4: the run changes it
def test_meter_change_by_a_run_of_bars(caplog, read: bool, quarters: list[int], want: list, change: int | None) -> None:
    """Lead (cr-p2 ruling check): 3 consecutive marked bars summing to the same other plain meter change the held meter
    from the first of them (one 'meter change without a time signature?' WARNING) - except a run of SHORT bars under a
    READ time signature: those keep it, each with its shortfall rest (an unread rest is likelier than an unprinted
    change)."""
    page, raws, text = _marked_bars(quarters, read)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    assert [b.time_sig for b in bars] == want
    changes = [r.getMessage() for r in caplog.records if "without a time signature" in r.getMessage()]
    if change is None:
        assert not changes and all(len(b.beats) == 4 for b in bars), changes
    else:
        assert len(changes) == 1 and f"Bar {change} " in changes[0], changes


def test_return_to_the_held_meter_after_an_irregular_bar(caplog) -> None:
    """4/4, one 5/4 bar (an excess), 4/4 again: the third bar is a plain 4/4 bar (no rest inserted, no WARNING)."""
    page, raws, text = _marked_bars([4, 5, 4])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    assert [b.time_sig for b in bars] == [(4, 4), (5, 4), (4, 4)]
    assert not any("Bar 3 " in r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_short_marked_bar_keeps_the_read_meter_with_a_rest(caplog) -> None:
    """Lead ruling on cr-p2 R2-1: a marked bar summing SHORT of a read 4/4 (three confident quarters, the quarter rest
    missed) stays 4/4 with the rest inserted at the best gap and its WARNING - a missed rest is likelier than a
    shorter bar."""
    page, raws, text = _marked_bars([4, 3, 4])
    for k, x in enumerate((50, 150, 350)):
        raws[1].events[k].x = 600 + x
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = pipeline._resolve_rhythm([(page, raws)], 1.0, text)
    assert [b.time_sig for b in bars] == [(4, 4), (4, 4), (4, 4)]
    assert len(bars[1].beats) == 4 and not bars[1].beats[2].notes                 # the rest in the gap at 250
    assert any("Bar 2 " in r.getMessage() and "rest inserted" in r.getMessage() for r in caplog.records)


def test_a_tie_reaches_back_at_most_one_barline(caplog) -> None:
    """interstellar bars 60-67 (analysis/compare_interstellar A1/A4): a parenthesised fret whose same-fret origin lies
    two or more bars back is not a tie - written as a ghost note and listed under 'Notes to check' by bar; an origin in
    the same or the directly preceding bar is kept."""
    from gp8tab.model import Bar, Beat, Note
    bars = [Bar([Beat([Note(3, 2)], 1)]), Bar([Beat([Note(3, 2, tie_dest=True)], 1)]),
            Bar([Beat([Note(3, 2, tie_dest=True)], 2), Beat([Note(3, 2, tie_dest=True)], 2)]),
            Bar([Beat([], 1)]), Bar([Beat([Note(3, 2, tie_dest=True)], 1)])]
    with caplog.at_level(logging.WARNING, logger="gp8tab.pipeline"):
        pipeline.resolve_ties(bars)
    flags = [[(n.tie_origin, n.tie_dest) for beat in bar.beats for n in beat.notes] for bar in bars]
    assert flags == [[(True, False)], [(True, True)], [(True, True), (False, True)], [], [(False, False)]]
    assert [n.ghost for bar in bars for beat in bar.beats for n in beat.notes] == [False] * 4 + [True]
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and said[0].startswith("[note] Bar 5: ") and "bar 3" in said[0]
    assert said[0].endswith("written as a ghost note")
    assert pipeline._notes_to_check(said, [], pipeline._Text())[0].startswith("Bar 5: ")


def test_a_hammer_on_or_pull_off_is_written_only_as_an_intact_pair(caplog) -> None:
    """cr-final m4: HopoOrigin needs HopoDestination on the next note on its string, struck (not a tied part), and the
    other way round. An intact pair (also across a barline, and a chain origin -> dest+origin -> dest) is kept; an
    origin split into tied parts by the rhythm, or whose destination was merged away, is written as neither, with one
    [note] WARNING per pair listed under 'Notes to check'."""
    from gp8tab.model import Bar, Beat, Note

    def hopo(fret, origin=False, dest=False, tie=False):
        return Note(0, fret, tie_dest=tie, hopo_origin=origin, hopo_dest=dest)

    bars = [Bar([Beat([hopo(7, origin=True)], 4), Beat([hopo(5, dest=True)], 4)]),              # kept
            Bar([Beat([hopo(7, origin=True)], 4)]), Bar([Beat([hopo(5, dest=True, origin=True)], 4),
                                                         Beat([hopo(7, dest=True)], 4)]),         # kept: barline, chain
            Bar([Beat([hopo(9, origin=True)], 4), Beat([hopo(9, tie=True)], 4),
                 Beat([hopo(7, dest=True)], 4)]),                                                 # split origin
            Bar([Beat([hopo(9, origin=True)], 4), Beat([hopo(3)], 4)]),                           # dest merged away
            Bar([Beat([hopo(3)], 4), Beat([hopo(5, dest=True)], 4)]),                             # origin merged away
            Bar([Beat([hopo(9, origin=True)], 4)])]                                               # nothing after it
    with caplog.at_level(logging.WARNING, logger="gp8tab.pipeline"):
        pipeline.resolve_hopos(bars)
    flags = [[(n.hopo_origin, n.hopo_dest) for beat in bar.beats for n in beat.notes] for bar in bars]
    assert flags == [[(True, False), (False, True)], [(True, False)], [(True, True), (False, True)],
                     [(False, False)] * 3, [(False, False)] * 2, [(False, False)] * 2, [(False, False)]]
    said = [r.getMessage() for r in caplog.records]
    assert [m[:12] for m in said] == ["[note] Bar 4", "[note] Bar 5", "[note] Bar 6", "[note] Bar 7"], said
    assert all(m.endswith("not converted") for m in said)
    assert [t[:6] for t in pipeline._notes_to_check(said, [], pipeline._Text())] == ["Bar 4:", "Bar 5:", "Bar 6:",
                                                                                     "Bar 7:"]


def test_a_parenthesised_fret_under_a_diamond_is_a_ghost_note_even_after_the_same_fret(caplog) -> None:
    """WP5 (interstellar bars 60-67, the 12 notes A1 kept): "(n)" with the same fret in the previous bar is a tie - unless
    its staff head is a diamond (a harmonic): then a ghost note, an INFO line and one notice with its bar, no WARNING;
    an unsure head is warned once (a repeated page replays it) and the tie rule decides."""
    from gp8tab.model import Note

    def page(index: int, heads: list[str], repeat: int = 1) -> tuple:
        bars = [RawBar(index, 0, 0, 0, 800, [RawEvent(100, "notes", [RawNote(3, 2, False, False, SURE)])], [], []),
                RawBar(index, 0, 1, 800, 1600, [RawEvent(900 + 100 * k, "notes", [RawNote(3, 2, False, True, SURE,
                                                                                          head=h)])
                                                for k, h in enumerate(heads)], [], [])]
        return SimpleNamespace(index=index, t0=10.0 * index, repeat=repeat), bars
    pages = [page(0, ["diamond", "", "unsure"], repeat=2)]
    with caplog.at_level(logging.INFO, logger="gp8tab.pipeline"):
        pipeline.check_ties(pages, 1.0)
    notes = [e.notes[0] for e in pages[0][1][1].events]
    assert [(n.tie_dest, n.ghost) for n in notes] == [(False, True), (True, False), (True, False)]
    warned = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warned) == 1 and "neither clearly a diamond" in warned[0] and "x=1100" in warned[0]
    assert any("under a diamond notehead" in r.getMessage() and r.levelno == logging.INFO for r in caplog.records)
    pages[0][1][0].events.append(RawEvent(500, "slash", [Note(3, 2)]))    # a filled strum slash: model Notes
    text = pipeline._Text()
    text.bar_of = {id(pages[0][1][0]): 60, id(pages[0][1][1]): 61}
    assert pipeline._harmonic_notices(pages, text) == [
        "Parenthesised frets under diamond noteheads (harmonics) are written as ghost notes, not ties: bar 61."]


def _staff_bar(x0: int) -> RawBar:
    return RawBar(0, 0, 0, x0, x0 + 400, [RawEvent(x0 + 10 + 100 * k, "notes", [RawNote(1, 3, False, False, SURE)],
                                                   mark=RhythmMark(4, staff=True)) for k in range(4)], [], [])


def test_staff_durations_without_a_time_signature_keep_the_meter_in_spacing_bars() -> None:
    """dev-rhythm WP2 (I See The Light: 8 false 3/4 and 6/4 bars): durations from a standard staff and no time
    signature read - a spacing bar whose columns fit the default/voted 4/4 keeps it instead of estimating 3/4; a bar
    that overflows takes its own meter, and (not held, so no F-72a carry) the next spacing bar is back in 4/4."""
    page = _page(0, [(0, 400), (400, 800), (800, 1100), (1100, 1700), (1700, 2000), (2000, 2400)])
    raws = [_staff_bar(0), _staff_bar(400), _unmarked(0, 800, 12, 25), _unmarked(0, 1100, 24, 25),
            _unmarked(0, 1700, 12, 25), _staff_bar(2000)]
    for k, b in enumerate(raws):
        b.slot = k
    bars = pipeline._resolve_rhythm([(page, raws)], 1.0, pipeline._Text())
    assert [b.source for b in bars] == ["staff", "staff", "spacing", "spacing", "spacing", "staff"]
    assert [b.time_sig for b in bars] == [(4, 4), (4, 4), (4, 4), (6, 4), (4, 4), (4, 4)]


def test_a_hopo_chain_through_a_grace_beat_is_kept(caplog) -> None:
    """ADR 0008 (marlboro bar 3): 0 [HopoOrigin] -> grace 1 [HopoDestination+HopoOrigin] -> 0 [HopoDestination] is
    two intact pairs along the string; no WARNING, every flag kept."""
    from gp8tab.model import Bar, Beat, Note
    bars = [Bar([Beat([Note(4, 0)], 2), Beat([Note(4, 0)], 8, dots=1), Beat([Note(4, 0, hopo_origin=True)], 16),
                 Beat([Note(4, 1, hopo_origin=True, hopo_dest=True)], 32, grace=True),
                 Beat([Note(4, 0, hopo_dest=True)], 16), Beat([Note(3, 0)], 8)])]
    with caplog.at_level(logging.WARNING, logger="gp8tab.pipeline"):
        pipeline.resolve_hopos(bars)
    assert [(n.hopo_origin, n.hopo_dest) for b in bars[0].beats for n in b.notes] == [
        (False, False), (False, False), (True, False), (True, True), (False, True), (False, False)]
    assert not caplog.records
