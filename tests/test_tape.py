"""P2-4: tape.merge (ADR 0007 §3-4) - the bars of overlapping tape views emitted once, in tape order."""
import logging
from types import SimpleNamespace

import pytest

from gp8tab import glyphs, recognize, staff, tape

S = 30.0


def _view(index: int, offset: float, barlines: list[tuple[int, int]], x1: int = 1900) -> SimpleNamespace:
    """A tape view: one system from x 0 to x1 (line ends at both frame edges), its barline groups and bars."""
    bounds = [(0, 0)] + barlines + [(x1, x1)]
    bars = [(bounds[k][1], bounds[k + 1][0]) for k in range(len(bounds) - 1)]
    sy = staff.System([100 + k * S for k in range(6)], S, 0, x1, bars, None, barlines, [1] * len(bars))
    return SimpleNamespace(index=index, offset=offset, shift=0.0, systems=[sy], t0=10.0 * index, repeat=1)


def _note(fret: int, string: int = 2, sure: bool = True) -> recognize.RawNote:
    return recognize.RawNote(string, fret, False, False, glyphs.Match(str(fret), 0.95 if sure else 0.6, "8", 0.5))


def _bars(page: SimpleNamespace, frets: dict[int, list[int]], unsure: set[int] = frozenset()) -> list:
    """RawBars of every bar of the view; bars bounded by a frame edge are `edge`. frets: slot -> frets (one event each,
    5 px apart from x0 + 20); `unsure`: slots whose notes are uncertain."""
    sy = page.systems[0]
    out = []
    for slot, (a, b) in enumerate(sy.bars):
        events = [recognize.RawEvent(a + 20 + 5 * k, "notes", [_note(f, sure=slot not in unsure)])
                  for k, f in enumerate(frets.get(slot, []))]
        out.append(recognize.RawBar(page.index, 0, slot, a, b, events, [], [], edge=a == sy.x0 or b == sy.x1))
    return out


def _tape(shift: float = 1200.0, pitch: int = 400, views: int = 3) -> list[tuple[SimpleNamespace, list]]:
    """Views of a tape whose barlines (4 px wide) lie every `pitch` px from tape x 150; each view 1900 px wide,
    sliding by `shift`. Bar n of the tape holds the frets [n, n + 1]."""
    out = []
    for k in range(views):
        o = k * shift
        lines = [(int(x - o), int(x - o) + 4) for x in range(150, int(o) + 1900 + pitch, pitch) if 0 < x - o < 1896]
        page = _view(k, o, lines)
        frets = {}
        for slot, (a, b) in enumerate(page.systems[0].bars):
            n = round((a + o - 154) / pitch)
            frets[slot] = [n, n + 1]
        out.append((page, _bars(page, frets)))
    return out


def _frets(placed: list[tape.Placed]) -> list[list[int]]:
    return [[n.fret for e in p.bar.events for n in e.notes] for p in placed]


def test_complete_bars_emitted_once_in_tape_order(caplog: pytest.LogCaptureFixture) -> None:
    """Three views sliding 1200 px over a 400-px bar pitch: every tape bar 0..9 is written exactly once, in order;
    edge bars are never written and never warned; no gap, no WARNING."""
    with caplog.at_level(logging.INFO, logger="gp8tab.tape"):
        placed = tape.merge(_tape())
    assert _frets(placed) == [[n, n + 1] for n in range(10)]
    assert all(not p.bar.edge for p in placed)
    assert all(b.x0 >= a.x1 for a, b in zip(placed, placed[1:]))
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("edge" in r.getMessage() for r in caplog.records)          # the INFO count of edge segments


def test_gap_between_views_is_warned(caplog: pytest.LogCaptureFixture) -> None:
    """A shift larger than the view allows leaves tape bar 8 complete in no view (an edge segment of views 2 and 3):
    one [page] WARNING naming both views."""
    pages = _tape(shift=1700.0)
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        tape.merge(pages)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and "[page]" in warned[0] and "bar missing between views 2 and 3" in warned[0], warned


def test_two_readings_of_a_bar_must_agree(caplog: pytest.LogCaptureFixture) -> None:
    """A bar complete in two views is read twice. Different readings: one located [note] WARNING naming both, and the
    reading with fewer uncertain notes is written (here the second view's)."""
    pages = _tape()
    page1, bars1 = pages[1]
    target = next(b for b in bars1 if not b.edge)                       # also complete in view 1 (index 0)?
    start = page1.offset + target.x0
    first_view = [b for b in pages[0][1] if not b.edge and abs(pages[0][0].offset + b.x0 - start) < 1]
    assert first_view, "precondition: the bar is complete in both views"
    first = first_view[0]
    first.events[0].notes = [_note(7, sure=False)]                       # view 1 misread it, uncertain
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        placed = tape.merge(pages)
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and "[note]" in warned[0] and "view 1" in warned[0] and "view 2" in warned[0], warned
    hit = [p for p in placed if abs(p.x0 - start) < 1]
    assert len(hit) == 1 and hit[0].page is page1 and hit[0].bar is target


def test_identical_readings_are_silent(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        tape.merge(_tape())
    assert not caplog.records


def test_double_barline_is_not_a_gap(caplog: pytest.LogCaptureFixture) -> None:
    """A wide barline group (double/final barline, > 0.5 s) between two bars of different views is no missing bar:
    the allowed gap is that group's width plus 0.5 s."""
    pages = _tape()
    for page, bars in pages:
        sy = page.systems[0]
        sy.barlines = [(a, b + 20) if abs(a + page.offset - 950) < 2 else (a, b) for a, b in sy.barlines]
        for bar in bars:
            if abs(bar.x0 - 4 + page.offset - 950) < 2:
                bar.x0 += 20
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        tape.merge(pages)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_unconverted_marks_are_one_notice_per_category(caplog: pytest.LogCaptureFixture) -> None:
    """Tape mode: reject-label words above the staff (H/P letters, accents, arrows: marlboro's norm) give one notice
    and one WARNING per category, each tape place counted once although overlapping views read it twice."""
    from gp8tab import pipeline
    pages = {0: _view(0, 0.0, [(400, 404)]), 1: _view(1, 1200.0, [(400, 404)])}

    def info(message: str) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.annotations", logging.INFO, __file__, 0, message, None, None)

    records = [info("page 1 @ 00:00.0, x=1500 (working px): [technique] 'H' is not a chord name (reject label)"),
               info("page 2 @ 00:10.0, x=300 (working px): [technique] 'H' is not a chord name (reject label)"),
               info("page 2 @ 00:10.0, x=700 (working px): [technique] 'P' is not a chord name (reject label)"),
               info("page 2 @ 00:10.0, x=900 (working px): [text] 'other' is not a chord name (reject label)")]
    with caplog.at_level(logging.WARNING, logger="gp8tab.pipeline"):
        notices = pipeline._unconverted_marks(records, pages)
    assert notices == ["2 technique letters next to the notes (such as H/P) are not converted; the log lists them as "
                       "'is not a chord name'.",
                       "1 other marks above the staff (such as accents or arrows) are not converted; the log lists them "
                       "as 'is not a chord name'."]
    assert [r.getMessage()[:12] for r in caplog.records] == ["[technique] ", "[text] 1 oth"]


def test_held_recognition_warnings_follow_the_written_bar(caplog: pytest.LogCaptureFixture) -> None:
    """A located recognition WARNING stays a WARNING only when the bar written at its tape place comes from its own
    view; a reading not written (edge segment, the other view's copy) is logged as INFO; unlocated ones pass."""
    from gp8tab import pipeline
    pages = _tape()
    placed = tape.merge(pages)
    view0, view1 = pages[0][0], pages[1][0]
    own = next(p for p in placed if p.page is view1)                     # a bar written from view 2

    def warning(message: str) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0, message, None, None)

    x_in_view0 = own.x0 + 30 - view0.offset                               # the same tape place seen in view 1
    records = [warning(f"page 2 @ 00:10.0, string 3, x={own.bar.x0 + 30:.0f}: [note] uncertain fret '3'"),
               warning(f"page 1 @ 00:00.0, string 3, x={x_in_view0:.0f}: [note] uncertain fret '3'"),
               warning("[page] something without a place")]
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held(records, pages, placed)
    levels = [(r.levelname, r.getMessage()[:40]) for r in caplog.records if r.name == "gp8tab.recognize"]
    assert [lv for lv, _ in levels] == ["WARNING", "INFO", "WARNING"], levels


def _without_barline(page: SimpleNamespace, bars: list, tape_x: float) -> list:
    """The view's bars as if it had missed the barline at tape x (its two bars read as one)."""
    sy = page.systems[0]
    k = next(i for i, (a, b) in enumerate(sy.barlines) if abs(a + page.offset - tape_x) < 3)
    sy.barlines = sy.barlines[:k] + sy.barlines[k + 1:]
    left, right = bars[k], bars[k + 1]
    wide = recognize.RawBar(page.index, 0, left.slot, left.x0, right.x1, left.events + right.events, [], [],
                            edge=left.edge or right.edge)
    sy.bars = sy.bars[:k] + [(left.x0, right.x1)] + sy.bars[k + 2:]
    return bars[:k] + [wide] + bars[k + 2:]


def test_bar_line_missed_in_one_view(caplog: pytest.LogCaptureFixture) -> None:
    """cr-p2 M4: view 2 misses the bar line at tape x 1750 and reads tape bars 3 and 4 as one. Bars match on both
    boundaries: the view with the bar line wins for that span (bar 3 from view 1, bar 4 from view 3), one located
    [page] WARNING names the bar line and both views; every tape bar is written once, in order."""
    pages = _tape(shift=800.0)
    page1, bars1 = pages[1]
    pages[1] = (page1, _without_barline(page1, bars1, 1750))
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        placed = tape.merge(pages)
    assert _frets(placed) == [[n, n + 1] for n in range(len(placed))]
    warned = [r.getMessage() for r in caplog.records]
    assert len(warned) == 1 and "[page]" in warned[0] and "bar line" in warned[0] and "view 2" in warned[0], warned


def test_bar_line_missed_where_no_other_view_has_both_bars(caplog: pytest.LogCaptureFixture) -> None:
    """When the other views cannot supply both bars, the wide reading is written, with the [page] WARNING."""
    pages = _tape()
    page1, bars1 = pages[1]
    pages[1] = (page1, _without_barline(page1, bars1, 1750))
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        placed = tape.merge(pages)
    assert [[n, n + 1] for n in (3, 4)] != _frets(placed)[3:5]
    assert any(p.page is page1 and p.x1 - p.x0 > 700 for p in placed)
    assert any("bar line" in r.getMessage() and "[page]" in r.getMessage() for r in caplog.records)
    assert not any("read differently" in r.getMessage() for r in caplog.records)       # one cause, one WARNING


def _marked(bar: recognize.RawBar, values: list[int]) -> None:
    for e, v in zip(bar.events, values):
        e.mark = recognize.RhythmMark(v)


def _same_bar(pages, tape_x: float) -> tuple:
    """The two RawBars (views 1 and 2) of the tape bar starting at tape_x."""
    a = next(b for b in pages[0][1] if not b.edge and abs(pages[0][0].offset + b.x0 - tape_x) < 2)
    b = next(b for b in pages[1][1] if not b.edge and abs(pages[1][0].offset + b.x0 - tape_x) < 2)
    return a, b


def test_reading_that_sums_to_the_meter_wins() -> None:
    """Lead / qa-glyph (bar 58): of two differing readings the one whose marks sum to the meter is written (here the
    later view's: the earlier one lost a flag, an 8th read as a whole), whatever the view order."""
    pages = _tape()
    a, b = _same_bar(pages, 1354)
    _marked(a, [1, 8])                   # view 1: '/1' (a lost flag) + 8th: 16 + 2 16ths
    _marked(b, [2, 4])                   # view 2: half + quarter (+ the quarter below): 16/16
    b.events.append(recognize.RawEvent(b.x0 + 60, "notes", [_note(9)], mark=recognize.RhythmMark(4)))
    a.events.append(recognize.RawEvent(a.x0 + 60, "notes", [_note(9)], mark=recognize.RhythmMark(4)))
    placed = tape.merge(pages, meter=(4, 4))
    hit = next(p for p in placed if abs(p.x0 - 1354) < 2)
    assert hit.bar is b


def test_reading_that_lost_a_note_never_wins() -> None:
    """Without meter evidence, the reading with more notes wins over one with fewer uncertain notes."""
    pages = _tape()
    a, b = _same_bar(pages, 1354)
    a.events = a.events[:1]                                         # view 1 lost a note, all sure
    for e in b.events:
        e.notes = [_note(n.fret, sure=False) for n in e.notes]     # view 2 read both, uncertain
    placed = tape.merge(pages)
    assert next(p for p in placed if abs(p.x0 - 1354) < 2).bar is b


def test_equal_readings_keep_the_view_with_more_graces(caplog: pytest.LogCaptureFixture) -> None:
    """ADR 0008 §1.2 step 6: a grace is not part of the reading (no difference, no WARNING); of two equal readings the
    view that confirmed more graces is written - here only the later one - and the earlier view on a tie."""
    for later_has_grace in (True, False):
        pages = _tape()
        a, b = _same_bar(pages, 1354)
        if later_has_grace:
            b.events[1].grace, b.events[1].grace_x = _note(1), b.events[1].x - 3
        with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
            placed = tape.merge(pages)
        assert next(p for p in placed if abs(p.x0 - 1354) < 2).bar is (b if later_has_grace else a)
    assert not caplog.records


def test_pick_strokes_are_part_of_the_reading(caplog: pytest.LogCaptureFixture) -> None:
    """Lead minor (b): the compared reading includes pick strokes: a stroke read in one view only is a difference."""
    pages = _tape()
    a, b = _same_bar(pages, 1354)
    a.events[0].stroke = "down"
    with caplog.at_level(logging.WARNING, logger="gp8tab.tape"):
        tape.merge(pages)
    assert any("read differently" in r.getMessage() for r in caplog.records)


def test_technique_warning_of_a_written_bar_is_kept_once(caplog: pytest.LogCaptureFixture) -> None:
    """cr-p2 minor (b): a [technique] WARNING at a place both views read is kept once, even when only the view whose
    bar is NOT written saw it; unlocated WARNINGs from every view are reported once."""
    from gp8tab import pipeline
    pages = _tape()
    placed = tape.merge(pages)
    view0, view1 = pages[0][0], pages[1][0]
    own = next(p for p in placed if p.page is view1)
    x_in_view0 = own.x0 + 30 - view0.offset

    def warning(message: str) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0, message, None, None)

    records = [warning(f"page 1 @ 00:00.0, x={x_in_view0:.0f}: [technique] 1 marks not converted (slide)"),
               warning(f"page 2 @ 00:10.0, x={own.bar.x0 + 30:.0f}: [technique] 1 marks not converted (slide)"),
               warning("[page] something without a place"), warning("[page] something without a place")]
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held(records, pages, placed)
    levels = [r.levelname for r in caplog.records if r.name == "gp8tab.recognize"]
    assert levels == ["WARNING", "INFO", "WARNING"], levels


def test_slash_top_warning_is_info(caplog: pytest.LogCaptureFixture) -> None:
    """Lead ruling (3): a 'taller than a digit' mark at the top of a strum slash the stems reader took (up-right of
    the slash's stem) is no lost fret: INFO. The same mark with no slash event near it stays a [note] WARNING."""
    from gp8tab import pipeline
    pages = _tape()
    view1, bars1 = pages[1]
    own = next(p for p in tape.merge(pages) if p.page is view1)
    bar = own.bar
    bar.events.append(recognize.RawEvent(bar.x0 + 100, "slash", []))
    placed = tape.merge(pages)

    def warning(x: float) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0,
                                 f"page 2 @ 00:10.0, string 3, x={x:.0f}: [note] fret-shaped mark 23x38 not read "
                                 f"(taller than a digit, read '9' 0.67)", None, None)

    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held([warning(bar.x0 + 100 + 0.8 * S), warning(bar.x0 + 100 + 1.4 * S),
                                warning(bar.x0 + 250)], pages, placed)
    # the slash head reaches SLASH_LEN_S (0.8 s) right of its stem, + 0.3 s: a mark 1.4 s right (the next event's fret,
    # cr-p2 R2-3) keeps its WARNING
    assert [r.levelname for r in caplog.records if r.name == "gp8tab.recognize"] == ["INFO", "WARNING", "WARNING"]


def test_rest_glyph_warning_is_info(caplog: pytest.LogCaptureFixture) -> None:
    """marlboro views 14-15: an 8th rest drawn between strings 2 and 3 is a 'taller than a digit' mark; the stems
    reader took it as a rest event at that x, so it is no lost fret: INFO."""
    from gp8tab import pipeline
    pages = _tape()
    view1, _ = pages[1]
    bar = next(p for p in tape.merge(pages) if p.page is view1).bar
    bar.events.append(recognize.RawEvent(bar.x0 + 200, "rest", []))
    placed = tape.merge(pages)
    record = logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0,
                               f"page 2 @ 00:10.0, string 3, x={bar.x0 + 205:.0f}: [note] fret-shaped mark 23x38 not "
                               f"read (taller than a digit, read '9' 0.67)", None, None)
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held([record], pages, placed)
    assert [r.levelname for r in caplog.records if r.name == "gp8tab.recognize"] == ["INFO"]



def test_parenthesis_warning_of_a_tie_that_was_read_is_info(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph (bar 73): 'parenthesis beside fret 1 not read' next to a written note that IS a tie destination (the
    other parenthesis carried it) is no lost tie: INFO. Without a tie read there it stays a [note] WARNING."""
    from gp8tab import pipeline
    pages = _tape()
    view1, _ = pages[1]
    bar = next(p for p in tape.merge(pages) if p.page is view1).bar
    tied = recognize.RawNote(4, 1, False, True, glyphs.Match("1", 0.95, "8", 0.5))      # string 2 (high e = 1)
    bar.events.append(recognize.RawEvent(bar.x0 + 150, "notes", [tied]))
    placed = tape.merge(pages)

    def warning(string: int, x: float) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0,
                                 f"page 2 @ 00:10.0, string {string}, x={x:.0f}: [note] parenthesis beside fret 1 not "
                                 f"read (tie/harmonic lost?)", None, None)

    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held([warning(2, bar.x0 + 165), warning(3, bar.x0 + 165)], pages, placed)
    assert [r.levelname for r in caplog.records if r.name == "gp8tab.recognize"] == ["INFO", "WARNING"]


def test_time_signature_piece_warning_is_info(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph (bar 1): pieces of the printed 4/4 chopped by line removal read as 'fret-shaped mark not read'; inside
    the x range of a time signature that was read they are no lost fret: INFO. Outside it the WARNING stays."""
    from gp8tab import pipeline
    pages = _tape()
    placed = tape.merge(pages)
    view0, _ = pages[0]

    def warning(x: float) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0,
                                 f"page 1 @ 00:00.0, string 3, x={x:.0f}: [note] fret-shaped mark 8x38 not read "
                                 f"(joined to a stem on its side)", None, None)

    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held([warning(170), warning(600)], pages, placed, {0: [(160.0, 190.0)]})
    assert [r.levelname for r in caplog.records if r.name == "gp8tab.recognize"] == ["INFO", "WARNING"]


def test_unread_fret_beside_a_tied_note_stays_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    """cr-p2 / lead: only a parenthesis message near a note whose tie was read is INFO (its own parenthesis, ~0.5 s
    away); a plain 'fret-shaped mark not read' 0.9 s right of the tied note on that string is a lost fret: it stays."""
    from gp8tab import pipeline
    pages = _tape()
    view1, _ = pages[1]
    bar = next(p for p in tape.merge(pages) if p.page is view1).bar
    tied = recognize.RawNote(4, 1, False, True, glyphs.Match("1", 0.95, "8", 0.5))      # string 2 (high e = 1)
    bar.events.append(recognize.RawEvent(bar.x0 + 150, "notes", [tied]))
    placed = tape.merge(pages)

    def warning(x: float, what: str) -> logging.LogRecord:
        return logging.LogRecord("gp8tab.recognize", logging.WARNING, __file__, 0,
                                 f"page 2 @ 00:10.0, string 2, x={x:.0f}: [note] {what}", None, None)

    records = [warning(bar.x0 + 150 + 0.9 * S, "fret-shaped mark 6x29 not read (joined to a stem on its side)"),
               warning(bar.x0 + 150 + 0.5 * S, "fret-shaped mark 6x29 not read (joined to a stem on its side)"),
               warning(bar.x0 + 150 + 0.5 * S, "parenthesis beside fret 1 not read (tie/harmonic lost?)"),
               warning(bar.x0 + 150 + 0.5 * S, "fret-shaped mark 10x40 not read (taller than a digit, read ')' 0.83)"),
               warning(bar.x0 + 150 + 0.9 * S, "parenthesis beside fret 1 not read (tie/harmonic lost?)")]
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        pipeline._release_held(records, pages, placed)
    assert [r.levelname for r in caplog.records if r.name == "gp8tab.recognize"] == [
        "WARNING", "WARNING", "INFO", "INFO", "WARNING"]
