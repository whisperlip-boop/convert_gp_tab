"""WP5b: per-bar rhythm resolution (ADR 0004 §3, architecture §4.4), D2 fills, meter vote; the in-scope video."""
import json
import logging
from pathlib import Path

import pytest

from conftest import load_fixture

from gp8tab import glyphs, pipeline, rhythm
from gp8tab.model import Bar, Beat, Note
from gp8tab.recognize import RawBar, RawChord, RawEvent, RawNote, RhythmMark

LEN16 = {1: 16, 2: 8, 4: 4, 8: 2, 16: 1}


def beat_len(b: Beat) -> int:
    base = LEN16[b.value]
    return base + (base // 2 if b.dots >= 1 else 0) + (base // 4 if b.dots == 2 else 0)


def onsets(bar: Bar) -> list[tuple[int, Beat]]:
    out, t = [], 0
    for b in bar.beats:
        out.append((t, b))
        t += beat_len(b)
    return out


SUMMER = load_fixture("summer") or {"pages": []}       # absent (public checkout): the fixture test skips
SURE = glyphs.Match("0", 1.0, "", 0.0)


def beat_tokens(b: Beat) -> tuple[str, ...]:
    """6 fret tokens high e -> low E as in tests/fixtures/<video>.json ('-' none, 'X' dead, '(n)' tie destination)."""
    tokens = ["-"] * 6
    for n in b.notes:
        mark = "X" if n.dead else str(n.fret)
        tokens[5 - n.string] = f"({mark})" if n.tie_dest else mark
    return tuple(tokens)


def test_full_video_score(scan_result, caplog) -> None:
    scan, _ = scan_result
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        score = pipeline.score_from_scan("t", scan, lambda f, m: None)
    assert len(score.bars) == 130
    assert all(sum(beat_len(b) for b in bar.beats) == 16 for bar in score.bars)

    # fixtures (tests/fixtures/summer.json): bars are in page order, 2 per page, every page played once; onsets of
    # notes and rests, frets, and chord names at their onsets
    for fp in SUMMER["pages"]:
        page = next(p for p in scan.pages if p.first_frame <= fp["frame"] <= p.last_frame)
        for slot, exp in enumerate(fp["bars"]):
            bar = score.bars[2 * page.index + slot]
            got = [(t, beat_tokens(b)) for t, b in onsets(bar)]
            want = [(e["onset"], tuple(e["frets"])) for e in exp["events"]]
            assert got == want, (fp["t"], slot, got)
            assert [(c, t) for t, b in onsets(bar) if (c := b.chord)] == [tuple(c) for c in exp["chords"]], fp["t"]

    # every tie destination has an origin on the same string earlier on
    last: dict[int, Note] = {}
    for bar in score.bars:
        for b in bar.beats:
            for n in b.notes:
                if n.tie_dest:
                    assert last[n.string].tie_origin
                last[n.string] = n

    chords = [b.chord for bar in score.bars for b in bar.beats if b.chord]
    assert chords and not any("?" in c for c in chords)
    warned_bars = sorted({r.getMessage().split(":")[0] for r in caplog.records if r.getMessage().startswith("Bar ")})
    print("WARNING bars:", len(warned_bars), warned_bars)


AT = "page 3 @ 00:12.0"
WHERE = f"Bar 7 ({AT})"


def _ev(x: float, value: int | None, kind: str = "notes", fret: int | None = 3, dots: int = 0, string: int = 1,
        fixed: bool = False, confidence: float = 1.0, muted: bool = False) -> RawEvent:
    notes = [RawNote(string, fret, False, False, SURE)] if kind == "notes" and fret is not None else []
    return RawEvent(x, kind, notes, muted, None, RhythmMark(value, dots, None, kind == "rest", confidence, fixed))


def _bar(events: list[RawEvent], x0: float = 0, x1: float = 1600, chords: list | None = None) -> RawBar:
    return RawBar(0, 0, 0, x0, x1, events, chords or [], [])


def _lengths(bar: Bar) -> list[tuple[int, int, tuple[str, ...]]]:
    return [(b.value, b.dots, beat_tokens(b)) for b in bar.beats]


def _total(bar: Bar) -> int:
    return sum(beat_len(b) for b in bar.beats)


def _rhythm_warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING and "[rhythm]" in r.getMessage()]


def test_printed_values_that_fill_the_bar_are_kept(caplog) -> None:
    """ADR 0004 §3a: all marked and summing -> accepted as printed (spacing plays no part), no WARNING."""
    events = [_ev(100, 4), _ev(150, 8, "rest", None), _ev(900, 8), _ev(1000, 2, fret=5)]   # uneven spacing on purpose
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert len(bars) == 1 and bars[0].source == "marks" and bars[0].time_sig == (4, 4)
    assert [(v, d) for v, d, _ in _lengths(bars[0])] == [(4, 0), (8, 0), (8, 0), (2, 0)]
    assert _rhythm_warnings(caplog) == []
    assert [e.length for e in events] == [4, 2, 2, 8]


def test_unrepresentable_length_is_tied_and_sums() -> None:
    """Spacing mode can give lengths like 5 (on a 100 px grid, gaps 500 and 100): written as tied notes."""
    events = [_ev(0, None, fret=9), _ev(500, None, fret=7), _ev(600, None, fret=5)]
    bars = rhythm.to_bars(_bar(events), (4, 4), None, 7, AT, grid=100.0)
    assert _total(bars[0]) == 4 * bars[0].time_sig[0] * 4 // bars[0].time_sig[1]
    tied = [b for b in bars[0].beats if b.notes and b.notes[0].fret == 9]
    assert len(tied) == 2 and tied[0].notes[0].tie_origin and tied[1].notes[0].tie_dest


def test_unmarked_event_takes_the_value_that_fills_the_bar_at_least_spacing_cost(caplog) -> None:
    """ADR 0004 §3b: the missing value makes the sum exact; spacing (u = 100 px per 16th) picks among candidates."""
    events = [_ev(0, 4), _ev(400, None), _ev(800, 4), _ev(1200, 4)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert [v for v, _, _ in _lengths(bars[0])] == [4, 4, 4, 4] and bars[0].source == "solved"
    assert len(_rhythm_warnings(caplog)) <= 1


def test_edit_touches_the_low_confidence_mark_and_never_a_fixed_one(caplog) -> None:
    """ADR 0004 §3c: one beam too many on the uncertain mark (8 where spacing says 4) -> edited; fixed marks stay."""
    events = [_ev(0, 2, fixed=True), _ev(800, 4), _ev(1200, 8, confidence=0.4)]   # 8 + 4 + 2 = 14 of 16
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert [v for v, _, _ in _lengths(bars[0])] == [2, 4, 4]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and text[0].startswith("[rhythm] " + WHERE) and "x=1200" in text[0]


def test_confident_eighths_at_double_spacing_are_not_doubled(caplog) -> None:
    """Lead C1 (rule c2 removed): 8ths drawn at quarter spacing stay 8ths; the bar gets the shortfall rest."""
    events = [_ev(0, 8), _ev(400, 8), _ev(800, 8), _ev(1200, 8)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert [b.value for b in bars[0].beats if b.notes] == [8, 8, 8, 8]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "rest inserted" in text[0] and "doubled" not in text[0]


def test_shortfall_inserts_one_rest_at_the_overlong_gap(caplog) -> None:
    """Case 2: no edit of <= 2 steps and no scale fits 9 of 16 -> printed values kept, one rest of 7 (a
    double-dotted quarter) after the event whose gap is over-long (x=100: 1100 px for a quarter)."""
    events = [_ev(0, 16), _ev(100, 4, fret=5), _ev(1200, 4, fret=7)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert [(b.value, b.dots, bool(b.notes)) for b in bars[0].beats] == [(16, 0, True), (4, 0, True), (4, 2, False),
                                                                        (4, 0, True)]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "rest inserted after x=100" in text[0]


def test_excess_falls_back_to_spacing(caplog) -> None:
    """Case c4: confident marks summing to more than the bar and to no plain meter -> spacing mode, one WARNING."""
    events = [_ev(0, 2), _ev(400, 2), _ev(800, 2), _ev(1200, 2)]          # 4 halves = 64/32: no plain meter
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert bars[0].source == "spacing" and [beat_len(b) for b in bars[0].beats] == [4, 4, 4, 4]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "spacing" in text[0]


def test_video_without_tab_rhythm_uses_spacing_with_a_warning_per_bar(caplog) -> None:
    """interstellar until WP5c: no marks -> one onset per column on the video's grid (one step = a 16th); the bar
    takes the smallest plain meter that holds it as its own time signature; one WARNING per bar."""
    events = [_ev(0, None), _ev(200, None), _ev(400, None), _ev(800, None)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1200), (4, 4), None, 7, AT, grid=100.0)
    assert bars[0].source == "spacing" and bars[0].time_sig == (3, 4)
    assert [beat_len(b) for b in bars[0].beats] == [2, 2, 4, 4]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "meter estimated from spacing: 3/4" in text[0]


def test_empty_bar_is_whole_rest(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        bars = rhythm.to_bars(_bar([]), (4, 4), 100.0, 7, AT)
    assert [(b.value, b.notes) for b in bars[0].beats] == [(1, [])] and bars[0].source == "empty"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("empty" in r.getMessage() for r in caplog.records)


def test_chord_only_bar_keeps_chord_on_whole_rest() -> None:
    raw = _bar([], chords=[RawChord(10, "Em", 1.0)])
    bars = rhythm.to_bars(raw, (4, 4), 100.0, 7, AT)
    assert [(b.value, b.notes, b.chord) for b in bars[0].beats] == [(1, [], "Em")]


def test_close_events_in_spacing_mode_are_never_merged() -> None:
    """Lead C2: two columns 2 px apart are still two onsets (each at least one grid step); no fret is lost."""
    events = [_ev(0, None, fret=2), _ev(2, None, fret=3, string=2), _ev(600, None, fret=4)]
    bars = rhythm.to_bars(_bar(events, x1=1200), (4, 4), None, 7, AT, grid=100.0)
    assert [[n.fret for n in b.notes if not n.tie_dest] for b in bars[0].beats if b.notes][:3] == [[2], [3], [4]]


def test_three_four_meter() -> None:
    bars = rhythm.to_bars(_bar([_ev(0, 4), _ev(400, 2, fixed=True)]), (3, 4), 100.0, 7, AT)
    assert bars[0].time_sig == (3, 4) and _total(bars[0]) == 12


def test_span_bar_is_cut_at_the_meter_with_the_column_opening_bar_two(caplog) -> None:
    """Architecture §4.4 multi-bar spans (mishiranu's hidden bar lines): a span-2 bar summing to 2 x meter is cut at
    16; the event on the boundary opens bar 2; a note crossing it is tied over."""
    events = [_ev(0, 2), _ev(800, 4), _ev(1200, 4, fret=5), _ev(1600, 1, fret=7, string=0)]   # 8 + 4 + 4 | 16
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=3200), (4, 4), 100.0, 7, AT, span=2)
    assert len(bars) == 2 and [_total(b) for b in bars] == [16, 16]
    assert beat_tokens(bars[1].beats[0])[5] == "7"                          # the chord column opens bar 2
    assert not [t for t in _rhythm_warnings(caplog) if "position" in t]


def test_span_bar_note_crossing_the_cut_is_tied() -> None:
    events = [_ev(0, 2), _ev(800, 4), _ev(1200, 2, fret=5), _ev(2000, 2, fret=7, dots=1)]   # 8 + 4 + 8 + 12 = 32
    bars = rhythm.to_bars(_bar(events, x1=3200), (4, 4), 100.0, 7, AT, span=2)
    assert [_total(b) for b in bars] == [16, 16]
    last, first = bars[0].beats[-1], bars[1].beats[0]
    assert last.notes[0].fret == 5 and last.notes[0].tie_origin and first.notes[0].tie_dest


def test_span_bar_whose_marks_fill_one_meter_is_one_wide_bar(caplog) -> None:
    """Lead C1: the geometric span is only a hypothesis; marks summing to one meter make one (wide) bar, silently
    (INFO "wide bar, one measure") - mishiranu's double-spaced pages."""
    events = [_ev(x, 8) for x in range(0, 3200, 400)]
    with caplog.at_level(logging.INFO, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=3200), (4, 4), 100.0, 7, AT, span=2)
    assert len(bars) == 1 and [b.value for b in bars[0].beats] == [8] * 8
    assert _rhythm_warnings(caplog) == [] and any("wide bar, one measure" in r.getMessage() for r in caplog.records)


def test_span_bar_not_summing_is_split_by_position(caplog) -> None:
    events = [_ev(0, 4), _ev(400, 4), _ev(1600, 4)]                      # 12/16: neither 16 nor 32
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=3200), (4, 4), 100.0, 7, AT, span=2)
    assert len(bars) == 2 and [_total(b) for b in bars] == [16, 16]
    assert any("split by position" in t for t in _rhythm_warnings(caplog))


def test_fill_slashes_copies_the_chord_and_ties_repeat_the_previous_event(caplog) -> None:
    """D2: a slash copies the latest chord column's frets (ties cleared); a muted slash writes them dead; a slash
    with no earlier chord is a rest + WARNING; a stem-only tie repeats the previous event's frets as tie
    destinations."""
    chord = RawEvent(0, "notes", [RawNote(s, f, False, s == 2, SURE) for s, f in ((0, 3), (1, 2), (2, 0))],
                     mark=RhythmMark(8))
    early = RawEvent(0, "slash", [], mark=RhythmMark(8))
    bars = [_bar([early]), _bar([chord, RawEvent(400, "slash", [], mark=RhythmMark(8)),
                                 RawEvent(600, "slash", [], True, mark=RhythmMark(8)),
                                 RawEvent(800, "tie", [], mark=RhythmMark(4))])]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        counts = rhythm.fill_slashes(bars, lambda bar, x: f"page 1 @ 00:01.0, x={x:.0f}")
    _, slash, muted, tie = bars[1].events
    assert [(n.string, n.fret, n.tie_dest, n.dead) for n in slash.notes] == [(0, 3, False, False), (1, 2, False, False),
                                                                             (2, 0, False, False)]
    assert all(n.dead for n in muted.notes) and [n.fret for n in muted.notes] == [3, 2, 0]
    assert all(n.tie_dest for n in tie.notes) and [n.fret for n in tie.notes] == [3, 2, 0]
    assert bars[0].events[0].kind == "rest" and any("no chord before" in r.getMessage() for r in caplog.records)
    assert counts == {"slash": 1, "muted": 1, "tie": 1, "rest": 1}


def test_vote_meter(caplog) -> None:
    """ADR 0004 §2: the mode of fully marked bar sums (>= 5 bars, >= 60 %); else 4/4 with a WARNING."""
    three = [_bar([_ev(0, 4), _ev(400, 2)]) for _ in range(5)] + [_bar([_ev(0, 1)])]
    assert rhythm.vote_meter(three) == (3, 4)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        assert rhythm.vote_meter(three[:3]) == (4, 4)
    assert any("4/4" in r.getMessage() for r in caplog.records)


def test_spacing_unit_needs_linear_spacing() -> None:
    linear = [_bar([_ev(0, 4), _ev(400, 4), _ev(800, 4), _ev(1200, 4)]) for _ in range(4)]
    assert rhythm.spacing_unit(linear) == pytest.approx(100.0)
    skewed = [_bar([_ev(0, 4), _ev(100 * k, 4), _ev(800 * k, 4), _ev(1200 * k, 4)]) for k in (1, 2, 3, 4)]
    assert rhythm.spacing_unit(skewed) is None


def test_more_events_than_sixteenths_keep_every_fret_in_spacing_mode(caplog) -> None:
    """interstellar 12/8 pages (lead C2): 24 sequential columns are 24 onsets in one 24-step bar (12/8 or 6/4 by
    grouping; this pattern repeats every 10 columns, so the grouping rule decides 6/4 with a WARNING)."""
    events = [_ev(40 * k, None, fret=k % 5, string=k % 2 * 3) for k in range(24)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=40.0)
    assert bars[0].time_sig == (6, 4) and len([b for b in bars[0].beats if b.notes]) == 24
    written = [(n.string, n.fret) for b in bars[0].beats for n in b.notes if not n.tie_dest]
    assert written == [(e.notes[0].string, e.notes[0].fret) for e in events]
    assert len(_rhythm_warnings(caplog)) == 1


def test_split_by_position_cuts_at_the_hiding_column_with_one_warning_per_bar(caplog) -> None:
    """Architect (WP5b minors 1, 2): a span bar whose marks do not sum is cut at the hiding fret column (not at
    width / m), and each printed bar gets exactly one [rhythm] WARNING, which names the split."""
    chord = RawEvent(1400, "notes", [RawNote(s, 0, False, False, SURE) for s in range(6)], mark=RhythmMark(4))
    events = [_ev(0, 4), _ev(400, 4), _ev(1000, 4), chord, _ev(2000, 4)]          # 20 of 32: no exact reading
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=3200), (4, 4), 100.0, 7, AT, span=2, cuts=[1400])
    assert len(bars) == 2 and [_total(b) for b in bars] == [16, 16]
    assert len(bars[1].beats[0].notes) == 6                                    # the column opens bar 2
    text = _rhythm_warnings(caplog)
    assert len(text) == 2 and all("split by position" in t for t in text)


def test_fill_slashes_skips_a_dead_column() -> None:
    """Architect (WP5b minor 3): D2 copies the latest sounding chord; an all-X mute column is not it."""
    chord = RawEvent(0, "notes", [RawNote(s, 2, False, False, SURE) for s in (0, 1)], mark=RhythmMark(4))
    mute = RawEvent(200, "notes", [RawNote(s, 0, True, False, SURE) for s in (0, 1, 2)], mark=RhythmMark(4))
    slash = RawEvent(400, "slash", [], mark=RhythmMark(4))
    rhythm.fill_slashes([_bar([chord, mute, slash])], lambda bar, x: f"x={x}")
    assert [(n.fret, n.dead) for n in slash.notes] == [(2, False), (2, False)]


# --- WP5b round 1 (cr-rhythm M1-M6, lead decisions M7/M8, minors) -------------------------------------------------
def test_d2_keeps_dead_strings_and_ties_copy_them() -> None:
    """M1: an X string in the copied chord stays dead in the slash and in the stem-only tie."""
    chord = RawEvent(0, "notes", [RawNote(0, 3, False, False, SURE), RawNote(1, 0, True, False, SURE),
                                  RawNote(2, 2, False, False, SURE)], mark=RhythmMark(4))
    slash, tie = RawEvent(200, "slash", [], mark=RhythmMark(4)), RawEvent(400, "tie", [], mark=RhythmMark(4))
    rhythm.fill_slashes([_bar([chord, slash, tie])], lambda bar, x: f"x={x}")
    assert [(n.string, n.dead) for n in slash.notes] == [(0, False), (1, True), (2, False)]
    assert [(n.string, n.dead, n.tie_dest) for n in tie.notes] == [(0, False, True), (1, True, True), (2, False, True)]


def test_whole_and_fixed_values_do_not_vote() -> None:
    """M2: 5 bars of quarter + half (12) and 4 bars of one whole note vote 3/4."""
    bars = [_bar([_ev(0, 4), _ev(400, 2)]) for _ in range(5)] + [_bar([_ev(0, 1)]) for _ in range(4)]
    assert rhythm.vote_meter(bars) == (3, 4)


def test_confident_quarters_in_a_half_empty_bar_stay(caplog) -> None:
    """M3: two confident quarters at x=0 and 400 (u=100) are not edited to halves: shortfall rest + WARNING."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar([_ev(0, 4), _ev(400, 4)]), (4, 4), 100.0, 7, AT)
    assert [(b.value, bool(b.notes)) for b in bars[0].beats] == [(4, True), (4, True), (2, False)]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "rest inserted at the bar end" in text[0] and "tuplets are not read" in text[0]


def test_four_confident_quarters_in_three_four_keep_their_values(caplog) -> None:
    """Case c4: an excess of confident marks keeps the printed values; the bar is written in its own plain meter."""
    events = [_ev(0, 4), _ev(400, 4), _ev(800, 4), _ev(1200, 4)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (3, 4), 100.0, 7, AT)
    assert [b.value for b in bars[0].beats] == [4, 4, 4, 4] and bars[0].time_sig == (4, 4)
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "meter change or misread" in text[0] and "written as 4/4" in text[0]


def test_dense_bar_on_one_string_keeps_every_onset_in_order() -> None:
    """24 sequential notes on one string: 24 onsets in order, never two at once."""
    events = [_ev(40 * k, None, fret=k % 13, string=1) for k in range(24)]
    bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=40.0)
    assert [n.fret for b in bars[0].beats for n in b.notes if not n.tie_dest] == [k % 13 for k in range(24)]
    assert all(len(b.notes) <= 1 for b in bars[0].beats)


def test_a_bar_longer_than_any_plain_meter_keeps_the_video_meter(caplog) -> None:
    """Lead (round 3): 28 columns fit no plain meter: the bar keeps the video's meter, durations scaled from spacing
    (every note kept, in 32nds), with a WARNING - never an invented meter like 7/4."""
    events = [_ev(20 * k, None, fret=5, string=1) for k in range(28)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=20.0)
    assert bars[0].time_sig == (4, 4) and _sum32(bars[0]) == 32
    assert len([b for b in bars[0].beats if b.notes and not b.notes[0].tie_dest]) == 28
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "bar length could not be determined" in text[0]


@pytest.mark.parametrize("dx", [-2, 2])
def test_split_by_position_finds_the_hiding_column_without_cuts(dx: int) -> None:
    """M5: without System.span_cuts the >= 5-string column nearest the boundary (within 0.15 bar width) opens bar 2."""
    chord = RawEvent(1600 + dx, "notes", [RawNote(s, 0, False, False, SURE) for s in range(6)], mark=RhythmMark(4))
    bars = rhythm.to_bars(_bar([_ev(0, 4), chord, _ev(2000, 4)], x1=3200), (4, 4), 100.0, 7, AT, span=2)
    assert len(bars[1].beats[0].notes) == 6


def test_pickup_rest_goes_before_the_first_event(caplog) -> None:
    """M7: a pickup quarter printed at the right end of a short first bar is written after a leading rest."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar([_ev(1200, 4)]), (4, 4), 100.0, 7, AT, pads=(0.0, 0.0))
    assert [(b.value, b.dots, bool(b.notes)) for b in bars[0].beats] == [(2, 1, False), (4, 0, True)]
    assert "before the first event" in _rhythm_warnings(caplog)[0]


def test_printed_32nds_are_written_as_32nds_silently(caplog) -> None:
    """M8: a correctly marked bar with 32nds resolves from its marks, without WARNING, with 32nd beats."""
    events = [_ev(0, 32), _ev(50, 32), _ev(100, 16, fret=5), _ev(200, 8), _ev(400, 4), _ev(800, 2)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert bars[0].source == "marks" and _rhythm_warnings(caplog) == []
    assert [b.value for b in bars[0].beats][:2] == [32, 32]


def test_a_fixed_value_is_never_changed(caplog) -> None:
    """Lead C1: no scaling; a fixed ring value stays, the bar gets the shortfall rule."""
    events = [_ev(0, 2, fixed=True), _ev(800, 8), _ev(1200, 8)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert [(b.value, b.dots) for b in bars[0].beats if b.notes] == [(2, 0), (8, 0), (8, 0)]
    assert "rest inserted" in _rhythm_warnings(caplog)[0]


def test_each_final_bar_of_a_split_is_named_by_its_own_number(caplog) -> None:
    events = [_ev(0, 4), _ev(400, 4), _ev(1600, 4)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        rhythm.to_bars(_bar(events, x1=3200), (4, 4), 100.0, 7, AT, span=2)
    text = _rhythm_warnings(caplog)
    assert [t.split(" (")[0] for t in text] == ["[rhythm] Bar 7", "[rhythm] Bar 8"]


def test_empty_bar_with_unread_marks_warns(caplog) -> None:
    """qa M1: a bar with no event but unread mark-sized ink is not silently empty."""
    raw = RawBar(0, 0, 0, 0, 1600, [], [], [1028.0])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(raw, (4, 4), 100.0, 7, AT)
    assert [(b.value, b.notes) for b in bars[0].beats] == [(1, [])]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "unread marks at x=1028" in text[0]

def test_the_resolved_span_is_recorded_for_the_fixture_compare() -> None:
    """A geometric span-2 bar whose marks fill one meter is one bar; RawBar.span says so (fixture_cmp counts bars by
    it, not by the staff geometry)."""
    raw = _bar([_ev(x, 8) for x in range(0, 3200, 400)], x1=3200)
    rhythm.to_bars(raw, (4, 4), 100.0, 7, AT, span=2)
    assert raw.span == 1
    raw2 = _bar([_ev(0, 2), _ev(800, 4), _ev(1200, 4, fret=5), _ev(1600, 1, fret=7, string=0)], x1=3200)
    rhythm.to_bars(raw2, (4, 4), 100.0, 7, AT, span=2)
    assert raw2.span == 2



def test_spacing_bar_in_a_marked_video_keeps_the_video_meter(caplog) -> None:
    """cr-rhythm round 3 / lead: in a video with rhythm marks a bar falling back to spacing uses the video meter when
    its columns fit: four 8ths + an unread half in 4/4 stay 4/4 with the half long."""
    events = [_ev(x, None) for x in (0, 200, 400, 600, 800)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT, free_meter=False)
    assert bars[0].time_sig == (4, 4) and [beat_len(b) for b in bars[0].beats] == [2, 2, 2, 2, 8]
    assert "meter estimated" not in _rhythm_warnings(caplog)[0]


def test_uneven_gaps_without_a_grid_never_invent_a_meter(caplog) -> None:
    """cr-rhythm round 3 minor: x 0/10/20/30/800 without a video grid gave 21/4; now the video meter, scaled."""
    events = [_ev(x, None, fret=k) for k, x in enumerate((0, 10, 20, 30, 800))]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events), (4, 4), None, 7, AT)
    assert bars[0].time_sig in {(2, 4), (3, 4), (4, 4), (5, 4), (6, 4), (6, 8), (12, 8)}
    assert [n.fret for b in bars[0].beats for n in b.notes if not n.tie_dest] == [0, 1, 2, 3, 4]


# --- 12/8 vs 6/4 by grouping (cr-rhythm round 3 addendum, lead) -----------------------------------------------------
def _cols(xs: list[float], strings: list[int] | None = None) -> list[RawEvent]:
    strings = strings or [1] * len(xs)
    return [_ev(x, None, fret=3, string=s) for x, s in zip(xs, strings)]


def test_six_quarters_are_six_four(caplog) -> None:
    """6 evenly spaced columns over 24 steps (quarters): onsets on a quarter pulse, not a dotted-quarter one -> 6/4."""
    bars = rhythm.to_bars(_bar(_cols([40 * 4 * k for k in range(6)]), x1=1000), (4, 4), None, 7, AT, grid=40.0)
    assert bars[0].time_sig == (6, 4)


def test_four_dotted_quarters_are_twelve_eight() -> None:
    bars = rhythm.to_bars(_bar(_cols([40 * 6 * k for k in range(4)]), x1=1000), (4, 4), None, 7, AT, grid=40.0)
    assert bars[0].time_sig == (12, 8)


def test_even_sixteenths_repeating_every_six_are_twelve_eight() -> None:
    """interstellar's 12/8 pages: 24 even 16ths whose string pattern repeats every 6 columns (a dotted quarter)."""
    pattern = [0, 3, 2, 1, 2, 3]
    bars = rhythm.to_bars(_bar(_cols([40 * k for k in range(24)], pattern * 4), x1=1000), (4, 4), None, 7, AT,
                          grid=40.0)
    assert bars[0].time_sig == (12, 8)


def test_undecidable_grouping_follows_the_neighbour_else_six_four(caplog) -> None:
    events = _cols([40 * k for k in range(24)])                     # one string throughout: no grouping evidence
    bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=40.0, neighbour=(12, 8))
    assert bars[0].time_sig == (12, 8)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(_cols([40 * k for k in range(24)]), x1=1000), (4, 4), None, 8, AT, grid=40.0)
    assert bars[0].time_sig == (6, 4) and "grouping undecided" in _rhythm_warnings(caplog)[0]


def test_unread_chords_in_a_marked_video_keep_the_video_meter() -> None:
    """cr-rhythm addendum (1): a bar with no readable mark in a 4/4 marks video (two unread half-note chords) is not
    turned into 3/4: spacing keeps the video meter when the columns fit."""
    events = [_ev(0, None), _ev(800, None, fret=5)]
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT, free_meter=False)
    assert bars[0].time_sig == (4, 4) and [beat_len(b) for b in bars[0].beats] == [8, 8]


def test_bass_notes_on_a_dotted_quarter_pulse_make_twelve_eight() -> None:
    """interstellar p13 (t~148 s): 24 even 16ths; the figure repeats only every 12 columns, but the bass string
    (lowest of the bar) sounds on columns 0, 6, 12, 18 - a dotted-quarter pulse -> 12/8."""
    one = [[(0, 1), (3, 2)], [(2, 2)], [(1, 3)], [(2, 2)], [(5, 0)], [(2, 2)],
           [(0, 1)], [(2, 2)], [(3, 2)], [(2, 2)], [(1, 3)], [(2, 2)]]
    events = [RawEvent(33 * k, "notes", [RawNote(s, f, False, False, SURE) for s, f in col], mark=RhythmMark(None))
              for k, col in enumerate(one * 2)]
    bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=33.0)
    assert bars[0].time_sig == (12, 8)


def test_longer_gaps_after_each_dotted_quarter_make_twelve_eight() -> None:
    """interstellar p17 (scan): the bass sounds only on columns 0 and 12, but the gap after every 6th column is
    longer (44 vs 32 px): with the bass these accents fall on a dotted-quarter pulse -> 12/8."""
    one = [(0, 1), (5, 0), (4, 1), (3, 2), (2, 2), (3, 2), (4, 1), (3, 2), (5, 0), (3, 2), (4, 1), (3, 2)]
    xs, x = [], 0.0
    for k in range(24):
        xs.append(x)
        x += 44 if k % 6 == 5 else 32
    events = [RawEvent(xs[k], "notes", [RawNote(*one[k % 12], False, False, SURE)], mark=RhythmMark(None))
              for k in range(24)]
    bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=32.0)
    assert bars[0].time_sig == (12, 8)



def _sum32(bar: Bar) -> float:
    return sum(32 / b.value * {0: 1, 1: 1.5, 2: 1.75}[b.dots] for b in bar.beats)


def test_more_onsets_than_32nds_take_a_longer_plain_meter(caplog) -> None:
    """Lead: no bar is written overfull. 40 onsets cannot each get a 32nd in 4/4 (32): the bar takes the smallest
    plain meter that holds them (5/4 = 40 32nds), with a WARNING."""
    events = [_ev(20 * k, None, fret=5, string=1) for k in range(40)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=20.0)
    assert bars[0].time_sig == (5, 4) and _sum32(bars[0]) == 40
    assert len([b for b in bars[0].beats if b.notes and not b.notes[0].tie_dest]) == 40
    assert len(_rhythm_warnings(caplog)) == 1


def test_onsets_beyond_any_plain_meter_are_merged_with_a_warning(caplog) -> None:
    """60 onsets: no plain meter holds them at a 32nd each (6/4 = 48): the 12 excess onsets at the densest spot are
    played with their neighbour, named in the bar's one WARNING; the bar is not overfull."""
    events = [_ev(10 * k, None, fret=k % 13, string=k % 6) for k in range(60)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=10.0)
    assert _sum32(bars[0]) == bars[0].time_sig[0] * 32 // bars[0].time_sig[1]
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "12 onsets played together with a neighbour" in text[0]


def test_merged_onsets_on_one_string_name_every_note_not_written(caplog) -> None:
    """cr-rhythm (a8ee7ef): 60 onsets on one string past 6/4: the 12 merged notes share a string with the onset they
    join, so they cannot be written; the bar's WARNING names each of them (string and fret)."""
    events = [_ev(10 * k, None, fret=k % 13, string=1) for k in range(60)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=10.0)
    written = len([n for b in bars[0].beats for n in b.notes if not n.tie_dest])
    text = _rhythm_warnings(caplog)
    assert written == 48 and len(text) == 1
    assert text[0].count("string 5 fret") == 12 and "not written" in text[0]


def test_uncertain_chord_is_written_as_read_and_flagged() -> None:
    """Lead (WP7 7.2): an uncertain chord name is written as read; Beat.chord_uncertain feeds the counts and list."""
    from gp8tab.annotations import Chord
    raw = _bar([_ev(10, 8), _ev(400, 8)], chords=[Chord(10, "Dm", 0.6, True), Chord(400, "G", 1.0)])
    beats = [b for b in rhythm.to_bars(raw, (4, 4), 100.0, 7, AT)[0].beats if b.chord]
    assert [(b.chord, b.chord_uncertain) for b in beats] == [("Dm", True), ("G", False)]


def _lengths16(bar: Bar) -> list[float]:
    return [16 / b.value * (1.5 if b.dots else 1) for b in bar.beats]


def test_held_12_8_gives_12_steps_eighth_notes(caplog) -> None:
    """Lead ruling (F-72a): under a time signature read earlier, a spacing-mode bar keeps it; its grid step takes the
    note value that fills the bar: 12 steps under 12/8 are 8ths (interstellar bars 155-193), no WARNING about the
    meter."""
    events = [_ev(50 * k + 25, None, fret=k % 5) for k in range(12)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=600), (12, 8), None, 7, AT, grid=50.0, free_meter=True, held=True)
    assert bars[0].time_sig == (12, 8) and _lengths16(bars[0]) == [2.0] * 12
    assert not [m for m in _rhythm_warnings(caplog) if "meter change" in m]


def test_held_12_8_gives_24_steps_sixteenths() -> None:
    events = [_ev(40 * k, None, fret=k % 5, string=k % 2 * 3) for k in range(24)]
    bars = rhythm.to_bars(_bar(events, x1=1000), (12, 8), None, 7, AT, grid=40.0, free_meter=True, held=True)
    assert bars[0].time_sig == (12, 8) and _lengths16(bars[0]) == [1.0] * 24


def test_held_3_4_gives_6_steps_eighths_and_uneven_steps_proportional() -> None:
    """6 steps under 3/4 are 8ths; uneven gaps keep their proportions (steps 1, 2, 1, 2 under 12/8 = 8th, quarter,
    8th, quarter + the last event's room: interstellar bar 155's 2:4:2:4)."""
    events = [_ev(50 * k + 25, None, fret=k % 5) for k in range(6)]
    bars = rhythm.to_bars(_bar(events, x1=300), (3, 4), None, 7, AT, grid=50.0, free_meter=True, held=True)
    assert bars[0].time_sig == (3, 4) and _lengths16(bars[0]) == [2.0] * 6
    events = [_ev(x, None, fret=3) for x in (25, 75, 175, 225)]
    bars = rhythm.to_bars(_bar(events, x1=325), (12, 8), None, 7, AT, grid=50.0, free_meter=True, held=True)
    assert bars[0].time_sig == (12, 8) and _lengths16(bars[0]) == [4.0, 8.0, 4.0, 8.0]


def test_held_meter_overflowed_even_at_32nds_takes_the_bars_own_meter_with_a_warning(caplog) -> None:
    """Only columns that overflow the held meter at a 32nd step change the meter, with the question in the bar's one
    WARNING (here 30 steps under 3/4 = 24 32nds: the bar takes 12/8 by its spacing)."""
    events = [_ev(40 * k + 20, None, fret=k % 5) for k in range(30)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1200), (3, 4), None, 7, AT, grid=40.0, free_meter=True, held=True)
    text = _rhythm_warnings(caplog)
    assert bars[0].time_sig != (3, 4) and len(text) == 1 and "without a time signature?" in text[0]


def test_held_meter_does_not_change_a_marked_video() -> None:
    """In a video with rhythm marks (free_meter False) the spacing-mode bar keeps its 16th grid (unchanged)."""
    events = [_ev(50 * k + 25, None, fret=k % 5) for k in range(6)]
    bars = rhythm.to_bars(_bar(events, x1=300), (3, 4), None, 7, AT, grid=50.0, free_meter=False, held=True)
    assert bars[0].time_sig == (3, 4) and _lengths16(bars[0])[:5] == [1.0] * 5

def test_an_undotted_whole_fills_the_bar_a_dotted_whole_is_six_quarters() -> None:
    """A whole note or rest fills the bar whatever the meter; a dotted whole is 48 32nds (a ringed note alone in a 12/8
    bar, architect WP7 minor), not 1.5 bars."""
    assert rhythm.mark_length(RhythmMark(1), 24) == 24
    assert rhythm.mark_length(RhythmMark(1, 1), 48) == 48


def _sum32(bar: Bar) -> float:
    return sum(32 / b.value * (2 - 0.5 ** b.dots) for b in bar.beats)


@pytest.mark.parametrize("meter, n, value", [((7, 8), 7, 8), ((9, 8), 9, 8), ((2, 2), 4, 4)])
def test_a_read_time_signature_outside_the_plain_meters_is_written_as_read(meter, n, value) -> None:
    """Lead ruling on cr-wp7 M4: a READ time signature (7/8, 9/8, 2/2) is kept; spacing-mode bars under it fill it
    with a plain step (8ths in 7/8 and compound 9/8, quarters in 2/2) and marked bars summing to it stay marks."""
    events = [_ev(50 * k + 25, None, fret=k % 5) for k in range(n)]
    bars = rhythm.to_bars(_bar(events, x1=50 * n), meter, None, 7, AT, grid=50.0, free_meter=True, held=True)
    assert bars[0].time_sig == meter and _sum32(bars[0]) == 32 * meter[0] / meter[1]
    assert {b.value for b in bars[0].beats} == {value}
    marked = [_ev(100 * k + 50, value) for k in range(n)]
    bars = rhythm.to_bars(_bar(marked, x1=100 * n), meter, None, 7, AT, free_meter=False, held=True)
    assert bars[0].time_sig == meter and bars[0].source == "marks" and _sum32(bars[0]) == 32 * meter[0] / meter[1]


def test_a_bar_that_cannot_be_written_under_a_read_7_8_names_it(caplog) -> None:
    """Only a bar its columns cannot fill under the read meter takes the estimate, with the read signature named."""
    events = [_ev(40 * k + 20, None, fret=k % 5) for k in range(30)]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=1200), (7, 8), None, 7, AT, grid=40.0, free_meter=True, held=True)
    text = _rhythm_warnings(caplog)
    assert bars[0].time_sig != (7, 8) and len(text) == 1 and "(7/8 read earlier)" in text[0]


def test_same_beat_chords_are_located_and_a_same_name_chord_keeps_the_uncertain_flag(caplog) -> None:
    """cr-wp7 minors: the same-beat chord WARNING names the bar and page (here a bar without notes); a second reading
    of the same name does not overwrite the kept one's flag."""
    from gp8tab.annotations import Chord
    raw = _bar([], chords=[Chord(100, "Dm", 0.6, True), Chord(300, "Dm", 1.0), Chord(500, "G", 1.0)])
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(raw, (4, 4), 100.0, 7, AT)
    beat = bars[0].beats[0]
    assert (beat.chord, beat.chord_uncertain) == ("Dm", True)
    said = [r.getMessage() for r in caplog.records if "same beat" in r.getMessage()]
    assert len(said) == 1 and said[0].startswith(f"[text] {WHERE}: ") and "G" in said[0]


def test_a_stroke_on_a_merged_onset_is_named(caplog) -> None:
    """cr-wp7 minor: an onset played with a neighbour (overflow) loses its pick stroke; the bar's WARNING says so."""
    events = [_ev(10 * k, None, fret=k % 13, string=k % 6) for k in range(60)]
    for e in events:
        e.stroke = "down"
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        rhythm.to_bars(_bar(events, x1=1000), (4, 4), None, 7, AT, grid=10.0)
    text = _rhythm_warnings(caplog)
    assert len(text) == 1 and "pick strokes not written" in text[0] and text[0].count("'down'") == 12


def test_split_parts_keep_the_held_meter() -> None:
    """cr-wp7 minor: the parts of a bar split by position resolve under the held read meter (12 steps of 8ths in
    12/8), not the 16th default."""
    events = [_ev(50 * k + 25, None, fret=k % 5) for k in range(24)]
    raw = RawBar(0, 0, 0, 0, 1200, events, [], [])
    bars = rhythm.to_bars(raw, (12, 8), None, 7, AT, span=2, cuts=[600.0], grid=50.0, free_meter=True, held=True)
    assert [b.time_sig for b in bars] == [(12, 8), (12, 8)] and all(_sum32(b) == 48 for b in bars)
    assert {b.value for bar in bars for b in bar.beats} == {8}


def test_staff_durations_that_do_not_fill_the_bar_fall_back_to_spacing(caplog) -> None:
    """WP5c: durations from the standard staff are the shortest head per column; a rest in another voice (interstellar
    p18: a 16th rest over a bass quarter) makes them sum wrong. Such a bar is never a meter change (that rule is for
    printed TAB rhythm): it takes the spacing path under the held meter, its WARNING naming the sum."""
    events = [_ev(50 * k + 25, None, fret=k % 5) for k in range(12)]
    for e, v in zip(events, [4] + [16] * 11):
        e.mark = RhythmMark(v, staff=True)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=600), (12, 8), None, 7, AT, grid=50.0, free_meter=True, held=True)
    text = _rhythm_warnings(caplog)
    assert bars[0].time_sig == (12, 8) and bars[0].source == "spacing" and _sum32(bars[0]) == 48
    assert len(text) == 1 and "durations from the standard staff sum to 15/16, not 24/16" in text[0]


@pytest.mark.parametrize("values", [[8, 8, 8], [4, 4, 4]])
def test_a_staff_bar_with_a_tab_rest_is_only_staff_or_spacing(values, caplog) -> None:
    """cr-wp5c M2: a bar with staff marks has two outcomes only - its events (a TAB rest included) sum exactly to the
    bar ('staff') or it is resolved by spacing; never a solver-inserted rest nor a meter change."""
    events = [_ev(100 * k + 50, None, fret=3) for k in range(len(values))]
    for e, v in zip(events, values):
        e.mark = RhythmMark(v, staff=True)
    events.append(_ev(100 * len(values) + 50, 4, kind="rest"))
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm.to_bars(_bar(events, x1=100 * len(events)), (3, 4), None, 7, AT, grid=50.0, free_meter=True,
                              held=True)
    assert bars[0].source == "spacing" and bars[0].time_sig == (3, 4)
    assert not [m for m in _rhythm_warnings(caplog) if "meter change" in m or "rest inserted" in m]


def test_a_bar_of_tab_rests_only_is_not_a_staff_bar() -> None:
    events = [_ev(100, 1, kind="rest")]
    assert rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)[0].source == "marks"


def test_strum_slash_beats_are_marked_slashed_including_a_tied_continuation() -> None:
    """spitz (analysis/compare_spitz defect 2): a strum slash keeps its chord's frets and is marked slashed, also on
    the tied continuation of an unrepresentable length; fret columns are not."""
    events = [_ev(0, None, fret=9), _ev(100, None, kind="slash"), _ev(600, None, fret=5)]
    bar = _bar(events)
    rhythm.fill_slashes([bar], lambda raw, x: f"{AT}, x={x:.0f}")
    bars = rhythm.to_bars(bar, (4, 4), None, 7, AT, grid=100.0)
    rows = [(b.slashed, [n.fret for n in b.notes], bool(b.notes) and b.notes[0].tie_dest) for b in bars[0].beats]
    slashed = [r for r in rows if r[0]]
    assert len(slashed) == 2 and all(r[1] == [9] for r in slashed) and [r[2] for r in slashed] == [False, True]
    assert all(not r[0] for r in rows if r not in slashed)


def test_a_strum_arrow_goes_to_the_first_beat_of_its_chord_only() -> None:
    """WP7: RawEvent.brush is written on the chord's first beat (like its pick stroke), not on a tied continuation."""
    events = [_ev(0, 3), _ev(300, None, fret=5)]
    events[1].brush = "down"
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    rows = [(b.brush, [n.fret for n in b.notes], bool(b.notes) and b.notes[0].tie_dest) for b in bars[0].beats]
    assert [r for r in rows if r[0]] == [("down", [5], False)] and len(rows) >= 3, rows


def test_a_fermata_goes_to_the_first_beat_of_its_event_only() -> None:
    """WP8: RawEvent.fermata is written on the event's first beat, not on a tied continuation."""
    events = [_ev(0, 3), _ev(300, None, fret=5)]
    events[1].fermata = True
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    rows = [(b.fermata, [n.fret for n in b.notes], bool(b.notes) and b.notes[0].tie_dest) for b in bars[0].beats]
    assert [r for r in rows if r[0]] == [(True, [5], False)] and len(rows) >= 3, rows


def test_a_hairpin_goes_to_every_beat_of_its_event_tied_parts_too() -> None:
    """WP8: GP8 marks every beat under a hairpin, so a tied continuation keeps it; other events do not get it."""
    events = [_ev(0, 3), _ev(300, None, fret=5)]
    events[1].hairpin = "Crescendo"
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    rows = [(b.hairpin, [n.fret for n in b.notes]) for b in bars[0].beats]
    assert [r[0] for r in rows] == [None] + ["Crescendo"] * (len(rows) - 1) and len(rows) >= 3, rows


def test_hopo_marks_stay_on_the_struck_note_not_its_tied_continuation() -> None:
    """WP8: HopoOrigin / HopoDestination belong to the struck note; a tied continuation (new Note) carries neither."""
    events = [_ev(0, 3), _ev(300, None, fret=5)]
    events[0].notes[0].hopo_origin = True
    events[1].notes[0].hopo_dest = True
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    rows = [(n.hopo_origin, n.hopo_dest, n.tie_dest) for b in bars[0].beats for n in b.notes]
    assert rows[0] == (True, False, False) and rows[1] == (False, True, False)
    assert all(r[:2] == (False, False) for r in rows[2:]) and len(rows) >= 3, rows


def test_a_slide_stays_on_the_struck_note_not_its_tied_continuation() -> None:
    """WP8: the Slide flags belong to the struck note; the tied continuation carries none."""
    events = [_ev(0, 3), _ev(300, None, fret=5)]
    events[1].notes[0].slide = 16
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    rows = [(n.slide, n.tie_dest) for b in bars[0].beats for n in b.notes]
    assert rows[1] == (16, False) and all(r[0] == 0 for r in rows[2:]) and len(rows) >= 3, rows


def test_a_ghost_note_stays_a_ghost_note_in_the_bar() -> None:
    """interstellar WP4: a parenthesised fret check_ties did not take as a tie (RawNote.ghost) is written as a ghost
    note; the other notes are not."""
    events = [_ev(0, 2), _ev(800, 2, fret=5)]
    events[1].notes[0].ghost = True
    bars = rhythm.to_bars(_bar(events), (4, 4), 100.0, 7, AT)
    assert [(n.fret, n.ghost) for b in bars[0].beats for n in b.notes] == [(3, False), (5, True)]


def _grace_events() -> list[RawEvent]:
    """marlboro bar 3 (ADR 0008): three quarters, 2:0 16th [H] -> grace 2:1 -> 2:0 16th [P], then 3:0 8th."""
    events = [_ev(100, 4, fret=0, string=4), _ev(400, 4, fret=0, string=4), _ev(700, 4, fret=0, string=4),
              _ev(1000, 16, fret=0, string=4), _ev(1150, 16, fret=0, string=4), _ev(1300, 8, fret=0, string=3)]
    events[3].notes[0].hopo_origin = True
    events[4].grace = RawNote(4, 1, False, False, SURE, hopo_origin=True, hopo_dest=True)
    events[4].grace_x = 1080
    events[4].notes[0].hopo_dest = True
    return events


def test_a_grace_is_an_on_beat_32nd_right_before_its_note_and_takes_no_time() -> None:
    """ADR 0008: the grace rides on the event after it and is written as Beat(grace=True, 32nd) directly before that
    event's beat; the non-grace beats still sum to 4/4 and keep their lengths."""
    bars = rhythm.to_bars(_bar(_grace_events()), (4, 4), 100.0, 7, AT)
    beats = bars[0].beats
    assert [(b.value, b.grace, [(n.string, n.fret, n.hopo_origin, n.hopo_dest) for n in b.notes]) for b in beats] == [
        (4, False, [(4, 0, False, False)]), (4, False, [(4, 0, False, False)]), (4, False, [(4, 0, False, False)]),
        (16, False, [(4, 0, True, False)]), (32, True, [(4, 1, True, True)]), (16, False, [(4, 0, False, True)]),
        (8, False, [(3, 0, False, False)])]
    assert sum(beat_len(b) for b in beats if not b.grace) == 16


def test_a_grace_whose_note_is_merged_into_another_onset_is_dropped_with_a_warning(caplog) -> None:
    """ADR 0008 §1.4: when the rhythm plays the grace's event with another onset, the grace is not written; one
    [note] WARNING names it."""
    raw = _bar(_grace_events())
    plan = rhythm._Plan([8, 8, 8, 2, 2, 4], "marks", merged={4: 3})
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        bars = rhythm._beats(raw, plan, (4, 4), 1, WHERE)
    assert not any(b.grace for b in bars[0].beats)
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and said[0].startswith(f"[note] {WHERE}: grace fret 1 on string 2") and "dropped" in said[0]
