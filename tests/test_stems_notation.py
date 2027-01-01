"""WP5c: durations from the standard staff above the TAB (interstellar) - noteheads, stems, beams, dots at the TAB
columns; frets and strings stay the TAB's. Synthetic staves first, then interstellar's fixture pages (skip without
the video)."""
import json

import cv2
import numpy as np
import pytest
from conftest import ROOT, load_fixture

from gp8tab import recognize, staff, stems
from gp8tab.recognize import RawBar, RawEvent, RawNote

SN = 17.0                                   # notation line spacing (interstellar 16.96)
TOP = 120                                   # top line of the 5-line staff
TAB_TOP = 285


def _system(width: int = 1200) -> staff.System:
    return staff.System([TAB_TOP + 25 * k for k in range(6)], 25.0, 40, width - 40, [(40, width - 40)],
                        (TOP, int(TOP + 4 * SN), SN), [(38, 40), (width - 40, width - 38)], [1])


def _canvas(width: int = 1200) -> np.ndarray:
    img = np.zeros((480, width), np.uint8)
    for k in range(5):
        y = int(round(TOP + k * SN))
        img[y:y + 2, 40:width - 40] = 1
    for k in range(6):
        img[TAB_TOP + 25 * k:TAB_TOP + 25 * k + 2, 40:width - 40] = 1
    return img


def _note(img: np.ndarray, x: int, step: int, up: bool, filled: bool = True, dots: int = 0,
          stem: bool = True) -> tuple[int, int]:
    """A notehead centred at x on staff step `step` (0 = bottom line, 1 = space above ...), its stem; returns the
    stem's (x, tip y)."""
    y = int(round(TOP + 4 * SN - step * SN / 2))
    axes = (int(0.62 * SN), int(0.45 * SN))
    cv2.ellipse(img, (x, y), axes, -20, 0, 360, 1, -1 if filled else 2)
    if dots:
        cv2.circle(img, (int(x + 1.25 * SN), y - (0 if step % 2 else int(SN / 2))), int(0.2 * SN), 1, -1)
    if not stem:
        return x, y
    sx = x + axes[0] - 1 if up else x - axes[0] + 1
    tip = int(y - 3.5 * SN) if up else int(y + 3.5 * SN)
    cv2.line(img, (sx, y), (sx, tip), 1, 2)
    return sx, tip


def _beam(img: np.ndarray, a: tuple[int, int], b: tuple[int, int], up: bool, n: int = 1) -> None:
    for k in range(n):
        off = int(k * 0.75 * SN) * (1 if up else -1)
        y0 = a[1] + off
        cv2.rectangle(img, (a[0], y0), (b[0], y0 + (int(0.45 * SN) if up else -int(0.45 * SN))), 1, -1)


def _event(x: float) -> RawEvent:
    return RawEvent(x, "notes", [RawNote(1, 0, False, False, None)])


def test_note_values_from_heads_stems_beams_and_dots() -> None:
    """Filled + no beam = quarter, filled + 1 / 2 beams = 8th / 16th, hollow + stem = half, a dot beside the head;
    a column takes its shortest value (a bass dotted half under a melody quarter: quarter)."""
    img = _canvas()
    _note(img, 150, 6, up=True)                                       # quarter
    _note(img, 150, -4, up=False, filled=False, dots=1)              # bass dotted half in the same column
    a = _note(img, 300, 5, up=False)
    b = _note(img, 380, 5, up=False)
    _beam(img, a, b, up=False)                                        # two beamed 8ths
    c = _note(img, 500, 5, up=True)
    d = _note(img, 560, 5, up=True)
    _beam(img, c, d, up=True, n=2)                                    # two beamed 16ths
    _note(img, 700, 4, up=True, filled=False)                         # half
    _note(img, 850, -4, up=False, filled=False, dots=1)              # dotted half alone
    notes = stems.read_notation(img.astype(bool), _system())
    got = [stems.notation_value(notes, x, SN) for x in (150, 300, 380, 500, 560, 700, 850)]
    assert got == [(4, 0), (8, 0), (8, 0), (16, 0), (16, 0), (2, 0), (2, 1)]
    assert stems.notation_value(notes, 1000, SN) is None              # no head above this column


def test_marks_come_from_the_staff_only_when_every_column_is_read() -> None:
    """A bar whose every note column has a staff value gets staff marks; a bar with an unread column keeps no
    marks (spacing path, never a mix) and records the x it could not read."""
    img = _canvas()
    _note(img, 150, 6, up=True)
    _note(img, 300, 6, up=True)
    _note(img, 450, 6, up=True)
    _note(img, 700, 6, up=True)                                       # bar 2: second column has no staff note
    notes = stems.read_notation(img.astype(bool), _system())
    full = RawBar(0, 0, 0, 40, 600, [_event(150), _event(300), _event(450)], [], [])
    gap = RawBar(0, 0, 1, 600, 1160, [_event(700), _event(900)], [], [])
    for e in full.events + gap.events:
        e.mark = recognize.RhythmMark(None)
    stems.mark_from_notation([full, gap], notes, SN)
    assert [(e.mark.value, e.mark.staff) for e in full.events] == [(4, True)] * 3
    assert [e.mark.value for e in gap.events] == [None, None] and gap.staff_missing == [900.0]


FIXTURE = load_fixture("interstellar")
VIDEO = ROOT / FIXTURE["video"] if FIXTURE else None


@pytest.mark.skipif(not VIDEO or not VIDEO.exists(), reason="interstellar video not found")
@pytest.mark.parametrize("frame", [p["frame"] for p in (FIXTURE or {"pages": []})["pages"]])
def test_fixture_page_durations_from_the_staff(frame: int) -> None:
    """WP5c gate input: on every interstellar fixture page each TAB note column takes the fixture's event duration
    (16ths) from the standard staff."""
    from test_stems import fixture_page_mask
    page = next(p for p in FIXTURE["pages"] if p["frame"] == frame)
    mask, systems, _ = fixture_page_mask(FIXTURE["video"], frame)
    sy = systems[0]
    read = recognize.read_system(mask, sy, 0, 0, 0.0)
    recognize.consensus([read])
    bars = recognize.finalize(read)
    notes = stems.read_notation(mask, sy)
    for rb, fb in zip(bars, page["bars"], strict=True):
        got = []
        for e in (e for e in rb.events if e.kind == "notes"):
            value = stems.notation_value(notes, e.x, sy.notation[2])
            got.append(None if value is None else 16 / value[0] * stems.DOT_FACTOR[value[1]])
        assert got == [e["dur"] for e in fb["events"] if e["kind"] == "notes"], (frame, fb["bar_no"])


@pytest.mark.skipif(not VIDEO or not VIDEO.exists(), reason="interstellar video not found")
def test_interstellar_reads_its_durations_from_the_staff() -> None:
    """WP5c gate (full video): most bars take their durations from the standard staff, the rest fall back to spacing
    with a WARNING; meters unchanged (3/4 bars 1-80, 12/8 bars 81-119), no bar off its meter, and no all-bars-estimated
    notice."""
    from gp8tab import pipeline
    score, result = pipeline.build_score(VIDEO, lambda f, m: None)
    sources = [bar.source for bar in score.bars]
    assert len(score.bars) == 119 and sources.count("staff") >= 100 and set(sources) <= {"staff", "spacing"}
    assert [bar.time_sig for bar in score.bars] == [(3, 4)] * 80 + [(12, 8)] * 39
    assert all(sum(16 / b.value * (2 - 0.5 ** b.dots) for b in bar.beats) == 16 * bar.time_sig[0] / bar.time_sig[1]
               for bar in score.bars)
    assert result.staff_bars == sources.count("staff") and result.estimated_bars == sources.count("spacing")
    assert not any(n.startswith("No rhythm marks") for n in result.notices)


def test_a_held_lower_voice_is_recorded_per_bar() -> None:
    """Lead ruling (WP5c): a column with a longer head of another voice (a bass dotted half under a melody quarter)
    is written at the shortest value; the bar records the held voice for the one per-video notice."""
    img = _canvas()
    _note(img, 150, 6, up=True)
    _note(img, 150, -4, up=False, filled=False, dots=1)
    _note(img, 300, 6, up=True)
    _note(img, 450, 6, up=True)
    _note(img, 700, 6, up=True)
    notes = stems.read_notation(img.astype(bool), _system())
    held = RawBar(0, 0, 0, 40, 600, [_event(150), _event(300), _event(450)], [], [])
    plain = RawBar(0, 0, 1, 600, 1160, [_event(700)], [], [])
    stems.mark_from_notation([held, plain], notes, SN)
    assert [e.mark.value for e in held.events] == [4, 4, 4] and held.held_voice and not plain.held_voice


def _flag(img: np.ndarray, stem: tuple[int, int], up: bool, n: int = 1) -> None:
    """A flag (or two) at the stem tip: a short curved stroke away from the stem's right side."""
    for k in range(n):
        y = stem[1] + (k * int(0.7 * SN)) * (1 if up else -1)
        cv2.ellipse(img, (stem[0] + int(0.4 * SN), y + (int(0.6 * SN) if up else -int(0.6 * SN))),
                    (int(0.45 * SN), int(0.8 * SN)), 0, 180 if up else 0, 270 if up else 90, 1, 6)


def test_a_beam_or_flag_end_is_never_read_as_a_head() -> None:
    """cr-wp5c M1: one Note per stem - the beam or flag end of a stem is its tip, not a hollow head; so beamed groups
    and flagged notes give no held voice, and a stemless head between beamed notes stays unread."""
    img = _canvas(1400)
    ups = [_note(img, x, 5, up=True) for x in (150, 181, 212, 243)]
    _beam(img, ups[0], ups[-1], up=True, n=2)                       # four up-beamed 16ths 1.8 sn apart
    downs = [_note(img, x, 5, up=False) for x in (400, 460)]
    _beam(img, downs[0], downs[-1], up=False)                       # two down-beamed 8ths
    one = _note(img, 650, 5, up=True)
    _flag(img, one, up=True, n=2)                                    # a single flagged 16th
    a = _note(img, 850, 5, up=True)
    b = _note(img, 894, 5, up=True)
    _beam(img, a, b, up=True)                                        # up-beamed 8ths ...
    _note(img, 872, -2, up=False, filled=False, stem=False)          # ... and a stemless head between them
    notes = stems.read_notation(img.astype(bool), _system(1400))
    assert [nt.value for nt in notes if nt.x < 800] == [16, 16, 16, 16, 8, 8, 16]      # one Note per stem
    assert not any(stems._held(notes, x, SN) for x in (150, 181, 212, 243, 400, 460, 650))
    assert stems.notation_value(notes, 872, SN) is None


def _diamond(img: np.ndarray, x: int, step: int, filled: bool = True) -> None:
    """A diamond (harmonic) notehead at x on staff step `step`, up-stem from its right point (interstellar's shape:
    about 1.25 x 1.05 sn)."""
    y = int(round(TOP + 4 * SN - step * SN / 2))
    hw, hh = int(0.62 * SN), int(0.52 * SN)
    pts = np.array([[x - hw, y], [x, y - hh], [x + hw, y], [x, y + hh]], np.int32)
    if filled:
        cv2.fillPoly(img, [pts], 1)
    else:
        cv2.polylines(img, [pts], True, 1, 2)
    cv2.line(img, (x + hw + 1, y), (x + hw + 1, int(y - 3.5 * SN)), 1, 2)   # touching the right point


def test_diamond_heads_are_told_from_filled_and_hollow_ovals() -> None:
    """WP5 (interstellar bars 60-67): filled and hollow diamonds read as "diamond", filled and hollow (tilted) ovals
    as "oval" - on a staff line and in a space alike; the pointedness margin lies between them."""
    img = _canvas()
    _diamond(img, 150, 6)                           # on a line
    _diamond(img, 300, 5)                           # in a space
    _diamond(img, 450, 6, filled=False)
    _diamond(img, 600, 5, filled=False)
    _note(img, 750, 6, up=True)
    _note(img, 900, 5, up=True)
    _note(img, 1000, 6, up=True, filled=False)
    _note(img, 1100, 5, up=True, filled=False)
    mask = img.astype(bool)
    heads = stems.read_notation(mask, _system())
    got = {x: stems.head_shape(mask, nt.x, nt.y, SN)[0] for x in (150, 300, 450, 600, 750, 900, 1000, 1100)
           for nt in stems._column(heads, x, SN)}
    assert got == {150: "diamond", 300: "diamond", 450: "diamond", 600: "diamond",
                   750: "oval", 900: "oval", 1000: "oval", 1100: "oval"}


def test_a_parenthesised_fret_records_the_diamond_over_its_column() -> None:
    """WP5: mark_heads measures only columns with a parenthesised fret; a diamond anywhere in the column wins over
    an oval of another voice (interstellar bar 61: the bass oval under the harmonic)."""
    img = _canvas()
    _diamond(img, 150, 6)
    _note(img, 150, -4, up=False, filled=False, dots=1)       # bass dotted half in the same column
    _note(img, 450, 6, up=True)
    heads = stems.read_notation(img.astype(bool), _system())
    harmonic = RawEvent(150, "notes", [RawNote(3, 2, False, True, None), RawNote(0, 1, False, False, None)])
    tied = RawEvent(450, "notes", [RawNote(3, 2, False, True, None)])
    stems.mark_heads([RawBar(0, 0, 0, 40, 1160, [harmonic, tied], [], [])], heads, SN, img.astype(bool))
    assert [n.head for n in harmonic.notes] == ["diamond", ""] and tied.notes[0].head == ""


def _stem_rect(img: np.ndarray, x: int, step: int, up: bool, width: int) -> None:
    """A filled notehead at x on staff step `step` with a stem `width` px wide drawn as a rectangle on its side."""
    _note(img, x, step, up, stem=False)
    y = int(round(TOP + 4 * SN - step * SN / 2))
    edge = x + int(0.62 * SN) - 1 if up else x - int(0.62 * SN) + 1
    a, b = (int(y - 3.5 * SN), y) if up else (y, int(y + 3.5 * SN))
    cv2.rectangle(img, (edge - width // 2, a), (edge - width // 2 + width - 1, b), 1, -1)


def test_stems_up_to_a_third_of_a_space_wide_are_read() -> None:
    """dev-rhythm WP1 (I See The Light: 71 of 248 stems are 5 px at sn 16.4 = 0.30 sn): quarters on 5 px stems
    (0.29 sn here), up and down, read; a 7 px (0.41 sn) stroke with a head beside it - as wide as stacked chord heads
    or a chord-name letter's stroke - still does not."""
    img = _canvas()
    _stem_rect(img, 200, 6, up=True, width=5)
    _stem_rect(img, 400, 2, up=False, width=5)
    _stem_rect(img, 600, 6, up=True, width=7)
    notes = stems.read_notation(img.astype(bool), _system())
    assert [stems.notation_value(notes, x, SN) for x in (200, 400, 600)] == [(4, 0), (4, 0), None]


def test_head_tests_are_retried_inward_when_other_ink_crowds_the_stem_end() -> None:
    """dev-rhythm WP3a (I See The Light p5 x=1736, p8 x=1070): other ink beside the stem end (a ledger line, a
    neighbouring head) makes the head reach too far there; the head tests are retried NOTE_HEAD_RETRY_S towards the
    stem and find the quarter."""
    img = _canvas()
    _note(img, 300, 6, up=True)
    y = int(round(TOP + 4 * SN - 6 * SN / 2))
    cv2.ellipse(img, (300 - int(1.2 * SN), int(round(y + 0.75 * SN))), (int(0.62 * SN), int(0.45 * SN)), -20, 0, 360,
                1, -1)                                          # a head left of and below the stem end, touching it
    notes = stems.read_notation(img.astype(bool), _system())
    assert stems.notation_value(notes, 300, SN) == (4, 0)


def test_a_dot_up_to_a_space_above_the_head_counts() -> None:
    """dev-rhythm WP3b (I See The Light p5 x=443: the chord's dot sits 1 sn above the head at its stem end): a dot
    whose box reaches about 1 sn above the head is found; one 1.5 sn above is not the head's."""
    img = _canvas()
    for x, dy in ((300, 0.65), (600, 1.5)):
        _note(img, x, -3, up=True)                              # below the staff: no line touches the dot
        y = int(round(TOP + 4 * SN + 3 * SN / 2))
        cv2.circle(img, (int(x + 1.25 * SN), int(round(y - dy * SN))), int(0.2 * SN), 1, -1)
    notes = stems.read_notation(img.astype(bool), _system())
    assert [stems.notation_value(notes, x, SN) for x in (300, 600)] == [(4, 1), (4, 0)]


def test_no_head_is_read_in_the_chord_name_zone_above_the_staff() -> None:
    """dev-rhythm WP3c (I See The Light p3: chord letters read as 16ths, beam corners as halves, 2.5-4.6 sn above the
    staff): a head-and-stem shape 2.7 sn above the staff's top line is not a head, so the half note below it keeps its
    value; a C6 quarter on two ledger lines (2 sn above, INTERSTELLAR p21) still reads."""
    img = _canvas()
    _note(img, 600, 12, up=False)                               # C6 ...
    for k in (1, 2):                                            # ... on its two ledger lines
        img[int(round(TOP - k * SN)):int(round(TOP - k * SN)) + 2, 600 - int(SN):600 + int(SN)] = 1
    _note(img, 300, 2, up=True, filled=False)
    y = int(TOP - 2.7 * SN)
    axes = (int(0.62 * SN), int(0.45 * SN))
    cv2.ellipse(img, (300, y), axes, -20, 0, 360, 1, -1)
    cv2.line(img, (300 + axes[0] - 1, y), (300 + axes[0] - 1, int(y - 2 * SN)), 1, 2)
    notes = stems.read_notation(img.astype(bool), _system())
    assert [stems.notation_value(notes, x, SN) for x in (300, 600)] == [(2, 0), (4, 0)]
