"""Staff geometry: the generic detector `find_systems` (WP1, ADR 0001)."""
import json
import logging
import sys

import cv2
import numpy as np
import pytest
from conftest import ROOT

from gp8tab import ink, layout, staff, video

sys.path.insert(0, str(ROOT / "tools"))
import staff_report  # noqa: E402

# --- WP1: generic detector (ADR 0001) ---------------------------------------------------------------------------
def _page(w: int = 1200, h: int = 400, s: float = 20.0, y0: float = 150.0, bars: tuple[int, ...] = (100, 600, 1100),
          dark_ink: bool = False, notation_s: float | None = None) -> np.ndarray:
    """Synthetic TAB page: 6 lines, barlines spanning exactly the staff, optional 5-line staff 3 s above."""
    bg, fg = (255, 0) if dark_ink else (20, 230)
    img = np.full((h, w, 3), bg, np.uint8)
    ys = [int(round(y0 + k * s)) for k in range(6)]
    for y in ys:
        cv2.line(img, (bars[0], y), (bars[-1], y), (fg,) * 3, 1)
    if notation_s:
        n0 = int(round(y0 - 3 * s - 4 * notation_s))
        for k in range(5):
            y = int(round(n0 + k * notation_s))
            cv2.line(img, (bars[0], y), (bars[-1], y), (fg,) * 3, 1)
        cv2.line(img, (bars[0], n0), (bars[0], ys[-1]), (fg,) * 3, 1)      # system barline through both staves
    for x in bars[1 if notation_s else 0:]:
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (fg,) * 3, 1)
    return img


@pytest.mark.parametrize("dark_ink", [False, True])
def test_polarity_and_spacing(dark_ink: bool) -> None:
    img = _page(s=23.0, dark_ink=dark_ink)
    pol = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert pol == ("dark" if dark_ink else "light")
    systems = staff.find_systems(img, pol)
    assert len(systems) == 1
    sy = systems[0]
    assert abs(sy.s - 23.0) <= 0.5
    assert len(sy.bars) == 2 and sy.notation is None
    assert abs(sy.bars[0][0] - 100) <= 1 and abs(sy.bars[0][1] - 600) <= 1 and abs(sy.bars[1][1] - 1100) <= 1


def test_blank_page_has_no_system() -> None:
    img = np.full((300, 800, 3), 30, np.uint8)
    assert staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) is None
    assert staff.find_systems(img, "light") == []


def test_stem_across_staff_is_not_a_barline() -> None:
    """A stem from a top-string note runs to 2.4 s below the bottom line: fails the end test (ADR 0001 §5)."""
    img = _page(s=20.0)
    cv2.line(img, (350, 150), (350, int(150 + 5 * 20 + 2.4 * 20)), (230,) * 3, 1)
    sy = staff.find_systems(img, "light")[0]
    assert len(sy.bars) == 2


def test_standard_staff_above_is_recorded_not_tab() -> None:
    img = _page(h=480, s=25.0, y0=300.0, notation_s=17.0, bars=(100, 500, 900, 1100))
    systems = staff.find_systems(img, "light")
    assert len(systems) == 1
    sy = systems[0]
    assert abs(sy.s - 25.0) <= 0.5
    assert sy.notation is not None and abs(sy.notation[2] - 17.0) <= 0.5
    assert len(sy.bars) == 3                    # the left system barline overshoots into the 5-line staff: allowed


def test_partial_lines_between_staff_lines_do_not_break_grouping() -> None:
    """Partial-width horizontal runs between the string lines (interstellar t=148 s) must not form or break a staff."""
    img = _page(s=25.0, y0=100.0)
    for y in (109, 117, 134, 142):
        cv2.line(img, (300, y), (760, y), (230,) * 3, 1)
    systems = staff.find_systems(img, "light")
    assert len(systems) == 1 and abs(systems[0].s - 25.0) <= 0.5


def test_strum_slashes_beside_a_line_do_not_move_it() -> None:
    """marlboro's strum section (t = 41-69 s): dense slanted slashes rising from string 4 over half the width are
    bridged by the line closing into long candidate rows that chain onto line 4 and pulled its y 2.7 px up, so the six
    lines were no longer equally spaced and 12 of 24 views had no system. The line is its strongest rows."""
    s, y0 = 32.0, 100.0                                     # marlboro working size: 3602 px wide, s 31.9
    img = _page(w=3600, h=400, s=s, y0=y0, bars=(100, 1800, 3500))
    y3, y4 = int(round(y0 + 2 * s)), int(round(y0 + 3 * s))
    for x in range(1850, 3400, 90):
        cv2.line(img, (x, y4), (x + 60, y3 + 6), (230,) * 3, 5)
    systems = staff.find_systems(img, "light")
    assert len(systems) == 1 and abs(systems[0].s - s) <= 0.5
    assert max(abs(y - round(y0 + k * s)) for k, y in enumerate(systems[0].string_y)) <= 0.5, systems[0].string_y


def test_narrow_segment_is_not_a_bar() -> None:
    """Clef-only segment narrower than 0.4 x the median bar width (dream)."""
    sy = staff.find_systems(_page(bars=(100, 180, 560, 940, 1100)), "light")[0]
    assert sy.bars[0][0] >= 179 and len(sy.bars) == 3


def test_double_and_thick_final_barline_form_one_group() -> None:
    img = _page(s=30.0, y0=80.0)
    cv2.line(img, (1085, 80), (1085, 230), (230,) * 3, 1)          # double bar 0.5 s before the end
    cv2.rectangle(img, (1100, 80), (1114, 230), (230,) * 3, -1)    # thick final barline 0.5 s wide
    sy = staff.find_systems(img, "light")[0]
    assert len(sy.bars) == 2
    assert sy.bars[1][1] <= 1086 and sy.x1 >= 1113


def test_ink_mask_thin_line_over_colour_and_coloured_blob() -> None:
    """Chroma bleed gives a white 1-px line the background's saturation; a saturated bright blob is not ink."""
    img = np.full((200, 400, 3), 40, np.uint8)
    img[:, :200] = (30, 60, 150)                                      # coloured background (left half)
    img[100, 200:] = (215, 215, 215)                                  # staff-like line over grey
    img[100, :200] = (150, 170, 235)                                  # same line over colour: S 92 after chroma bleed
    img[40:50, 300:310] = (0, 0, 255)                                 # pure red blob on grey
    mask = ink.ink_mask(img, "light", 20.0)
    assert mask[100, 50:150].all() and mask[100, 250:350].all()
    assert not mask[40:50, 300:310].any()


def test_summer_geometry_matches_golden(scan_result) -> None:
    """All 65 pages: string y within 1 px and barline x within 2 px of the WP0 geometry golden (architecture §8, WP1)."""
    scan, _ = scan_result
    gold = json.loads((ROOT / "tests" / "golden" / "summer_time_geometry.json").read_text(encoding="utf-8"))
    assert len(gold) == len(scan.pages)
    for page, g in zip(scan.pages, gold):
        systems = staff.find_systems(page.image, "light")
        assert len(systems) == 1, page.index
        sy = systems[0]
        assert len(sy.bars) == 2, (page.index, sy.bars)
        assert max(abs(a - b) for a, b in zip(sy.string_y, g["string_y"])) <= 1, (page.index, sy.string_y)
        bar_x = [sy.bars[0][0], (sy.bars[0][1] + sy.bars[1][0]) / 2, sy.x1]   # left, middle, outermost right
        assert max(abs(a - b) for a, b in zip(bar_x, g["bar_x"])) <= 2, (page.index, bar_x, g["bar_x"])


@pytest.mark.parametrize("key", ["summer", "interstellar", "mishiranu", "dream", "chauchau", "marlboro", "xmas"])
def test_survey_videos(key: str) -> None:
    """Probe frames and the survey's barline pages agree with the survey (staff_report); xmas only on its excerpts."""
    cfg = staff_report.SURVEY[key]
    if not cfg["path"].exists():
        pytest.skip(f"video not found: {cfg['path']}")
    assert staff_report.report(key, cfg["path"], list(cfg["pages"]), cfg)


def test_barline_groups_are_kept() -> None:
    """System.barlines holds every barline group as found, including those around a dropped narrow segment."""
    sy = staff.find_systems(_page(bars=(100, 180, 560, 940, 1100)), "light")[0]
    assert len(sy.barlines) == 5
    assert all(abs(a - x) <= 1 and abs(b - x) <= 1 for (a, b), x in zip(sy.barlines, (100, 180, 560, 940, 1100)))


def test_missing_edge_line_uses_the_line_end() -> None:
    """No barline at the staff's left end: the line end is the first bar boundary, so the first bar is not lost."""
    img = _page(bars=(100, 600, 1100))
    img[:, 100] = img[0, 0]                                           # erase the left edge line
    img[150:251:20, 100] = 230                                        # keep the string lines continuous
    sy = staff.find_systems(img, "light")[0]
    assert len(sy.bars) == 2 and abs(sy.bars[0][0] - 100) <= 1 and len(sy.barlines) == 2


def test_seven_equal_lines_are_not_a_tab_staff() -> None:
    """6 lines out of a longer equally spaced run would be a staff shifted by one line."""
    img = _page(s=20.0, y0=100.0)
    cv2.line(img, (100, 220), (1100, 220), (230,) * 3, 1)            # 7th line at the same gap below
    assert staff.find_systems(img, "light") == []


def test_stray_line_below_standard_staff_is_not_tab() -> None:
    """Review case A: a 5-line staff plus a partial line one gap below must not become a 6-line TAB."""
    img = np.full((600, 1200, 3), 20, np.uint8)
    for k in range(5):
        cv2.line(img, (100, 100 + 17 * k), (1100, 100 + 17 * k), (230,) * 3, 1)
    cv2.line(img, (300, 185), (900, 185), (230,) * 3, 1)
    for k in range(6):
        cv2.line(img, (100, 300 + 25 * k), (1100, 300 + 25 * k), (230,) * 3, 1)
    systems = staff.find_systems(img, "light")
    assert len(systems) == 1
    assert abs(systems[0].s - 25.0) <= 0.5 and systems[0].notation is not None


def test_seven_equal_lines_warn(caplog: pytest.LogCaptureFixture) -> None:
    """Review case C: TAB + a full-width line exactly s below is ambiguous; the lost page is reported at WARNING."""
    img = _page(s=20.0, y0=100.0)
    cv2.line(img, (50, 220), (1150, 220), (230,) * 3, 1)
    with caplog.at_level(logging.WARNING, logger="gp8tab.staff"):
        assert staff.find_systems(img, "light") == []
    assert any(r.levelno == logging.WARNING and "equally spaced" in r.getMessage() for r in caplog.records)


def test_dark_ink_on_tinted_page_is_ink_whatever_its_saturation() -> None:
    """I See The Light: dark ink on a cream page has the page's chroma but HSV S 75-255 (S = chroma / V), so an S
    gate drops it; a note recoloured by the cursor stays ink; a saturated colour of mid brightness is still not ink."""
    img = np.full((300, 600, 3), (216, 246, 255), np.uint8)          # cream page: S 39
    img[150, 50:550] = (110, 140, 156)                               # staff line: S 75, chroma 46
    img[100:200, 300] = (0, 3, 19)                                   # near-black barline: S 255, chroma 19
    img[60:70, 250:260] = (171, 83, 81)                              # cursor-blue note head: S 134, chroma 90
    img[60:70, 100:110] = (0, 0, 200)                                # red mark: S 255, chroma 200
    img[60:70, 450:460] = (200, 60, 0)                               # blue mark: S 255, chroma 200
    mask = ink.ink_mask(img, "dark", 20.0)
    assert mask[150, 60:290].all() and mask[150, 310:540].all()
    assert mask[105:195, 300].all() and mask[60:70, 250:260].all()
    assert not mask[60:70, 100:110].any() and not mask[60:70, 450:460].any()


@pytest.mark.parametrize("side", [16, 20])
def test_digit_sized_coloured_blob_is_not_ink(side: int) -> None:
    """Review M2: a saturated mark 0.8-1.0 s wide must not measure itself as background (s = 20)."""
    img = np.full((300, 600, 3), 40, np.uint8)
    img[150, 50:550] = 215
    img[50:50 + side, 300:300 + side] = (0, 255, 255)
    mask = ink.ink_mask(img, "light", 20.0)
    assert mask[50:50 + side, 300:300 + side].mean() < 0.05
    assert mask[150, 60:540].all()


@pytest.mark.parametrize("width", [640, 1280, 1920, 3840])
@pytest.mark.parametrize("dark_ink", [False, True])
def test_resolution_independence(width: int, dark_ink: bool) -> None:
    """Lead ruling: a page drawn at 3840 (s 60, lines 7 px = 3.5 px at 1920) and downscaled keeps its staff."""
    bg, fg = (255, 0) if dark_ink else (20, 230)
    big = np.full((1200, 3840, 3), bg, np.uint8)
    ys = [400 + 60 * k for k in range(6)]
    for y in ys:
        big[y - 3:y + 4, 200:3640] = fg
    for x in (200, 1900, 3633):
        big[ys[0] - 3:ys[-1] + 4, x:x + 7] = fg
    f = width / 3840
    img = big if width == 3840 else cv2.resize(big, (width, int(round(1200 * f))), interpolation=cv2.INTER_AREA)
    pol = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert pol == ("dark" if dark_ink else "light")
    systems = staff.find_systems(img, pol)
    assert len(systems) == 1, width
    assert abs(systems[0].s - 60 * f) <= 0.5, (width, systems[0].s)
    assert len(systems[0].bars) == 2, (width, systems[0].bars)


def test_lines_broken_by_wide_gaps_keep_the_staff_extent() -> None:
    """qa B1: 3 of 6 lines broken by a gap wider than the closing (tie stack, 1.5 s) must not move x1 to mid-staff."""
    img = _page(s=20.0, bars=(100, 1100))
    img[150:191, 600:645] = img[0, 0]                                 # erase lines 1-3 over 45 px (closing: 37 px)
    sy = staff.find_systems(img, "light")[0]
    assert abs(sy.x1 - 1100) <= 1 and abs(sy.x0 - 100) <= 1
    assert len(sy.bars) == 1 and abs(sy.bars[0][1] - 1100) <= 1


def test_span_is_one_per_bar() -> None:
    """System.span: bars per detected bar; staff sets 1, the pipeline raises it for a bar with a hidden barline."""
    sy = staff.find_systems(_page(bars=(100, 180, 560, 940, 1100)), "light")[0]
    assert sy.span == [1] * len(sy.bars) == [1, 1, 1]


def test_faint_stretch_of_one_line_keeps_the_staff() -> None:
    """qa round 2: a string line whose contrast drops to ~22 grey levels over its left half (mishiranu panel over a
    bright shirt, downscaled) still belongs to the staff; partial beams (test above) still do not."""
    img = _page(s=20.0, bars=(100, 1100))
    img[170, 100:600] = 20 + 22                                       # line 2: faint left half
    systems = staff.find_systems(img, "light")
    assert len(systems) == 1 and abs(systems[0].s - 20.0) <= 0.5


@pytest.mark.parametrize("half_height", [52, 66])
def test_ring_side_spanning_the_staff_is_not_a_barline(half_height: int) -> None:
    """Architect (column rings, §4.3 rule 12b): the curved side of an ellipse drawn around a whole chord column spans
    the staff but is not one straight column covering >= 0.95 of it, so it never becomes a barline. 52: the ring ends
    within 0.1 s of the outer lines (only the coverage test can reject it); 66: it overshoots like reference B."""
    img = _page(s=20.0, y0=100.0, bars=(100, 600, 1100))
    cv2.ellipse(img, (350, 150), (22, half_height), 0, 0, 360, (230,) * 3, 2)
    sy = staff.find_systems(img, "light")[0]
    assert len(sy.barlines) == 3 and len(sy.bars) == 2, sy.barlines


@pytest.mark.parametrize("s, k", [(20.0, 1.6), (35.0, 1.0)])
@pytest.mark.parametrize("dark", [False, True])
@pytest.mark.parametrize("overshoot", [False, True])
def test_tight_ring_sides_are_not_a_barline(s: float, k: float, dark: bool, overshoot: bool) -> None:
    """Lead/dev-glyph WP4.1: a tight ellipse (half-width 0.5 s) around a 6-string chord, at s 20 upscaled to the
    working s 32 (WP2.2) or at s 35, has two near-vertical sides that each cover the staff; they curve, so they are not
    a barline group. The real barlines stay."""
    w, top = int(22 * s), int(4 * s)
    bg, fg = (255, 0) if dark else (30, 235)
    img = np.full((int(top + 11 * s), w, 3), bg, np.uint8)
    lines = [top + round(i * s) for i in range(6)]
    for y in lines:
        cv2.line(img, (int(s), y), (w - int(s), y), (fg,) * 3, 1)
    bars = (int(s), w // 2, w - int(s))
    for x in bars:
        cv2.line(img, (x, lines[0]), (x, lines[-1]), (fg,) * 3, 1)
    cx = int(w * 0.75)
    for y in lines:
        cv2.rectangle(img, (cx - int(0.3 * s), y - int(0.45 * s)), (cx + int(0.3 * s), y + int(0.45 * s)), (bg,) * 3, -1)
        cv2.putText(img, "0", (cx - int(0.25 * s), y + int(0.4 * s)), cv2.FONT_HERSHEY_SIMPLEX, s / 36, (fg,) * 3, 2)
    ya, yb = (lines[0] - 0.9 * s, lines[-1] + 0.9 * s) if overshoot else (lines[0] - 0.6 * s, lines[-1] + 0.6 * s)
    cv2.ellipse(img, (cx, round((ya + yb) / 2)), (round(0.5 * s), round((yb - ya) / 2)), 0, 0, 360, (fg,) * 3,
                max(1, round(0.12 * s)), cv2.LINE_AA)
    if k != 1.0:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    sy = staff.find_systems(img, "dark" if dark else "light")[0]
    assert len(sy.barlines) == 3, sy.barlines
    assert all(abs((a + b) / 2 - x * k) <= 2 for (a, b), x in zip(sy.barlines, bars)), sy.barlines


@pytest.mark.parametrize("s, k", [(21.0, 1.0), (21.0, 1.5), (32.0, 1.0), (32.0, 1.5)])
def test_barline_with_digits_touching_both_sides(s: float, k: float) -> None:
    """cr-frets: digits that touch a barline on both sides on every string (a '0' left, an '8' right) widen the ink
    at the barline's ends; the barline still ends at the outer lines and is kept."""
    w, top = int(30 * s), int(4 * s)
    img = np.full((int(top + 11 * s), w, 3), 30, np.uint8)
    lines = [top + round(i * s) for i in range(6)]
    t = max(1, round(0.05 * s))
    for y in lines:
        cv2.line(img, (int(s), y), (w - int(s), y), (235,) * 3, t)
    xs = [int(s), int(10 * s), int(20 * s)]
    for x in xs:
        cv2.line(img, (x, lines[0]), (x, lines[-1]), (235,) * 3, t)
    for y in lines:
        cv2.putText(img, "8", (xs[1] + 1, int(y + 0.4 * s)), cv2.FONT_HERSHEY_SIMPLEX, s / 36, (235,) * 3, 2)
        cv2.putText(img, "0", (xs[1] - int(0.55 * s), int(y + 0.4 * s)), cv2.FONT_HERSHEY_SIMPLEX, s / 36, (235,) * 3, 2)
    if k != 1.0:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    sy = staff.find_systems(img, "light")[0]
    got = [(a + b) / 2 / k for a, b in sy.barlines]
    assert len(got) == 3 and all(abs(g - x) <= 0.3 * s for g, x in zip(got, xs)), got


@pytest.mark.parametrize("s, k, t", [(17.0, 1.876, 1), (32.0, 1.0, 2)])
def test_stem_through_the_staff_beyond_both_lines_is_not_a_barline(s: float, k: float, t: int) -> None:
    """A stem drawn through the whole staff and on below it (marlboro t 71.6 s at k 1.876): the outer lines widen it
    where it crosses them, which must not cut its extent at the line."""
    w, top = int(30 * s), int(4 * s)
    img = np.full((int(top + 11 * s), w, 3), 30, np.uint8)
    lines = [top + round(i * s) for i in range(6)]
    for y in lines:
        cv2.line(img, (int(s), y), (w - int(s), y), (235,) * 3, t)
    xs = [int(s), int(10 * s), int(20 * s)]
    for x in xs:
        cv2.line(img, (x, lines[0]), (x, lines[-1]), (235,) * 3, t)
    cv2.line(img, (int(14 * s), lines[0] - int(0.3 * s)), (int(14 * s), lines[-1] + int(2 * s)), (235,) * 3, t)
    img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k != 1.0 else img
    sy = staff.find_systems(img, "light")[0]
    got = [(a + b) / 2 / k for a, b in sy.barlines]
    assert len(got) == 3 and all(abs(g - x) <= 0.3 * s for g, x in zip(got, xs)), got


@pytest.mark.parametrize("s", [17.0, 21.0, 32.0])
@pytest.mark.parametrize("k", [1.0, 1.876])
@pytest.mark.parametrize("below_w, beam", [(1, False), (2, False), (3, False), (4, False), (6, False), (3, True)])
def test_stem_wider_below_the_staff_is_not_a_barline(s: float, k: float, below_w: int, beam: bool) -> None:
    """cr-frets (f76fe30 re-check): a 1 px stem through the staff that runs on 2.4 s below it, wider there (and with
    a beam at its foot), still extends past the bottom line and is no barline."""
    w, top = int(30 * s), int(4 * s)
    img = np.full((int(top + 11 * s), w, 3), 30, np.uint8)
    lines = [top + round(i * s) for i in range(6)]
    for y in lines:
        cv2.line(img, (int(s), y), (w - int(s), y), (235,) * 3, 1)
    for x in (int(s), int(15 * s), w - int(s)):
        cv2.line(img, (x, lines[0]), (x, lines[-1]), (235,) * 3, 1)
    x = int(8 * s)
    img[lines[0]:lines[-1] + 1, x:x + 1] = 235
    img[lines[-1] + 1:lines[-1] + int(2.4 * s), x:x + below_w] = 235
    if beam:
        img[lines[-1] + int(2.2 * s):lines[-1] + int(2.4 * s), x:x + int(2 * s)] = 235
    if k != 1.0:
        img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
    got = [(a + b) / 2 / k for a, b in staff.find_systems(img, "light")[0].barlines]
    assert not any(abs(g - x) < 0.3 * s for g in got), got


MARLBORO = ROOT / "sample_data" / "tuki. - マルボロ.mp4"


@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
@pytest.mark.parametrize("frame, bars", [(4294, [(103, 825), (830, 1552), (1557, 2279), (2296, 3017), (3022, 3601)]),
                                         (10592, [(0, 321), (326, 1048), (1054, 1775), (1780, 2502), (2507, 3228),
                                                  (3246, 3601)])])
def test_marlboro_stem_through_the_staff_is_not_a_barline(frame: int, bars: list[tuple[int, int]]) -> None:
    """Real frames (k 1.876) where a stem through the whole staff once became a barline (f76fe30's first version);
    the bars are the staff_report reference."""
    cap = cv2.VideoCapture(str(MARLBORO))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, raw = cap.read()
    cap.release()
    assert ok
    systems = staff.find_systems(video._work(raw, 1.876), "light")
    assert len(systems) == 1 and systems[0].bars == bars
