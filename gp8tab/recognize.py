"""Page image + TAB systems -> RawBars: fret glyphs, note events, bars (architecture §4.3).

The generic reader (`read_system`, `consensus`, `finalize`) works on any layout; rests, strum slashes and stem-only
ties are added by stems.mark_bars (WP5a), chord names and pick strokes by annotations (WP6, wired in WP7).
"""
import contextlib
import logging
from dataclasses import dataclass, field
from functools import partial

import cv2
import numpy as np

from . import glyphs, layout, staff

log = logging.getLogger(__name__)

NUM_STRINGS = 6


@dataclass
class RawChord:
    x: float
    text: str             # e.g. "F#m7"; '?' for unrecognised characters
    score: float
    at: float | None = field(default=None, kw_only=True)   # x of the event it belongs to (pipeline._attach_chords)
    uncertain: bool = field(default=False, kw_only=True)     # set by annotations.read_chords (annotations.Chord)
    clipped: bool = field(default=False, kw_only=True)       # touches the frame top (annotations.Chord)
    left: float | None = field(default=None, kw_only=True)   # left edge of a name attached by it, px (annotations); None = x


# Generic fret recognition (WP4, architecture §4.3): any page with staff.find_systems geometry and an ink mask.

NOTE_LABELS = frozenset("0123456789X")
PAREN_LABELS = frozenset("()")
DIGIT_LABELS = frozenset("0123456789")


@dataclass
class FretGlyph:
    """A fret-glyph candidate that passed the geometric pre-filter (page pixels)."""
    page: int
    system: int
    line: int                   # string line, 0 = top (high e)
    x: int
    y: int
    w: int
    h: int
    crop: np.ndarray            # uint8, 1 = ink
    match: glyphs.Match | None = None
    doubt: str = ""             # a second reading, named in the one WARNING about this glyph (welded mark)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2


@dataclass
class RawNote:
    string: int                 # GP numbering: 0 = low E .. 5 = high e
    fret: int
    dead: bool
    tie_dest: bool
    match: glyphs.Match         # weakest glyph of the token
    uncertain: bool = False     # a doubt beyond the glyph match (two-digit reading), warned where it was decided
    ringed: bool = False        # drawn inside a ring: a long note (architecture §4.3 rule 12)
    ghost: bool = False         # parenthesised but not a tie (pipeline.check_ties): written as a ghost note
    head: str = ""              # staff head over a parenthesised fret: "diamond" | "unsure" | "" (stems.mark_heads)
    hopo_origin: bool = False   # first note of a hammer-on / pull-off (annotations.read_hopos)
    hopo_dest: bool = False     # ... its second note
    slide: int = 0              # GP8 Slide flags: 16 = slide in from below, 32 = from above (stems.read_slides)


@dataclass
class RhythmMark:
    """Printed rhythm of one event, filled by stems.mark_bars (ADR 0004 §1)."""
    value: int | None           # 1, 2, 4, 8, 16, 32 (None = unreadable)
    dots: int = 0
    tuplet: int | None = None   # e.g. 3; Phase 1 only warns
    rest: bool = False
    confidence: float = 1.0     # the stem's / rest's measured confidence (WP5b edits low-confidence marks first)
    fixed: bool = False         # from the ring / long-note rules (§4.4): WP5b never edits it
    staff: bool = False         # read from the standard staff above the TAB (WP5c), not from TAB rhythm marks


@dataclass
class RawEvent:
    x: float
    kind: str                   # "notes" | "rest" | "slash" | "tie" (stem only, §4.3)
    notes: list[RawNote]
    muted: bool = False         # slash drawn as X (muted strum)
    stroke: str | None = None
    mark: RhythmMark | None = None
    length: int | None = None   # resolved duration in 16ths (rhythm.to_bars)
    extent: tuple[float, float] | None = None   # x range of a wide head (hollow strum slash), None = a column at x
    brush: str | None = None    # strum arrow drawn in the staff beside the chord: "down" | "up" (stems.strum_arrows)
    fermata: bool = False       # a fermata over it (annotations.read_fermatas)
    hairpin: str | None = None  # "Crescendo" | "Decrescendo": under a hairpin (stems.read_hairpins)
    grace: RawNote | None = None    # small stemless fret played on-beat just before it (stems.read_graces, ADR 0008)
    grace_x: float | None = None    # x of the mark the grace was read from (put back as unexplained if unconfirmed)

    @property
    def ringed(self) -> bool:
        return any(n.ringed for n in self.notes)


@dataclass
class RawBar:
    page: int
    system: int
    slot: int
    x0: int
    x1: int
    events: list[RawEvent]
    chords: list[RawChord]      # filled by the pipeline (old Summer chord reader until WP6)
    unexplained: list[float]    # x of marks in the staff no rule explains
    restored: bool = False      # a dropped narrow segment that holds notes (architecture §4.2)
    span: int | None = None     # printed bars it was resolved as (rhythm.to_bars); None = not resolved yet
    staff_missing: list[float] = field(default_factory=list)   # x of note columns the standard staff did not give
    held_voice: bool = False    # a longer note of another voice is held under a column (written up to the next onset)
    edge: bool = False          # a bound is the end of the staff lines, not a barline: in a tape view a partial bar,
                                # never emitted (ADR 0007 §3); in a page-turn video a bar without an edge barline


@dataclass
class SystemRead:
    """First pass over one system: candidates with their matches, before the per-video consensus."""
    page: int
    index: int
    system: staff.System
    t: float                    # page start time, s (locations in warnings)
    glyphs: list[FretGlyph]
    marks: list[tuple[float, float, int, int]]   # (x, y, w, h) of other marks >= layout.MARK_MIN_S
    stem_xs: list[float] = field(default_factory=list)   # x of every stem (two-digit column cue)
    digit_w: float = 0.0        # the video's median single-digit box width, px (set by consensus; 0 = this system's)
    work_scale: float = 1.0     # profile.work_scale (locations in working px when != 1)
    ring_ink: np.ndarray | None = None   # band ink without the digit glyphs (lines removed): rings around frets
    band: tuple[int, int] = (0, 0)       # (top, left) of ring_ink in page pixels
    ring_holes: np.ndarray | None = None  # label image (band coords) of closed rings' filled outlines (rule 12b), 0 = none
    arcs: int = 0               # tie/slur arcs not converted (ConversionResult.technique_marks, WP7)
    dropped: int = 0            # fret marks below the hard floor, not written (ConversionResult.dropped_marks, D1)
    tape: bool = False          # a view of a tape video (ADR 0007): edge segments are partial bars, not restored
    width: int = 0              # page width (px): in tape mode only a staff end at the frame edge is a cut

    def at(self, x: float, line: int | None = None) -> str:
        """Location text of x (and string line) on this system's page."""
        return where(self.page, self.t, x, line, self.work_scale, self.index)


def clock(t: float) -> str:
    """mm:ss.s of a time in seconds (rounded to 0.1 s first, so 179.96 s is 03:00.0, qa-glyph F-5c-a)."""
    m, sec = divmod(round(t, 1), 60)
    return f"{int(m):02d}:{sec:04.1f}"


PLACE = ["page"]                # what a location calls a page: "view" while a tape video is converted (cr-p2 d)


@contextlib.contextmanager
def places(word: str):
    """Locations call pages `word` inside the block (tape mode: "view N @ mm:ss")."""
    PLACE.append(word)
    try:
        yield
    finally:
        PLACE.pop()


def where(page: int, t: float, x: float, line: int | None = None, scale: float = 1.0, system: int = 0) -> str:
    """Location text for warnings: page (a view in tape mode), time in the video, system (when not the page's first;
    'Notes to check' needs it to find the bar, cr-wp7 M3), string, x (marked as working pixels when the frames were
    downscaled by `scale` != 1, ADR 0006)."""
    text = f"{PLACE[-1]} {page + 1} @ {clock(t)}"
    if system:
        text += f", system {system + 1}"
    if line is not None:
        text += f", string {line + 1}"
    return f"{text}, x={x:.0f}" + (" (working px)" if scale != 1 else "")


def _band(mask: np.ndarray, system: staff.System) -> tuple[np.ndarray, int, int]:
    s = system.s
    top = max(0, int(system.string_y[0] - layout.FRET_REACH_S * s))
    bottom = min(mask.shape[0], int(np.ceil(system.string_y[-1] + layout.FRET_REACH_S * s)) + 1)
    x0, x1 = max(0, system.x0), min(mask.shape[1], system.x1 + 1)
    return mask[top:bottom, x0:x1].astype(np.uint8), top, x0


def _structure(region: np.ndarray, s: float) -> tuple[np.ndarray, np.ndarray]:
    """(glyph mask, vertical structures) of a band, uint8 0/1. Stems and barlines are taken before the lines are
    removed, otherwise line removal cuts a stem into line-to-line pieces (architecture §4.3)."""
    vertical = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((int(np.ceil(layout.STEM_OPEN_S * s)), 1), np.uint8))
    horizontal = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((1, int(np.ceil(layout.LINE_OPEN_S * s))), np.uint8))
    return region & (1 - vertical) & (1 - horizontal), vertical


def _stroke_slivers(region: np.ndarray, glyph: np.ndarray, vertical: np.ndarray, lines: list[float]) -> None:
    """Give back to the glyph mask the vertical runs at most SLIVER_MAX_W px wide that are slivers of a thicker curved
    stroke, not stems: ink beside them (left or right) on >= SLIVER_SIDE of their rows, on the left only and on the
    right only on >= SLIVER_ALTERNATE of them each (a scalloped chain), ink 2 px out on >= SLIVER_THICK (a stroke
    thicker than the run), crossing >= 2 string lines (marlboro bars 13, 25, 73: stacked tie parentheses joined into a
    wavy chain, the stem opening took 1-2 columns out of it and split each parenthesis). In place."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    width = region.shape[1]

    def column(c: int, rows: slice, h: int) -> np.ndarray:
        return region[rows, c] > 0 if 0 <= c < width else np.zeros(h, bool)

    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w > layout.SLIVER_MAX_W or sum(y <= ly <= y + h - 1 for ly in lines) < 2:
            continue
        rows = slice(y, y + h)
        lw, rw = column(x - 1, rows, h), column(x + w, rows, h)
        far = max(float(np.mean(column(x - 2, rows, h))), float(np.mean(column(x + w + 1, rows, h))))
        # a parenthesis chain bows to both sides of the run in turn (scalloped, cr-p2 R2-2: ink left only on some
        # rows and right only on others) and is a stroke thicker than the run; a stem with an anti-aliased partner
        # column is one-sided and thin
        if (np.mean(lw | rw) >= layout.SLIVER_SIDE and np.mean(lw & ~rw) >= layout.SLIVER_ALTERNATE
                and np.mean(rw & ~lw) >= layout.SLIVER_ALTERNATE and far >= layout.SLIVER_THICK):
            piece = lab[rows, x:x + w] == i
            vertical[rows, x:x + w][piece] = 0
            glyph[rows, x:x + w][piece] = region[rows, x:x + w][piece]


def _glyph_boxes(glyph: np.ndarray, s: float, extra: int = 0) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1) of glyph components found after the noise opening (`extra` px stronger).

    The box is that of the unopened component(s) under it, so the opening does not shave thin strokes (chauchau) off
    the crop; if those reach far beyond the opened box (a 1-px tie arc joining two digits, summer), the opened box
    grown by the opening size is used instead.
    """
    k = max(2, round(layout.NOISE_OPEN_S * s)) + extra     # below 2 px an opening removes nothing
    opened = cv2.morphologyEx(glyph, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    _, full_lab, full_st, _ = cv2.connectedComponentsWithStats(glyph, connectivity=8)
    boxes = set()
    for i in range(1, n):
        ox, oy, ow, oh, _ = st[i]
        ids = np.unique(full_lab[lab == i])
        ids = ids[ids > 0]
        x0, y0 = full_st[ids, 0].min(), full_st[ids, 1].min()
        x1 = (full_st[ids, 0] + full_st[ids, 2]).max()
        y1 = (full_st[ids, 1] + full_st[ids, 3]).max()
        if x0 < ox - k or y0 < oy - k or x1 > ox + ow + k or y1 > oy + oh + k:
            x0, y0 = max(0, ox - k + 1), max(0, oy - k + 1)
            x1, y1 = min(glyph.shape[1], ox + ow + k - 1), min(glyph.shape[0], oy + oh + k - 1)
        boxes.add((int(x0), int(y0), int(x1), int(y1)))
    return sorted(boxes)


def _merge_fragments(boxes: list[tuple[int, int, int, int, int]],
                     max_h: float = np.inf) -> list[tuple[int, int, int, int, int]]:
    """(line, x0, y0, x1, y1) boxes on one line overlapping >= 50 % in x are one glyph (chauchau's thin '5'), unless
    the union would be taller than `max_h` (a digit and a ring fragment below it, chauchau t=262 at 2x, qa F-E)."""
    out: list[tuple[int, int, int, int, int]] = []
    for b in sorted(boxes):
        if out and out[-1][0] == b[0]:
            p = out[-1]
            overlap = min(p[3], b[3]) - max(p[1], b[1])
            if overlap >= 0.5 * min(p[3] - p[1], b[3] - b[1]) and max(p[4], b[4]) - min(p[2], b[2]) <= max_h:
                out[-1] = (p[0], min(p[1], b[1]), min(p[2], b[2]), max(p[3], b[3]), max(p[4], b[4]))
                continue
        out.append(b)
    return out


def _in_barline(x0: float, x1: float, system: staff.System) -> bool:
    pad = layout.BARLINE_PAD_S * system.s
    return any(x0 < right + pad and left - pad < x1 for left, right in system.barlines)


def stroke_width(found: list[FretGlyph]) -> float | None:
    """Median stroke width of the confident digits (other than '1') of a system, px; None if fewer than 3."""
    widths = []
    for g in found:
        if g.match is not None and g.match.confident and g.match.label in DIGIT_LABELS - {"1"}:
            dt = cv2.distanceTransform(g.crop.astype(np.uint8), cv2.DIST_L2, 3)
            if dt.max() > 0:
                widths.append(2 * float(np.percentile(dt[dt > 0], 90)))
    return float(np.median(widths)) if len(widths) >= 3 else None


def _ring_digits(glyph: np.ndarray, found: list[FretGlyph], discarded: list, lines: list[float],
                 s: float, left: int, top: int, page: int, index: int) -> list[tuple[FretGlyph, tuple[int, ...]]]:
    """Digits touching a ring or frame drawn with a thicker stroke than the digits (dream t=8 circled column).

    For each fret-shaped mark that was discarded or read uncertain, ink that survives an opening as wide as the
    system's digit stroke is the ring; what remains must hold one digit-high component centred on the line that reads
    as a confident fret. Returns (glyph, band box of the original mark) pairs.
    """
    stroke = stroke_width(found)
    if stroke is None:
        return []
    k = int(np.ceil(stroke))
    digit_h = int(np.median([g.h for g in found if g.match.confident and g.match.label in DIGIT_LABELS]))
    boxes = [d[:5] for d in discarded]
    boxes += [(g.line, g.x - left, g.y - top, g.x + g.w - left, g.y + g.h - top) for g in found
              if not g.match.confident]
    out = []
    for line, x0, y0, x1, y1 in boxes:
        piece = glyph[y0:y1, x0:x1]
        ring = cv2.morphologyEx(piece, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        if not ring.any():
            continue
        # one pixel around the ring is its anti-aliased edge at any resolution, so the dilation is not scaled with s
        rest = piece & (1 - cv2.dilate(ring, np.ones((3, 3), np.uint8)))
        n, lab, st, _ = cv2.connectedComponentsWithStats(rest, connectivity=8)
        for i in range(1, n):
            x, y, w, h, _ = st[i]
            cy = y0 + y + h / 2
            if not (layout.DIGIT_H_S[0] * s <= h <= layout.DIGIT_H_S[1] * s and abs(cy - lines[line]) <= layout.LINE_DIST_S * s):
                continue
            crop = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
            # a sliver of the ring's inner edge can stay attached above or below the digit: also try the digit-high
            # windows at the top and at the bottom of the residue
            tries = [(0, h)] + ([(0, digit_h), (h - digit_h, h)] if h > digit_h + 1 else [])
            best = max(((a, b, glyphs.match(crop[a:b], "fret")) for a, b in tries), key=lambda c: c[2].score)
            a, b, m = best
            if m.confident and m.label in NOTE_LABELS:
                g = FretGlyph(page, index, line, int(x0 + x + left), int(y0 + y + a + top), int(w), int(b - a),
                              crop[a:b].copy(), m)
                out.append((g, (x0, y0, x1, y1)))
                break
    return out


def _rest_of_window(crop: np.ndarray, a: int, b: int, s: float) -> np.ndarray | None:
    """The part of `crop` outside columns a:b if it holds a digit-high component (after the noise opening), else None:
    an arc tail is flat, a digit is not (cr-frets B1)."""
    rest = crop.copy()
    rest[:, a:b] = 0
    k = max(2, round(layout.NOISE_OPEN_S * s))
    opened = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    return rest if any(st[i, 3] >= layout.DIGIT_H_S[0] * s for i in range(1, n)) else None


def _end_window(crop: np.ndarray, s: float,
                labels: frozenset[str] = NOTE_LABELS) -> tuple[int, int, int, int, glyphs.Match] | None:
    """A confident glyph of `labels` at the left or right end of a component, or None.

    Windows END_WINDOW_MIN_S .. DIGIT_MAX_W_S wide anchored at each end are matched (rows trimmed to their ink); the end is
    accepted only if layout.END_WINDOW_STABLE consecutive widths read the same confident label. Returns (x0, x1, y0, y1,
    match) in crop coordinates for the best-scoring window.
    """
    h, w = crop.shape
    best = None
    for side in ("left", "right"):
        run: list[tuple[int, int, int, int, glyphs.Match]] = []
        for width in range(max(2, int(layout.END_WINDOW_MIN_S * s)), min(w - 1, int(layout.DIGIT_MAX_W_S * s)) + 1):
            a, b = (0, width) if side == "left" else (w - width, w)
            rows = np.flatnonzero(crop[:, a:b].any(axis=1))
            if rows.size == 0:
                run = []
                continue
            ra, rb = int(rows[0]), int(rows[-1]) + 1
            m = glyphs.match(crop[ra:rb, a:b], "fret")
            if m.confident and m.label in labels and (not run or run[-1][4].label == m.label):
                run.append((a, b, ra, rb, m))
            else:
                run = [(a, b, ra, rb, m)] if m.confident and m.label in labels else []
            if len(run) >= layout.END_WINDOW_STABLE:
                top = max(run, key=lambda c: c[4].score)
                if best is None or top[4].score > best[4].score:
                    best = top
    return best


def _split_match(crop: np.ndarray) -> list[tuple[int, int, glyphs.Match]]:
    """Cut at the minimum ink column of the middle third (ADR 0002 §5); kept only if both halves are confident fret
    labels (digits, X, parentheses) and at least one is a digit."""
    w = crop.shape[1]
    lo, hi = w // 3, w - w // 3
    if hi <= lo:
        return []
    cut = lo + int(np.argmin(crop[:, lo:hi].sum(axis=0)))
    halves = [(0, cut), (cut, w)]
    out = []
    for a, b in halves:
        cols = np.flatnonzero(crop[:, a:b].any(axis=0))
        if cols.size == 0:
            return []
        a, b = a + int(cols[0]), a + int(cols[-1]) + 1
        rows = np.flatnonzero(crop[:, a:b].any(axis=1))
        m = glyphs.match(crop[rows[0]:rows[-1] + 1, a:b], "fret")
        if not (m.confident and m.label in NOTE_LABELS | PAREN_LABELS):
            return []
        out.append((a, b, m))
    return out if any(m.label in DIGIT_LABELS for _, _, m in out) else []


def _clef_end(loose: list[tuple[int, int, int, int]], found: list[FretGlyph], system: staff.System) -> int | None:
    """Page x just after the TAB clef (letters T, A, B stacked over the lines at the staff start), or None.

    Line removal cuts the clef letters into pieces, some of them digit-sized. The clef is the first column of marks
    (pieces chained by x overlap) starting within layout.CLEF_REACH_S of the staff start, spanning at least layout.CLEF_LINES string
    lines, in which fewer than half of the digit-sized pieces read as confident frets (a chord at the start of the
    first bar reads confidently; chauchau's clef 'B' piece reads '1' 0.77, uncertain).

    Args:
        loose: Page boxes (x0, y0, x1, y1) of marks that failed the pre-filter and of vertical strokes (the clef
            letters' stems are taken as stems).
        found: Pre-filtered glyphs with their first-pass matches.
        system: The system.
    """
    s = system.s
    reach = system.x0 + layout.CLEF_REACH_S * s
    # a barline opening the staff comes before the clef; an instrument label left of it is not the clef (chauchau)
    start = system.barlines[0][1] if system.barlines and system.barlines[0][0] <= reach else system.x0
    items = [(b, None) for b in loose if start <= b[0] <= reach]
    items += [((g.x, g.y, g.x + g.w, g.y + g.h), g) for g in found if start <= g.x <= reach]
    items.sort(key=lambda it: it[0][0])
    column: list[tuple[tuple[int, int, int, int], FretGlyph | None]] = []
    right = -1
    for box, g in items:
        if column and box[0] > right:
            break
        column.append((box, g))
        right = max(right, box[2])
    if not column:
        return None
    y0, y1 = min(b[1] for b, _ in column), max(b[3] for b, _ in column)
    if sum(y0 <= y <= y1 for y in system.string_y) < layout.CLEF_LINES:
        return None
    pieces = [g for _, g in column if g is not None]
    if pieces and sum(g.match.confident and g.match.label in NOTE_LABELS for g in pieces) >= 0.5 * len(pieces):
        return None
    return right + int(np.ceil(layout.BARLINE_PAD_S * s))


def _without_time_signatures(marks: list[tuple[float, float, int, int]], system: staff.System, starts: list[int],
                             at: partial) -> list[tuple[float, float, int, int]]:
    """Marks without the time-signature columns (ADR 0005 §5), counted at INFO "clef/time signature".

    At each bar start (after the clef, after every barline), the marks starting within TIME_SIG_REACH_S that chain by
    x overlap from the leftmost form a column; it is a time signature when it covers >= TIME_SIG_LINES string lines and
    its height fits two stacked digits of TIME_SIG_DIGIT_H_S each (line removal cuts the digits into pieces).
    """
    s = system.s
    drop: set[int] = set()
    for start in starts:
        near = sorted((m[0] - m[2] / 2, i) for i, m in enumerate(marks)
                      if start <= marks[i][0] - marks[i][2] / 2 <= start + layout.TIME_SIG_REACH_S * s)
        column, right = [], -1.0
        for x0, i in near:
            if column and x0 > right:
                break
            column.append(i)
            right = max(right, marks[i][0] + marks[i][2] / 2)
        if not column:
            continue
        y0 = min(marks[i][1] - marks[i][3] / 2 for i in column)
        y1 = max(marks[i][1] + marks[i][3] / 2 for i in column)
        lines = sum(y0 <= y <= y1 for y in system.string_y)
        lo, hi = (2 * h * s for h in layout.TIME_SIG_DIGIT_H_S)
        if lines >= layout.TIME_SIG_LINES and lo <= y1 - y0 <= hi:
            drop.update(column)
            log.info("%s: clef/time signature: %d mark pieces not counted", at(marks[column[0]][0]), len(column))
    return [m for i, m in enumerate(marks) if i not in drop]


def _detached_flag(box: tuple[int, int, int, int], others: list[tuple[int, ...]], gap: int) -> tuple[int, ...] | None:
    """A small piece ending within `gap` px left of `box`, inside the top half of its rows (a broken-off '1' flag)."""
    x0, y0, x1, y1 = box
    for o in others:
        b = o[-4:]
        if 0 <= x0 - b[2] <= gap and y0 <= b[1] and b[3] <= (y0 + y1) / 2 and b[3] - b[1] < (y1 - y0) / 2:
            return b
    return None


def _unread_parentheses(found: list[FretGlyph], loose: list[tuple[int, int, int, int]], keep: np.ndarray,
                        lines: list[float], s: float, left: int, top: int, at) -> None:
    """Rule 11 guarantee (architect, F-A family): a parenthesis-shaped mark on a fret's line within PAREN_GAP_S of
    it that did not become a glyph is reported (the tie or harmonic mark is lost)."""
    for g in found:
        if g.match is None or g.match.label not in DIGIT_LABELS:
            continue
        gy = lines[g.line] + top
        for x0, y0, x1, y1 in loose:
            px0, px1 = x0 + left, x1 + left
            gap = max(g.x - px1, px0 - (g.x + g.w))
            if not (0 <= gap <= layout.PAREN_GAP_S * s and abs((y0 + y1) / 2 + top - gy) <= layout.MARK_BAND_S * s
                    and y1 - y0 >= layout.DIGIT_H_S[0] * s / 2 and x1 - x0 <= layout.PAREN_GAP_S * s):
                continue
            m = glyphs.match(keep[y0:y1, x0:x1], "fret")
            if m.label in PAREN_LABELS:
                log.warning("%s: [note] parenthesis beside fret %s not read (tie/harmonic lost?)",
                            at((px0 + px1) / 2, g.line),
                            g.match.label)


def _plain_bar(piece: np.ndarray, junction: tuple[int, int] = (0, 0)) -> bool:
    """Ink is a plain vertical bar: at least 3x taller than its stroke and no row wider than the typical row.

    Rows junction[0]:junction[1] (where a string line crosses the piece) are not compared: a stem is a pixel wider
    where it meets a line (summer frame 3319), while a '1' differs from a bar by its flag and foot, away from the line.
    """
    rows = [np.flatnonzero(r) for k, r in enumerate(piece) if r.any() and not junction[0] <= k < junction[1]]
    if len(rows) < 3:
        return False
    widths = np.array([r[-1] - r[0] + 1 for r in rows])
    stroke = float(np.median(widths))
    return piece.shape[0] >= 3 * stroke and widths.max() <= stroke


def _unjoin(boxes: list[tuple[int, int, int, int]], glyph: np.ndarray, s: float) -> list[tuple[int, int, int, int]]:
    """Components larger than a digit are re-taken with a stronger opening inside their box, which breaks thin
    connectors such as tie arcs that join a chord to its tied copy (summer); digit-sized components are unchanged."""
    out = []
    for x0, y0, x1, y1 in boxes:
        if y1 - y0 <= layout.DIGIT_H_S[1] * s and x1 - x0 <= layout.DIGIT_MAX_W_S * s:
            out.append((x0, y0, x1, y1))
            continue
        parts = _glyph_boxes(glyph[y0:y1, x0:x1], s, extra=max(1, round(layout.ARC_BREAK_S * s)))
        # specks the opening leaves behind (the tips of a tall parenthesis) are not marks: rejoined by
        # _merge_fragments they made a phantom unread parenthesis (qa-glyph G2)
        parts = [p for p in parts if max(p[2] - p[0], p[3] - p[1]) >= layout.MARK_MIN_S * s] or parts
        out += [(x0 + a, y0 + b, x0 + c, y0 + d) for a, b, c, d in parts] or [(x0, y0, x1, y1)]
    return sorted(set(out))


def _stack_pieces(boxes: list[tuple[int, int, int, int]], glyph: np.ndarray, lines: list[float],
                  s: float) -> list[tuple[int, int, int, int]]:
    """A component taller than a digit that spans two or more string lines (stacked tie parentheses joined
    into one column, summer) is cut at the mid-lines into one piece per line; other boxes pass unchanged."""
    out = []
    for x0, y0, x1, y1 in boxes:
        inside = [k for k, y in enumerate(lines) if y0 <= y <= y1]
        if y1 - y0 <= layout.DIGIT_H_S[1] * s or len(inside) < 2:
            out.append((x0, y0, x1, y1))
            continue
        for k in inside:
            a = max(y0, int(np.ceil((lines[k - 1] + lines[k]) / 2)) if k > 0 else y0)
            b = min(y1, int((lines[k] + lines[k + 1]) / 2) if k + 1 < len(lines) else y1)
            piece = glyph[a:b, x0:x1]
            rows, cols = np.flatnonzero(piece.any(axis=1)), np.flatnonzero(piece.any(axis=0))
            if rows.size:
                out.append((x0 + int(cols[0]), a + int(rows[0]), x0 + int(cols[-1]) + 1, a + int(rows[-1]) + 1))
    return out


def read_system(mask: np.ndarray, system: staff.System, page: int = 0, index: int = 0, t: float = 0.0,
                work_scale: float = 1.0) -> SystemRead:
    """First pass over one system: fret-glyph candidates (geometric pre-filter, architecture §4.3) with first-pass
    matches, stem positions and other marks (rests, slashes and stem-only ties: stems.py, WP5a).

    Args:
        mask: Ink mask of the page (bool, page size).
        system: The system's geometry.
        page: Page index (locations).
        index: System index on the page.
        t: Page start time in s (locations).
        work_scale: The video's working scale (locations).

    Returns:
        The SystemRead; run `consensus` over all reads of a video, then `finalize` each.
    """
    s = system.s
    at = partial(where, page, t, scale=work_scale, system=index)
    region, top, left = _band(mask, system)
    glyph, vertical = _structure(region, s)
    lines = [y - top for y in system.string_y]
    _stroke_slivers(region, glyph, vertical, lines)
    holes, ring, glued = _column_rings(glyph, vertical, lines, s,      # rule 12b, before the string bands
                                [(a - left, b - left) for a, b in system.barlines])
    if ring is not None:
        glyph, vertical, region = glyph & (1 - ring), vertical & (1 - ring), region & (1 - ring)
    keep = region & (1 - vertical)              # crops keep line pixels inside the glyph box (chauchau: line abuts)
    detach = int(np.ceil(layout.DETACH_S * s))

    def detached(x0: int, y0: int, x1: int, y1: int) -> bool:
        above = vertical[max(0, y0 - detach):y0, x0:x1].any(axis=0).mean() if y0 > 0 else 0.0
        below = vertical[y1:y1 + detach, x0:x1].any(axis=0).mean() if y1 < vertical.shape[0] else 0.0
        return max(above, below) < layout.DETACH_COVER

    def side_stem(x0: int, y0: int, x1: int, y1: int) -> tuple[int, int] | None:
        """Columns (a, b) of stem ink touching the box's side over layout.SIDE_CONTACT of its height, else None."""
        for x, step in ((x0 - 1, -1), (x1, 1)):
            if 0 <= x < vertical.shape[1] and vertical[y0:y1, x].sum() >= layout.SIDE_CONTACT * (y1 - y0):
                end = x
                while 0 <= end + step < vertical.shape[1] and vertical[y0:y1, end + step].sum() >= layout.SIDE_CONTACT * (y1 - y0):
                    end += step
                return (min(x, end), max(x, end) + 1)
        return None

    def stem_continues(x0: int, y0: int, x1: int, y1: int) -> bool:
        """Rule 1: stem ink in columns x0:x1 above or below the piece, with nothing in between but fret glyphs of
        this column (pre-filter candidates overlapping these columns) and empty rows."""
        column = [b for b in centred if b[1] < x1 and x0 < b[3]]

        def clear(rows: range) -> bool:
            empty = 0
            for r in rows:
                ink = np.flatnonzero(glyph[r, x0:x1]) + x0
                if ink.size and not any(b[2] <= r < b[4] and b[1] <= ink.min() and ink.max() < b[3] for b in column):
                    return False
                empty = 0 if ink.size else empty + 1
                if empty > layout.STEM_GAP_S * s:      # a stem drawn through the column leaves no long empty stretch
                    return False
            return True

        stem_rows = np.flatnonzero(vertical[:, x0:x1].any(axis=1))
        below = stem_rows[stem_rows >= y1]
        above = stem_rows[stem_rows < y0]
        end = max(1, round(layout.JUNCTION_S * s))      # the opening leaves a pixel or two of the stem's end outside it
        return bool((below.size and clear(range(y1, int(below[0]) - end)))
                    or (above.size and clear(range(int(above[-1]) + 1 + end, y0))))

    def stem_one_way(a: int, b: int, y0: int, y1: int) -> bool:
        """The stem ink in columns a:b leaves the box rows y0:y1 on one side only, by at least layout.STEM_FROM_S."""
        rows = np.flatnonzero(vertical[:, a:b].any(axis=1))
        if rows.size == 0:
            return False
        runs = np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)
        run = next((r for r in runs if r[0] <= y1 and r[-1] >= y0), None)
        if run is None:
            return False
        up, down = y0 - run[0], run[-1] + 1 - y1
        reach = layout.STEM_FROM_S * s
        return (up <= detach and down >= reach) or (down <= detach and up >= reach)

    centred, off = [], []
    for x0, y0, x1, y1 in _stack_pieces(_unjoin(_glyph_boxes(glyph, s), glyph, s), glyph, lines, s):
        line = int(np.argmin([abs((y0 + y1) / 2 - y) for y in lines]))
        (centred if abs((y0 + y1) / 2 - lines[line]) <= layout.LINE_DIST_S * s else off).append((line, x0, y0, x1, y1))
    # halves of a glyph cut apart by line removal (interstellar's parentheses: the line runs through them) are each
    # off-centre; they rejoin when their union is centred on the line
    loose = []
    for b in _merge_fragments(off, layout.PAREN_MAX_H_S * s):     # halves of one glyph, not a mark above it
        if b not in off and abs((b[2] + b[4]) / 2 - lines[b[0]]) <= layout.LINE_DIST_S * s:
            centred.append(b)
        else:
            loose += [p[1:] for p in off if p[0] == b[0] and b[1] <= p[1] and p[3] <= b[3]] if b not in off else [b[1:]]
    found: list[FretGlyph] = []
    discarded: list[tuple[int, int, int, int, int, str]] = []   # fret-shaped marks dropped by a rule, with the reason
    stem_pieces = 0
    for line, x0, y0, x1, y1 in _merge_fragments(centred, layout.DIGIT_H_S[1] * s):
        w, h = x1 - x0, y1 - y0
        ok_h = layout.DIGIT_H_S[0] * s <= h <= layout.DIGIT_H_S[1] * s
        tall_paren = layout.DIGIT_H_S[1] * s < h <= layout.PAREN_MAX_H_S * s
        ok_w = w <= layout.DIGIT_MAX_W_S * s and h <= layout.DIGIT_MAX_ASPECT * w
        if not (ok_h or tall_paren):
            loose.append((x0, y0, x1, y1))
            continue
        # from here the mark is fret-shaped (digit-high, centred on a line): dropping it needs a located WARNING
        if _in_barline(x0 + left, x1 + left, system) or not detached(x0, y0, x1, y1):
            reason = "inside a barline" if _in_barline(x0 + left, x1 + left, system) else "a stem continues from it"
            discarded.append((line, x0, y0, x1, y1, reason))
            loose.append((x0, y0, x1, y1))
            continue
        stem = side_stem(x0, y0, x1, y1)
        if stem is not None:
            # the rest of a larger glyph whose stroke was taken as a stem (clef letters, dream), or a digit whose own
            # stroke continues as its stem (a '1' at the top of a stem, dream t=8 s): with the stem columns given back
            # inside its rows it must read as a confident fret, else it is not a fret
            flag = _detached_flag((x0, y0, x1, y1), off + centred, max(2, round(layout.NOISE_OPEN_S * s)))
            a, b = min(x0, stem[0]), max(x1, stem[1])
            if flag is not None:
                a, y0 = min(a, flag[0]), min(y0, flag[1])
            crop = region[y0:y1, a:b].copy()
            m = glyphs.match(crop, "fret") if ok_h and stem_one_way(stem[0], stem[1], y0, y1) else None
            if m is not None and m.confident and m.label in NOTE_LABELS:
                found.append(FretGlyph(page, index, line, a + left, y0 + top, b - a, y1 - y0, crop, m))
                log.debug("%s: fret '%s' read with its stem", at(a + left, line), m.label)
            else:
                discarded.append((line, x0, y0, x1, y1, "joined to a stem on its side"))
                loose.append((x0, y0, x1, y1))
            continue
        if tall_paren:
            m = glyphs.match(keep[y0:y1, x0:x1], "fret")
            if ok_w and m.label in PAREN_LABELS and m.confident:
                found.append(FretGlyph(page, index, line, x0 + left, y0 + top, w, h, keep[y0:y1, x0:x1].copy(), m))
            else:
                discarded.append((line, x0, y0, x1, y1, f"taller than a digit, read '{m.label}' {m.score:.2f}"))
                loose.append((x0, y0, x1, y1))
            continue
        flag = _detached_flag((x0, y0, x1, y1), off + centred, max(2, round(layout.NOISE_OPEN_S * s)))
        cross = int(round(lines[line])) - y0
        junction = (cross - max(1, round(layout.JUNCTION_S * s)), cross + max(1, round(layout.JUNCTION_S * s)) + 1)
        if flag is not None and _plain_bar(glyph[y0:y1, x0:x1], junction):
            # a '1' whose flag broke off its stem (dream t=8 s): the stem gets its flag back
            x0, y0, x1, y1 = min(x0, flag[0]), min(y0, flag[1]), max(x1, flag[2]), max(y1, flag[3])
            w, h = x1 - x0, y1 - y0
            shift = int(round(lines[line])) - y0 - cross
            junction = (junction[0] + shift, junction[1] + shift)
        crop = keep[y0:y1, x0:x1].copy()
        if _plain_bar(glyph[y0:y1, x0:x1], junction) and stem_continues(x0, y0, x1, y1):
            # a stem drawn through a chord is cut by its digits into pieces that are digit-high, centred on an empty
            # string and detached (summer page@4368 x=214); the stem resumes in the same columns, past nothing but
            # the column's other frets (rule 1, architecture §4.3).
            # A plain bar without that continuation goes to the matcher (a flagless '1' must not vanish silently).
            stem_pieces += 1           # positively a stem piece (explained), counted at INFO
            continue
        whole = glyphs.match(crop, "fret") if ok_w else None
        if whole is not None and whole.confident and whole.label in NOTE_LABELS | PAREN_LABELS:
            found.append(FretGlyph(page, index, line, x0 + left, y0 + top, w, h, crop, whole))
            continue
        # two glyphs joined (touching digits '12', ADR 0002 §5; '(' joined to its digit by a tie arc, summer)
        halves = _split_match(crop) if h <= layout.DIGIT_MAX_ASPECT * w and w <= layout.SPLIT_MAX_W_S * s else []
        if halves:
            for a, b, m in halves:
                found.append(FretGlyph(page, index, line, x0 + a + left, y0 + top, b - a, h, crop[:, a:b], m))
            log.debug("%s: glyph split into '%s'", at(x0 + left, line), "".join(m.label for _, _, m in halves))
        elif whole is not None:
            # an uncertain mark may be a glyph with a tie-arc tail welded on ('(' at the end of an arc, summer page 5):
            # a stable confident window at one end that scores above the whole box replaces it (lead approval),
            # unless the rest of the mark is digit-high (two welded digits, cr-frets B1): then the whole mark stays
            # uncertain and the WARNING names both readings
            end = _end_window(crop, s, NOTE_LABELS | PAREN_LABELS)
            if end is not None and end[4].score > whole.score and _rest_of_window(crop, end[0], end[1], s) is None:
                a, b, ra, rb, m = end
                found.append(FretGlyph(page, index, line, x0 + a + left, y0 + ra + top, b - a, rb - ra,
                                       crop[ra:rb, a:b].copy(), m))
                log.debug("%s: '%s' read at one end of an uncertain mark ('%s' %.2f)", at(x0 + a + left, line),
                          m.label, whole.label, whole.score)
            else:
                doubt = ""
                if end is not None and end[4].score > whole.score:
                    doubt = (f"; one end reads '{end[4].label}' ({end[4].score:.2f}) but the rest of the "
                             f"{w}x{h} mark is digit-sized and unread")
                found.append(FretGlyph(page, index, line, x0 + left, y0 + top, w, h, crop, whole, doubt))
        elif (end := _end_window(crop, s)) is not None and _rest_of_window(crop, end[0], end[1], s) is None:
            # a digit with a tie arc welded to it (dream t=105 x=1364): the digit sits at one end of the component
            a, b, ra, rb, m = end
            found.append(FretGlyph(page, index, line, x0 + a + left, y0 + ra + top, b - a, rb - ra,
                                   crop[ra:rb, a:b].copy(), m))
            log.debug("%s: '%s' read at one end of a wider mark (attached arc)", at(x0 + a + left, line),
                      m.label)
        else:
            discarded.append((line, x0, y0, x1, y1, "wider than a digit and not two digits"))
            loose.append((x0, y0, x1, y1))
    for g in found:
        if g.match is None:
            g.match = glyphs.match(g.crop, "fret")
        lost = 0 if glued is None else int(glued[max(0, g.y - top - 1):g.y - top + g.h + 1,
                                                  max(0, g.x - left - 1):g.x - left + g.w + 1].sum())
        if lost > layout.RING_CUT_MAX * (lost + int(g.crop.sum())):
            # ring and fret cannot be separated cleanly: the reading stands, uncertain and warned (cr-frets R1)
            g.doubt = g.doubt or f"; the fret touches its ring ({lost} px cut)"
            g.match = glyphs.Match(g.match.label, g.match.score, g.match.runner_up,
                                   max(g.match.runner_score, g.match.score))
    if holes is not None:
        _hidden_under_rings(holes, ring, found, lines, s, left, top, at)
    rings = _ring_digits(glyph, found, discarded, lines, s, left, top, page, index)
    if rings:
        for g, box in rings:
            found = [f for f in found if not (f.line == g.line and f.x < g.x + g.w and g.x < f.x + f.w)] + [g]
            discarded = [d for d in discarded if d[1:5] != box]
            log.debug("%s: '%s' read inside a ring", at(g.cx, g.line), g.match.label)
    strokes = _vertical_boxes(vertical, system, left, top)
    clef = _clef_end([(a + left, b + top, c + left, d + top) for a, b, c, d in loose] + strokes, found, system)
    if clef is not None:
        cut = [g for g in found if g.x < clef]
        sure = [g for g in cut if g.match.confident and g.match.label in NOTE_LABELS]
        if sure:
            log.warning("%s: [note] TAB clef cut removes %d confident fret glyph(s) '%s'", at(clef), len(sure),
                        "".join(g.match.label for g in sure))
        log.debug("%s: TAB clef; %d glyph pieces before it ignored", at(clef), len(cut))
        found = [g for g in found if g.x >= clef]
        loose = [b for b in loose if b[0] + left >= clef]
        discarded = [d for d in discarded if d[1] + left >= clef]
    if stem_pieces:
        log.info("%s: %d stem pieces on empty strings ignored", at(system.x0), stem_pieces)
    for line, x0, y0, x1, y1, reason in discarded:
        log.warning("%s: [note] fret-shaped mark %dx%d not read (%s)", at((x0 + x1) / 2 + left, line),
                    x1 - x0, y1 - y0, reason)
    _unread_parentheses(found, loose, keep, lines, s, left, top, at)

    stem_tops = _stem_tops(vertical, system, left, top)
    marks = []
    arcs = 0
    in_barline: set[tuple[int, int]] = set()          # (line, x // s) already warned
    for x0, y0, x1, y1 in loose:
        w, h = x1 - x0, y1 - y0
        cy, cx = (y0 + y1) / 2, (x0 + x1) / 2 + left
        if _in_barline(x0 + left, x1 + left, system):
            # ink of fret size inside a barline group is never dropped silently (rule 11): a fret drawn over a
            # barline, or a curve staff took for one (WP4.1)
            line = int(np.argmin([abs(cy - y) for y in lines]))
            key = (line, int(cx // s))
            if (w >= layout.MARK_MIN_S * s and h >= layout.BARLINE_INK_H_S * s
                    and abs(cy - lines[line]) <= layout.BARLINE_INK_S * s
                    and key not in in_barline):
                in_barline.add(key)
                log.warning("%s: [note] ink %dx%d inside a barline not read (a fret over the barline?)",
                            at(cx, line), w, h)
            continue
        if max(w, h) < layout.MARK_MIN_S * s:
            continue
        if w >= layout.MARK_MIN_S * s and h >= layout.MARK_MIN_S * s and lines[0] - layout.MARK_BAND_S * s <= cy <= lines[-1] + layout.MARK_BAND_S * s:
            line = int(np.argmin([abs(cy - y) for y in lines]))
            if (glued is not None and abs(cy - lines[line]) <= layout.LINE_DIST_S * s
                    and glued[max(0, y0 - 1):y1 + 1, max(0, x0 - 1):x1 + 1].any()):
                # what the ring cut left of a fret glued to it: never swallowed as ring residue (cr-frets R1)
                log.warning("%s: [note] fret-shaped mark %dx%d not read (a fret cut by the ring around it?)",
                            at(cx, line), w, h)
                continue
            if w < layout.ARC_ASPECT * h:
                marks.append((cx, cy + top, w, h))
            else:
                arcs += 1
    if arcs:
        log.info("%s: [technique] %d tie/slur arcs not converted", at(system.x0), arcs)
    starts = ([clef] if clef is not None else []) + [b for _, b in system.barlines]
    marks = _without_time_signatures(marks, system, starts, at)
    ring_ink = (glyph | vertical).astype(bool)
    for g in found:
        if g.match.label not in PAREN_LABELS:   # a ring side read as '(' / ')' stays ring ink (cr-frets R2)
            ring_ink[g.y - top:g.y - top + g.h, g.x - left:g.x - left + g.w] = False
    return SystemRead(page, index, system, t, found, marks, [x for x, _ in stem_tops],
                      work_scale=work_scale, ring_ink=ring_ink, band=(top, left), ring_holes=holes, arcs=arcs,
                      width=mask.shape[1])


def _vertical_boxes(vertical: np.ndarray, system: staff.System, left: int, top: int) -> list[tuple[int, int, int, int]]:
    """Page boxes of vertical runs that are not barlines (stems, clef letter strokes)."""
    n, _, st, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, _ = st[i]
        if w <= layout.STEM_MAX_W_S * system.s and not _in_barline(x + left, x + w + left, system):
            out.append((int(x + left), int(y + top), int(x + w + left), int(y + h + top)))
    return out


def _stem_tops(vertical: np.ndarray, system: staff.System, left: int, top: int) -> list[tuple[float, float]]:
    """(x, top y) in page pixels of vertical runs that are not barlines (stems)."""
    return [((x0 + x1) / 2, float(y0)) for x0, y0, x1, y1 in _vertical_boxes(vertical, system, left, top)]


def tie_arc(crop: np.ndarray, top: int, line_y: float, s: float, stroke: float | None) -> bool:
    """Rule 13 (§4.3): a candidate on a string line is a tie/slur arc, not a fret, if, on its ink with the line's own
    rows removed (the line closes an arc's open side), it has (i) no hole, (ii) a skeleton with exactly 2 end points
    and no branch point, (iii) end points differing in y by <= ARC_END_DY x their x-distance, (iv) at most one ink run
    per column and (v) a stroke (2 x p90 of the distance transform) <= the system's median digit stroke. Every digit
    fails (i)-(iii): 0 4 6 8 9 have a hole, a footed 1, X, 4 and welded pairs branch, 2 3 5 7 end far apart in y.
    The caller applies it to candidates whose fret match is not confident only.

    Args:
        crop: The candidate's ink (1 = ink).
        top: Page y of the crop's first row.
        line_y: Page y of the string line the candidate sits on.
        s: Line spacing.
        stroke: `stroke_width` of the system's confident digits; None = unknown (the rule does not fire).
    """
    if stroke is None:
        return False
    c = crop.astype(np.uint8).copy()
    for r in range(c.shape[0]):
        if abs(top + r - line_y) <= layout.ARC_LINE_S * s and c[r].mean() >= layout.ARC_LINE_FILL:
            c[r] = 0
    cols = np.flatnonzero(c.any(axis=0))
    if len(cols) < 2:
        return False
    c = c[:, cols[0]:cols[-1] + 1]
    rows = np.flatnonzero(c.any(axis=1))
    c = c[rows[0]:rows[-1] + 1]
    n, _ = cv2.connectedComponents(np.pad(1 - c, 1, constant_values=1), connectivity=4)
    if n - 2 > 0:                                                    # (i) a hole
        return False
    skeleton = _thin(c)
    groups = _neighbour_groups(skeleton)
    ends = np.argwhere(skeleton.astype(bool) & (groups == 1))
    if len(ends) != 2 or (skeleton.astype(bool) & (groups >= 3)).any():   # (ii)
        return False
    (y_a, x_a), (y_b, x_b) = ends
    if abs(y_a - y_b) > layout.ARC_END_DY * abs(x_a - x_b):          # (iii)
        return False
    if any(len(_runs(col)) > 1 for col in c.T):                      # (iv)
        return False
    dt = cv2.distanceTransform(c, cv2.DIST_L2, 3)
    return 2 * float(np.percentile(dt[dt > 0], 90)) <= stroke       # (v)


def tie_arcs(read: SystemRead, stroke: float | None) -> list[FretGlyph]:
    """Candidates of a system that rule 13 removes as tie/slur arcs: an uncertain match, the arc shape (`tie_arc`)
    AND the arc's context: it starts within ARC_NOTE_GAP_S of a confident fret on the same string line (a tie or
    slur leaves a note) and no stem lies within STEM_EVENT_DX_S of its centre (a note sits on its stem, an arc between
    a note and the next stem). The shape alone removes nothing (cr-frets W3: faint, broken digits can look like arcs).

    Args:
        read: The system's read after consensus.
        stroke: `stroke_width` of the system's confident digits (None: the rule does not fire).
    """
    s = read.system.s
    gap, reach = layout.ARC_NOTE_GAP_S * s, layout.STEM_EVENT_DX_S * s
    out = []
    for g in read.glyphs:
        if g.match is None or g.match.confident:
            continue
        beside = any(h is not g and h.line == g.line and h.match is not None and h.match.confident
                     and h.match.label in NOTE_LABELS and max(g.x - (h.x + h.w), h.x - (g.x + g.w)) <= gap
                     for h in read.glyphs)
        if not beside or any(abs(x - g.cx) <= reach for x in read.stem_xs):
            continue
        if tie_arc(g.crop, g.y, read.system.string_y[g.line], s, stroke):
            out.append(g)
    return out


def _ring(img: np.ndarray) -> list[np.ndarray]:
    """The 8 neighbours P2..P9 of every pixel (N, NE, E, SE, S, SW, W, NW), zero outside."""
    p = np.pad(img, 1)
    return [p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2]]


def _neighbour_groups(img: np.ndarray) -> np.ndarray:
    """Per pixel, the number of 0 -> 1 transitions around its 8 neighbours: 1 at an end point, >= 3 at a branch."""
    n = _ring(img)
    return sum(((n[k] == 0) & (n[(k + 1) % 8] == 1)).astype(np.uint8) for k in range(8))


def _thin(img: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning to a one-pixel, 8-connected skeleton (cv2.ximgproc is not bundled)."""
    img = (img > 0).astype(np.uint8)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2, p3, p4, p5, p6, p7, p8, p9 = _ring(img)
            count = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            first = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0) if step == 0 else \
                (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            drop = (img == 1) & (count >= 2) & (count <= 6) & (_neighbour_groups(img) == 1) & first
            if drop.any():
                img[drop] = 0
                changed = True
    return img


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index of each run of non-zero values."""
    idx = np.flatnonzero(on)
    if not len(idx):
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    return list(zip(idx[np.r_[0, cuts + 1]], idx[np.r_[cuts, len(idx) - 1]]))


def consensus(reads: list[SystemRead]) -> None:
    """Per-video consensus over every fret glyph of all reads (glyphs.consensus); replaces each glyph's match."""
    items = [(r, g) for r in reads for g in r.glyphs]
    if not items:
        return
    # the uncertain-cluster WARNING is emitted here, after rule 13: a crop removed as a tie/slur arc has its own
    # WARNING and no note, so no cluster WARNING may point at it (qa-staff)
    out = glyphs.consensus([g.crop for _, g in items], [g.match for _, g in items], "fret",
                           [r.at(g.cx, g.line) for r, g in items], [True] * len(items))
    for (_, g), m in zip(items, out):
        g.match = m
    arcs = {id(g) for r in reads for g in tie_arcs(r, stroke_width(r.glyphs))}
    clusters: dict[int, list[tuple[SystemRead, FretGlyph]]] = {}
    for r, g in items:
        clusters.setdefault(g.match.cluster, []).append((r, g))
    for k, members in sorted(clusters.items()):
        m = members[0][1].match
        places = [r.at(g.cx, g.line) for r, g in members if not g.doubt and id(g) not in arcs]
        if not m.confident and places:
            log.info("'fret' cluster %d uncertain: %d crops -> '%s' (%.2f, runner-up '%s' %.2f) at %s", k,
                        len(places), m.label, m.score, m.runner_up, m.runner_score, "; ".join(places))
    width = _digit_width([g for _, g in items])
    for r in reads:
        r.digit_w = width


def _digit_width(found: list[FretGlyph]) -> float:
    """Median box width of confident single digits other than '1' (all digits if there are none), px."""
    wide = [g.w for g in found if g.match.confident and g.match.label in DIGIT_LABELS - {"1"}]
    wide = wide or [g.w for g in found if g.match.label in DIGIT_LABELS]
    return float(np.median(wide)) if wide else 0.0


def finalize(read: SystemRead, defer_marks: bool = False) -> list[RawBar]:
    """Tokens, events and bars of one system after consensus (architecture §4.3).

    Args:
        read: The system's first-pass read.
        defer_marks: Leave the per-bar unexplained-mark WARNING to `warn_marks`, called once stems.mark_bars has
            added the slash, tie and rest events those marks may belong to (the pipeline).

    Returns:
        One RawBar per bar of the system (plus restored narrow segments that hold notes), left to right.
    """
    events = _note_events(read)
    for e in events:
        held = [n for n in e.notes if n.ringed]
        if held and len(held) < len(e.notes):
            # rule 12b: a ring holding part of a chord column; the event counts as ringed for its duration (§4.4)
            log.warning("%s: [rhythm] ring encloses %d of %d notes", read.at(e.x), len(held), len(e.notes))
    ringed = [(e.x, n) for e in events for n in e.notes if n.ringed]
    if ringed:
        # only the ring's own residue is swallowed: marks smaller than a digit near a ringed note; a digit-sized mark
        # keeps its WARNING (cr-frets R1)
        s = read.system.s
        reach = (layout.DIGIT_MAX_W_S + layout.RING_R_S[1]) * s
        lines = read.system.string_y
        read.marks = [m for m in read.marks if max(m[2], m[3]) >= layout.DIGIT_H_S[0] * s
                      or not any(abs(m[0] - ex) <= reach and abs(m[1] - lines[5 - n.string]) <= reach
                                 for ex, n in ringed)]
    bars = _bars(read, events)
    if not defer_marks:
        warn_marks(read, bars)
    return bars


def _note_events(read: SystemRead) -> list[RawEvent]:
    s = read.system.s
    w_d = read.digit_w or _digit_width(read.glyphs) or layout.DIGIT_MAX_W_S * s
    tokens: list[tuple[int, list[FretGlyph]]] = []
    doubtful: set[int] = set()          # id() of tokens whose two-digit reading is uncertain
    rests = 0
    ring_sides = _ring_side_parens(read)
    arcs = tie_arcs(read, stroke_width(read.glyphs))
    read.arcs += len(arcs)
    for g in arcs:
        # rule 13: ties/slurs are a non-goal (§10), but a removed candidate is never silent (rule 11)
        log.warning("%s: [technique] tie/slur arc not converted", read.at(g.cx, g.line))
    for g in sorted((g for g in read.glyphs if id(g) not in {id(a) for a in arcs}), key=lambda g: (g.line, g.x)):
        if id(g) in ring_sides:
            continue
        if g.match.label == "slash":
            # a glyph centred on a string line is never a strum slash (italic '1' <-> slash, architecture §4.3)
            g.match = glyphs.match_among(g.crop, "fret", DIGIT_LABELS)
            log.warning("%s: [note] slash-like glyph on a string line read as uncertain '%s' (%.2f)",
                        read.at(g.cx, g.line), g.match.label, g.match.score)
        if g.match.label not in NOTE_LABELS | PAREN_LABELS:
            # 'T'/'A'/'B' outside the clef column, 'other': a fret-shaped mark that is not a fret (rule 11). A mark
            # read as 'rest' is explained (a rest in the staff; rests are converted with WP5a)
            # TODO(WP5a): a mark confidently read as 'rest' is only counted here; the rest reader decides about it
            if g.match.label == "rest" and g.match.confident:
                rests += 1
            else:
                log.warning("%s: [note] fret-shaped mark read as '%s' (%.2f, runner-up '%s' %.2f), not a fret%s",
                            read.at(g.cx, g.line), g.match.label, g.match.score, g.match.runner_up,
                            g.match.runner_score, g.doubt)
            continue
        prev = tokens[-1][1][-1] if tokens and tokens[-1][0] == g.line else None
        gap = g.x - max(p.x + p.w for p in tokens[-1][1]) if prev is not None else np.inf
        if prev is not None and (prev.match.label == "(" or g.match.label == ")"):
            join = gap <= layout.PAREN_GAP_S * s
        elif prev is not None and _two_digits(prev, g) and len(_digits(tokens[-1][1])) == 1:
            join, doubt = _pair_reading(read, prev, g, gap, w_d)
            if doubt:
                doubtful.add(id(tokens[-1][1]))     # joined: the two-digit fret; split: the first of the two frets
        else:
            join, doubt = False, False
        if join:
            tokens[-1][1].append(g)
        else:
            tokens.append((g.line, [g]))
            if doubt:
                doubtful.add(id(tokens[-1][1]))     # split under doubt: the second fret is uncertain too
    if rests:
        log.info("%s: %d confident rest mark(s) on string lines left to the rest reader (WP5a)",
                 read.at(read.system.x0), rests)
    notes: list[tuple[float, RawNote]] = []
    for line, parts in tokens:
        for body in _token_bodies(read, line, parts):
            note = _fret_note(read, line, parts, body)
            if note is not None and id(parts) in doubtful:
                note.uncertain = True
            if note is not None:
                bx0, bx1 = min(p.x for p in body), max(p.x + p.w for p in body)
                by0, by1 = min(p.y for p in body), max(p.y + p.h for p in body)
                note.ringed = (_in_ring_hole(read, (bx0 + bx1) / 2, (by0 + by1) / 2) > 0
                               or ring_around(read, (bx0 + bx1) / 2, (by0 + by1) / 2, max(bx1 - bx0, by1 - by0) / 2))
            if note is not None:
                notes.append(((min(p.x for p in body) + max(p.x + p.w for p in body)) / 2, note))
    groups: list[list[tuple[float, RawNote]]] = []
    for x, note in sorted(notes, key=lambda n: n[0]):
        if groups and x - groups[-1][0][0] <= layout.EVENT_X_TOL_S * s:
            groups[-1].append((x, note))
        else:
            groups.append([(x, note)])
    events = []
    for grp in groups:
        by_string: dict[int, RawNote] = {}
        for x, note in grp:
            old = by_string.get(note.string)
            if old is not None:
                log.warning("%s: [note] two marks on one string in one event; keeping the more confident",
                            read.at(x, NUM_STRINGS - 1 - note.string))
                if (old.match.confident, old.match.score) >= (note.match.confident, note.match.score):
                    continue
            by_string[note.string] = note
        events.append(RawEvent(sum(x for x, _ in grp) / len(grp), "notes",
                                sorted(by_string.values(), key=lambda n: n.string)))
    return events


def _column_rings(glyph: np.ndarray, vertical: np.ndarray, lines: list[float], s: float,
                  barlines: list[tuple[int, int]] = ()
                  ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Rule 12b: closed rings in the band around one fret or a whole chord column (any aspect; may reach beyond the
    outer lines). Candidates are the band ink (lines and barline columns removed) after a closing of RING_CLOSE_S
    that have a hole. Inside a candidate's outline, the ring is the ink of the outline's own stroke: components lying
    wholly within one stroke width of the outline (plus specks of the inner fringe), and the band of a fret glued to
    the ring; those cut pixels are also returned as `glued`, so the reader can mark a fret that lost more than
    RING_CUT_MAX of its ink to the cut uncertain (cr-frets R1). Everything else is content. A ring needs a digit-high fret clear of the
    outline (a tied chord whose touching "(n)" columns close around it has every fret glued to them) and ring ink in
    >= RING_SECTORS of 8 x 45 deg sectors around the content, N and S included (a '0' has no content).

    Returns:
        (label image of the rings' filled outlines, mask of the ring pixels to remove from the glyph mask, mask of
        the pixels cut off frets glued to a ring), each None when there is no ring.
    """
    ink_ = (glyph | vertical).astype(np.uint8)
    pad = 1
    for a, b in barlines:
        # a barline is never part of a ring (summer: barline + tie arcs + "(n)" column); only its own columns (+1 px of
        # anti-aliasing) are cleared, so a ring touching it is cut by a gap the closing below bridges (qa-glyph G1)
        ink_[:, max(0, a - pad):b + pad + 1] = 0
    r = max(1, round(layout.RING_CLOSE_S * s))
    closed = cv2.morphologyEx(ink_, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return None, None, None
    holes = np.zeros(ink_.shape, np.int32)
    ring = np.zeros(ink_.shape, np.uint8)
    glued = np.zeros(ink_.shape, bool)
    speck = layout.DIGIT_H_S[0] * s / 2
    found = 0
    for i, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent != -1 or child == -1:
            continue
        x, y, w, h = cv2.boundingRect(contours[i])
        if h < layout.DIGIT_H_S[1] * s:
            continue                            # smaller than a ring around a digit
        # work on the candidate's box (+ a margin) only
        y0, x0 = max(0, y - 2), max(0, x - 2)
        y1, x1 = min(ink_.shape[0], y + h + 2), min(ink_.shape[1], x + w + 2)
        outer = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.drawContours(outer, contours, i, 1, cv2.FILLED, offset=(-x0, -y0))
        # the ring is the convex hull of its hole(s) (frets glued to the ring split the hole) plus the ring's own
        # thickness (from the median hull-to-outline distance): ink attached to the ring from outside (a "(5)" touching its
        # top, qa-glyph G2) is neither ring nor content
        pts, j = [], child
        while j != -1:
            pts.append(contours[j][:, 0])
            j = hierarchy[0][j][0]
        hull = np.zeros(outer.shape, np.uint8)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(pts) - (x0, y0)), 1)
        to_hull = cv2.distanceTransform(1 - hull, cv2.DIST_L2, 3)
        rim = contours[i][:, 0] - (x0, y0)
        thick = float(np.median(to_hull[rim[:, 1], rim[:, 0]]))
        outer &= (to_hull <= 2 * thick + 1).astype(np.uint8)      # 2x: the median runs short of a thick stroke
        inside = ink_[y0:y1, x0:x1] & outer
        depth = cv2.distanceTransform(outer, cv2.DIST_L2, 3)          # from the outline's outside
        width = cv2.distanceTransform(inside, cv2.DIST_L2, 3)         # half stroke
        stroke = 2 * float(width[(inside > 0) & (depth <= 3)].max(initial=1.0))
        stroke = 2 * float(width[(inside > 0) & (depth <= stroke / 2 + 1)].max(initial=stroke / 2))   # medial line
        n, lab, st, _ = cv2.connectedComponentsWithStats(inside, connectivity=8)
        band_ = np.zeros(outer.shape, bool)
        touch = np.zeros(outer.shape, bool)
        deep = np.zeros(outer.shape, bool)
        free = False
        for k in range(1, n):
            part = lab == k
            far = depth[part].max()
            cy_, w_, h_ = st[k, 1] + y0, st[k, 2], st[k, 3]
            fret_like = (layout.DIGIT_H_S[0] * s <= h_ <= layout.DIGIT_H_S[1] * s and w_ >= layout.RING_FRET_W_S * s
                         and min(abs(cy_ + h_ / 2 - ly) for ly in lines) <= layout.LINE_DIST_S * s)
            if fret_like and far <= stroke + 1.5:
                deep |= part                    # a fret hugging a tight ring is content, never ring (cr-frets R1)
                free |= bool(depth[part].min() > 1)
                continue
            if far <= stroke + 1.5 or (far <= stroke + 2 * r + 1 and max(w_, h_) < speck):
                band_ |= part                   # the ring stroke, or a speck of its inner fringe
                continue
            if depth[part].min() <= 1:          # a fret glued to its ring: the ring band is cut off it; the reader
                touch |= part & (depth <= stroke + 0.5)     # judges how much of the fret the cut took (cr-frets R1)
            else:
                free |= bool(st[k, 3] >= layout.DIGIT_H_S[0] * s)
            deep |= part & (depth > stroke + 1)
        if not free:
            continue        # every fret glued to the outline: stacked "(n)" columns of a tied chord (summer), no ring
        rows = np.flatnonzero(deep.any(axis=1))
        if rows.size == 0 or rows[-1] - rows[0] + 1 < layout.DIGIT_H_S[0] * s:
            continue                            # no content a digit high
        cols = np.flatnonzero(deep.any(axis=0))
        cx0, cx1, cy0, cy1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
        ys, xs = np.nonzero(band_ | touch)                  # the ring's course, cut parts included
        hx, hy = max(1.0, (cx1 - cx0) / 2), max(1.0, (cy1 - cy0) / 2)
        dx, dy = (xs - (cx0 + cx1) / 2) / hx, ((cy0 + cy1) / 2 - ys) / hy    # content box -> unit square
        out = np.maximum(abs(dx), abs(dy)) >= 1
        sectors = set((np.round(np.degrees(np.arctan2(dy[out], dx[out])) / 45).astype(int) % 8).tolist())
        if len(sectors) < layout.RING_SECTORS or 2 not in sectors or 6 not in sectors:
            continue
        found += 1
        sub_holes = holes[y0:y1, x0:x1]
        sub_holes[(outer > 0) & (sub_holes == 0)] = found
        ring[y0:y1, x0:x1] |= (band_ | touch).astype(np.uint8)
        glued[y0:y1, x0:x1] |= touch
    if not found:
        return None, None, None
    return holes, ring, glued


def _hidden_under_rings(holes: np.ndarray, ring: np.ndarray, found: list[FretGlyph], lines: list[float], s: float,
                        left: int, top: int, at) -> None:
    """Never silent (rule 11 / cr-frets R1): on a string line inside a ring where no fret was read, ring ink covering
    more than RING_COVER of the fret window at the ring's centre column means a fret may lie under the ring (a tight
    ellipse drawn over its outer digits); a located WARNING says so."""
    for label in range(1, int(holes.max()) + 1):
        ys, xs = np.nonzero(holes == label)
        cx = (xs.min() + xs.max()) / 2
        for k, ly in enumerate(lines):
            if not ys.min() <= ly <= ys.max():
                continue
            if any(g.line == k and abs(g.cx - left - cx) <= layout.DIGIT_MAX_W_S * s for g in found):
                continue
            half_h, half_w = layout.DIGIT_H_S[1] * s / 2, layout.RING_FRET_W_S * s
            window = ring[max(0, int(ly - half_h)):int(ly + half_h) + 1, max(0, int(cx - half_w)):int(cx + half_w) + 1]
            if window.size and window.mean() > layout.RING_COVER:
                log.warning("%s: [note] ring ink covers %.0f %% of the fret window; a fret here may be hidden under "
                            "the ring",
                            at(cx + left, k), 100 * window.mean())


def _in_ring_hole(read: SystemRead, x: float, y: float) -> int:
    """Label of the closed ring (rule 12b) whose outline encloses page point (x, y), 0 if none."""
    if read.ring_holes is None:
        return 0
    top, left = read.band
    r, c = int(round(y)) - top, int(round(x)) - left
    if 0 <= r < read.ring_holes.shape[0] and 0 <= c < read.ring_holes.shape[1]:
        return int(read.ring_holes[r, c])
    return 0


def ring_sectors(read: SystemRead, cx: float, cy: float, half: float) -> set[int]:
    """8 x 45 deg sectors (0 = E, 2 = N, 4 = W, 6 = S) holding ink (fret digits blanked, lines removed) between
    half + RING_R_S[0] s and half + RING_R_S[1] s from (cx, cy)."""
    if read.ring_ink is None:
        return set()
    s = read.system.s
    top, left = read.band
    r0, r1 = half + layout.RING_R_S[0] * s, half + layout.RING_R_S[1] * s
    y0, y1 = max(0, int(cy - r1) - top), min(read.ring_ink.shape[0], int(np.ceil(cy + r1)) - top + 1)
    x0, x1 = max(0, int(cx - r1) - left), min(read.ring_ink.shape[1], int(np.ceil(cx + r1)) - left + 1)
    ys, xs = np.nonzero(read.ring_ink[y0:y1, x0:x1])
    dx, dy = xs + x0 + left - cx, cy - (ys + y0 + top)
    dist = np.hypot(dx, dy)
    keep = (dist >= r0) & (dist <= r1)
    return set((np.round(np.degrees(np.arctan2(dy[keep], dx[keep])) / 45).astype(int) % 8).tolist())


def ring_around(read: SystemRead, cx: float, cy: float, half: float) -> bool:
    """A ring encloses the point: ink (fret glyphs excluded, lines removed) in >= RING_SECTORS of 8 x 45 deg sectors,
    N and S included, between half + RING_R_S[0] s and half + RING_R_S[1] s from (cx, cy) (architecture §4.3 rule 12;
    parentheses leave N and S empty, a tie/slur arc covers N or S only)."""
    sectors = ring_sectors(read, cx, cy, half)
    return len(sectors) >= layout.RING_SECTORS and 2 in sectors and 6 in sectors


def _ring_side_parens(read: SystemRead) -> set[int]:
    """id() of '(' / ')' glyphs that are a side of a ring around the fret they would mark (ring ink N and S of the
    fret, RING_SECTORS of 8): never a tie. Each is reported with a located WARNING and the fret marked uncertain
    (cr-frets R2: a thick ring touching its digit read as "(1" -> a false tie)."""
    s = read.system.s
    out = set()
    for g in read.glyphs:
        if g.match is None or g.match.label not in PAREN_LABELS:
            continue
        near = [d for d in read.glyphs if d.line == g.line and d.match is not None
                and d.match.label in NOTE_LABELS and abs(d.cx - g.cx) <= layout.PAREN_GAP_S * s + d.w]
        if not near:
            continue
        d = min(near, key=lambda d: abs(d.cx - g.cx))
        if ring_around(read, d.cx, d.y + d.h / 2, max(d.w, d.h) / 2):
            out.add(id(g))
            d.doubt = d.doubt or "; a ring side next to it was read as a parenthesis (no tie)"
            log.warning("%s: [technique] '%s' is the side of a ring around fret '%s', not a tie mark",
                        read.at(g.cx, g.line),
                        g.match.label, d.match.label)
    return out


def _digits(parts: list[FretGlyph]) -> list[FretGlyph]:
    return [p for p in parts if p.match.label in DIGIT_LABELS]


def _two_digits(a: FretGlyph, b: FretGlyph) -> bool:
    """Both glyphs are confident digits, the only glyphs that can form a two-digit fret."""
    return all(p.match.label in DIGIT_LABELS and p.match.confident for p in (a, b))


def _pair_reading(read: SystemRead, a: FretGlyph, b: FretGlyph, gap: float, w_d: float) -> tuple[bool, bool]:
    """Two adjacent confident digits on one line: one fret or two (architecture §4.3, ADR 0002 §5).

    A gap below layout.PAIR_JOIN_W x w_d joins, above layout.PAIR_SPLIT_W x w_d splits. In between, the column cue decides: stems
    and other-string tokens near the pair, each assigned to the nearest of (a's centre, pair centre, b's centre);
    evidence only at the pair centre joins, evidence only at digit centres splits. A joined fret above layout.FRET_MAX is
    impossible and splits. With no or conflicting evidence the reading nearer its threshold is written as uncertain,
    with a WARNING naming both readings.

    Returns:
        (join, uncertain).
    """
    s = read.system.s
    joined = int(a.match.label + b.match.label)
    loc = read.at(a.x, a.line)
    readings = f"fret {joined}, or frets {a.match.label} and {b.match.label}"
    if gap < layout.PAIR_JOIN_W * w_d:
        join, cue = True, True
    elif gap > layout.PAIR_SPLIT_W * w_d:
        return False, False
    elif (0 != _in_ring_hole(read, a.cx, a.y + a.h / 2) == _in_ring_hole(read, b.cx, b.y + b.h / 2)
          or ring_around(read, (a.x + b.x + b.w) / 2, (min(a.y, b.y) + max(a.y + a.h, b.y + b.h)) / 2,
                         max(b.x + b.w - a.x, max(a.h, b.h)) / 2)):
        join, cue = True, True          # one ring around both digits: one fret (qa F-F, chauchau circled "15")
    else:
        centre = (a.x + b.x + b.w) / 2
        lo, hi = a.x - layout.STEM_X_S * s, b.x + b.w + layout.STEM_X_S * s
        evidence = [x for x in read.stem_xs if lo <= x <= hi] + _column_centres(read, a.line, lo, hi, w_d)
        hits = {int(np.argmin([abs(x - a.cx), abs(x - centre), abs(x - b.cx)])) for x in evidence}
        join = hits == {1}
        cue = join or (bool(hits) and 1 not in hits)
    if join and joined > layout.FRET_MAX:
        log.warning("%s: [note] digits read as two frets, %d is above %d (%s)", loc, joined, layout.FRET_MAX, readings)
        return False, False
    if cue or joined > layout.FRET_MAX:
        return join and joined <= layout.FRET_MAX, False
    join = gap - layout.PAIR_JOIN_W * w_d < layout.PAIR_SPLIT_W * w_d - gap
    written = f"fret {joined}" if join else f"frets {a.match.label} and {b.match.label}"
    log.warning("%s: [note] uncertain two-digit reading, written as %s (%s)", loc, written, readings)
    return join, True


def _column_centres(read: SystemRead, line: int, lo: float, hi: float, w_d: float) -> list[float]:
    """Centres of note tokens on other lines within [lo, hi]; glyphs closer than layout.PAIR_SPLIT_W x w_d count as one."""
    out = []
    for other in range(NUM_STRINGS):
        if other == line:
            continue
        row = sorted((g for g in read.glyphs if g.line == other and g.match.label in NOTE_LABELS
                      and lo <= g.cx <= hi), key=lambda g: g.x)
        runs: list[list[FretGlyph]] = []
        for g in row:
            if runs and g.x - (runs[-1][-1].x + runs[-1][-1].w) <= layout.PAIR_SPLIT_W * w_d:
                runs[-1].append(g)
            else:
                runs.append([g])
        out += [(r[0].x + r[-1].x + r[-1].w) / 2 for r in runs]
    return out


def _token_bodies(read: SystemRead, line: int, parts: list[FretGlyph]) -> list[list[FretGlyph]]:
    """Fret glyphs of a token (one or two digits, or X); other combinations are read apart with a WARNING."""
    body = [p for p in parts if p.match.label in NOTE_LABELS]
    if not body:
        log.warning("%s: [note] parenthesis '%s' joins no fret within %.1f s; tie mark not read",
                    read.at(parts[0].cx, line),
                    "".join(p.match.label for p in parts), layout.PAREN_GAP_S)
        return []
    if len(body) > 2 or (len(body) == 2 and not all(p.match.label in DIGIT_LABELS for p in body)):
        log.warning("%s: [note] %d glyphs in one fret mark ('%s'); read apart", read.at(body[0].x, line),
                    len(body), "".join(p.match.label for p in body))
        return [[p] for p in body]
    return [body] if body else []


def _fret_note(read: SystemRead, line: int, parts: list[FretGlyph], body: list[FretGlyph]) -> RawNote | None:
    weakest = min((p.match for p in body), key=lambda m: (m.confident, m.score))
    labels = "".join(p.match.label for p in body)
    loc = read.at(body[0].cx, line)
    if not weakest.readable:
        log.warning("%s: [note] unreadable fret mark dropped (best '%s' %.2f, runner-up '%s' %.2f)",
                    loc, weakest.label, weakest.score, weakest.runner_up, weakest.runner_score)
        read.dropped += 1
        return None
    if not weakest.confident:
        log.warning("%s: [note] uncertain fret '%s' (%.2f, runner-up '%s' %.2f)%s",
                    loc, labels, weakest.score, weakest.runner_up, weakest.runner_score,
                    "".join(p.doubt for p in body))
    dead = "X" in labels
    if dead and len(body) > 1:
        log.warning("%s: [note] mixed dead/fret glyphs '%s'; treated as dead", loc, labels)
    fret = 0 if dead else int(labels)
    if fret > layout.FRET_MAX:
        log.warning("%s: [note] fret %d above %d", loc, fret, layout.FRET_MAX)
    tie = any(p.match.label == "(" and p.x < body[0].x for p in parts)
    return RawNote(NUM_STRINGS - 1 - line, fret, dead, tie, weakest)


def _ring_hint(read: SystemRead, events: list[RawEvent], marks: list[float]) -> str:
    """For the unexplained-mark WARNING (architect): the ring-sector count around each fret a mark lies beside, so an
    unrecognised ring shows as e.g. "string 3 fret 7: 5/8 sectors (N, S)"."""
    s = read.system.s
    out = []
    for e in events:
        if e.kind != "notes" or not any(abs(x - e.x) <= (layout.DIGIT_MAX_W_S + layout.RING_R_S[1]) * s
                                        for x in marks):
            continue
        for n in e.notes:
            sectors = ring_sectors(read, e.x, read.system.string_y[5 - n.string], layout.DIGIT_H_S[1] * s / 2)
            out.append(f"string {6 - n.string} fret {n.fret}: {len(sectors)}/8 sectors"
                       + (f" ({', '.join(d for d, k in (('N', 2), ('S', 6)) if k in sectors)})"
                          if {2, 6} & sectors else ""))
    return f"; ring test: {'; '.join(out)}" if out else ""


def warn_marks(read: SystemRead, bars: list[RawBar]) -> None:
    """One WARNING per bar naming its unexplained marks (with the ring test's hint where a ring may be meant). Pieces
    whose boxes lie within MARK_MERGE_S of each other are one mark (line removal cuts a mark into pieces), named by
    its first x."""
    gap = layout.MARK_MERGE_S * read.system.s
    half = {x: w / 2 for x, _, w, _ in read.marks}
    for bar in bars:
        merged: list[float] = []
        right = -np.inf
        for x in sorted(bar.unexplained):
            if not merged or x - half.get(x, 0.0) - right > gap:
                merged.append(x)
            right = max(right, x + half.get(x, 0.0))
        if merged:
            rings = _ring_hint(read, bar.events, merged)
            log.warning("%s: [technique] %d marks not converted (slide/bend/...?) at x=%s%s",
                        read.at((bar.x0 + bar.x1) / 2),
                        len(merged), ", ".join(f"{x:.0f}" for x in merged), rings)


def _bars(read: SystemRead, events: list[RawEvent]) -> list[RawBar]:
    """Events into the system's bars; a dropped narrow segment holding notes or rests is restored as a bar (WARNING).
    Segments bounded by the end of the staff lines are `edge` bars; in a tape view (read.tape) a narrow one is kept as
    an edge bar without restoring or warning: it is part of a bar that another view shows whole (ADR 0007 §3)."""
    sy = read.system
    segments = [(a, b, False) for a, b in sy.bars]
    bounds = sorted(sy.barlines)
    near = layout.BARLINE_GROUP_S * sy.s          # the staff ends count as bounds as in staff._bars (no edge barline)
    ends = set()
    if not bounds or bounds[0][0] - sy.x0 > near:
        bounds.insert(0, (sy.x0, sy.x0))
        if not read.tape or sy.x0 <= near:
            ends.add(sy.x0)
    if sy.x1 - bounds[-1][1] > near:
        bounds.append((sy.x1, sy.x1))
        if not read.tape or not read.width or sy.x1 >= read.width - 1 - near:
            ends.add(sy.x1)             # tape: a staff end inside the frame is the tape's real end (cr-p2 M2)
    for (_, a), (b, _) in zip(bounds, bounds[1:]):
        if (a, b) in sy.bars:
            continue
        inside = [e for e in events if a <= e.x < b and e.kind in ("notes", "rest")]
        if read.tape and ends & {a, b}:
            log.debug("%s: edge segment of a tape view (%d note/rest events): a partial bar", read.at((a + b) / 2),
                      len(inside))
            segments.append((a, b, False))
        elif inside:
            log.warning("%s: [page] narrow segment holds %d note/rest events; restored as a bar",
                        read.at((a + b) / 2), len(inside))
            segments.append((a, b, True))
    segments.sort()
    for e in events:
        if not any(a <= e.x < b for a, b, _ in segments):
            log.warning("%s: [note] %s event outside every bar (barline columns?); not converted", read.at(e.x), e.kind)
    out = []
    for slot, (a, b, restored) in enumerate(segments):
        marks = [x for x, *_ in read.marks if a <= x < b]
        out.append(RawBar(read.page, read.index, slot, a, b, [e for e in events if a <= e.x < b], [], marks,
                          restored, edge=bool(ends & {a, b})))
    return out
