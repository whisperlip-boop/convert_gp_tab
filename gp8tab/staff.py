"""Page image -> staff geometry.

`find_systems`/`detect_polarity` are the generic detector (ADR 0001): any resolution and polarity, every threshold in
units of the line spacing s.
"""
import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import ink, layout

log = logging.getLogger(__name__)


@dataclass
class System:
    """One 6-line TAB system (architecture §4.1)."""
    string_y: list[float]           # 6, top line (high e) first
    s: float
    x0: int                         # staff line extent
    x1: int
    bars: list[tuple[int, int]]     # (left, right) x of each bar between barline groups
    notation: tuple[int, int, float] | None   # (top y, bottom y, spacing) of a 5-line staff directly above
    barlines: list[tuple[int, int]]  # (left, right) x of every barline group as found, incl. around dropped segments
    span: list[int]                 # per bar: bars it stands for; 1 here, set by the pipeline for a hidden barline (§4.2)
    span_cuts: dict[int, list[float]] = field(default_factory=dict)   # bar index -> x of its hiding fret columns


@dataclass
class _Line:
    y: float
    x0: int
    x1: int
    row0: int                       # first and last candidate row merged into this line
    row1: int


def detect_polarity(gray: np.ndarray) -> str | None:
    """Ink polarity of a frame: the one under which a 6-line TAB system is found (ADR 0001 step 1).

    Args:
        gray: Grey frame.

    Returns:
        "light" (light ink on dark), "dark", or None if neither polarity shows a TAB system.
    """
    for polarity in ink.POLARITIES:
        lines, _, weak = _lines(ink.normalise(gray, polarity))
        if any(len(g) == 6 for g in _groups(lines, weak)):
            return polarity
    return None


def find_systems(image: np.ndarray, polarity: str) -> list[System]:
    """All 6-line TAB systems of a page, top to bottom, with their barlines (ADR 0001 steps 2-5).

    Args:
        image: BGR page image.
        polarity: "light" or "dark" (from the probe).

    Returns:
        The systems in reading order; empty if the page holds none.
    """
    gray = ink.normalise(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), polarity)
    lines, on, weak = _lines(gray)
    groups = _groups(lines, weak)
    tabs = [g for g in groups if len(g) == 6]
    if not tabs:
        return []
    staves = [g for g in groups if len(g) == 5]
    spacings = [(g[-1].y - g[0].y) / 5 for g in tabs]
    mask = ink.ink_mask(image, polarity, float(np.median(spacings)))
    systems = []
    above = -1.0
    for g, s in zip(tabs, spacings):
        top = g[0].y
        near = [n for n in staves
                if n[0].y > above and n[-1].y < top and top - n[-1].y <= layout.NOTATION_MAX_GAP_S * s]
        notation = None
        if near:
            n = near[-1]
            notation = (int(round(n[0].y)), int(round(n[-1].y)), (n[-1].y - n[0].y) / 4)
        # ends of each line after bridging gaps up to LINE_BRIDGE_S (tie stacks erase 1.8 s of a line); the extent is
        # reached by at least half of the lines (an actual value, not the mean of two lines that end apart)
        ends = sorted(_extend(ln, on, layout.LINE_BRIDGE_S * s) for ln in g)
        x0 = sorted(e[0] for e in ends)[(len(g) - 1) // 2]
        x1 = sorted(e[1] for e in ends)[len(g) // 2]
        string_y = [ln.y for ln in g]
        barlines = _barlines(mask, string_y, s, x0, x1, notation)
        if barlines:            # the lines stop at a thick final barline; the staff ends at its outer edge
            x0, x1 = min(x0, barlines[0][0]), max(x1, barlines[-1][1])
        bars = _bars(barlines, x0, x1, s)
        systems.append(System(string_y, s, x0, x1, bars, notation, barlines, [1] * len(bars)))
        above = g[-1].y
    log.debug("Systems (top y, s, bars): %s", [(round(sy.string_y[0], 1), round(sy.s, 2), len(sy.bars)) for sy in systems])
    return systems


def _lines(gray: np.ndarray) -> tuple[list[_Line], np.ndarray, np.ndarray]:
    """Horizontal line candidates of a normalised grey image (ink bright), top to bottom, the bridged line map, and
    the same map at LINE_WEAK_RATIO of the threshold (end test of `_share_ends`: a staff line can fade to 17-32 grey
    levels over a bright background, qa round 2 on mishiranu).

    s is unknown here, so the top-hat height and the row merge distance scale with the frame width (7 and 2 px at 1920).
    """
    w = gray.shape[1]
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((ink.odd(layout.LINE_TOPHAT_W * w), 1), np.uint8))
    close = np.ones((1, ink.odd(layout.LINE_CLOSE_W * w)), np.uint8)
    on = cv2.morphologyEx((tophat > layout.LINE_MIN_CONTRAST).astype(np.uint8), cv2.MORPH_CLOSE, close)
    weak = cv2.morphologyEx((tophat > layout.LINE_WEAK_RATIO * layout.LINE_MIN_CONTRAST).astype(np.uint8),
                            cv2.MORPH_CLOSE, close)
    merge = max(1, int(round(layout.LINE_MERGE_W * w)))
    min_run = layout.LINE_MIN_W * w
    rows = []                                   # (y, weight, run first x, run last x)
    for y in np.flatnonzero(on.sum(axis=1) >= min_run):
        runs = _runs(on[y].astype(bool))
        a, b = max(runs, key=lambda r: r[1] - r[0])
        if b - a + 1 >= min_run:
            rows.append((int(y), float(tophat[y, a:b + 1].sum()), a, b))
    merged = _merge_rows(rows, merge)
    tall = ink.odd(layout.LINE_TOPHAT_W * w)
    for m in [m for m in merged if m[-1][0] - m[0][0] + 1 > tall]:
        # taller than any line the top-hat passes: line rows chained to rows of bridged marks beside them (marlboro
        # strum slashes, 2.7 px pull); the lines are the rows of at least LINE_CORE_RATIO of the strongest one
        peak = max(r[1] for r in m)
        merged[merged.index(m):merged.index(m) + 1] = _merge_rows([r for r in m if r[1] >= layout.LINE_CORE_RATIO
                                                                   * peak], merge)
    lines = [_Line(float(np.average([r[0] for r in m], weights=[r[1] for r in m])),
                   min(r[2] for r in m), max(r[3] for r in m), m[0][0], m[-1][0]) for m in merged]
    return lines, on.astype(bool), weak.astype(bool)


def _merge_rows(rows: list[tuple[int, float, int, int]], merge: int) -> list[list[tuple[int, float, int, int]]]:
    """Candidate rows (y, weight, run x0, x1) in runs whose consecutive rows are at most `merge` apart."""
    merged: list[list[tuple[int, float, int, int]]] = []
    for r in rows:
        if merged and r[0] - merged[-1][-1][0] <= merge:
            merged[-1].append(r)
        else:
            merged.append([r])
    return merged


def _groups(lines: list[_Line], weak: np.ndarray) -> list[list[_Line]]:
    """Staves: chains of 5 or 6 equally spaced lines (each step within LINE_GAP_TOL of the first gap), top to bottom.

    Lines of one staff share their ends (_share_ends, on the weak line map). A chain may skip lines that do not fit its spacing: partial-width
    beams, ties and boxes lie between the staff lines on some pages (interstellar t=148 s). Of chains overlapping in y,
    the 6-line one wins, then the one with the larger total line length. A run of more than 6 equally spaced lines is
    no staff (WARNING if its lines are adjacent); a 6-line chain with one more line at the same gap above it is part of such a run.
    """
    w = weak.shape[1]
    chains = []
    for i, first in enumerate(lines):
        for second in lines[i + 1:]:
            gap = second.y - first.y
            tol = int(round(gap + layout.LINE_CLOSE_W * w))

            def fit(ln: _Line, prev: float) -> bool:
                return abs(ln.y - prev - gap) <= layout.LINE_GAP_TOL * gap and _share_ends(first, ln, weak, tol)

            if not _share_ends(first, second, weak, tol):
                continue
            chain = [first, second]
            while True:
                fits = [ln for ln in lines if fit(ln, chain[-1].y)]
                if not fits:
                    break
                chain.append(min(fits, key=lambda ln: abs(ln.y - chain[-1].y - gap)))
            above = any(fit(ln, first.y - 2 * gap) for ln in lines)
            if len(chain) > 6 and not above:
                # adjacent lines only: runs that skip lines (one line per system on a multi-system page) are no news
                adjacent = lines.index(chain[-1]) - i == len(chain) - 1
                (log.warning if adjacent else log.debug)(
                    "%d equally spaced lines from y %.1f (gap %.1f): not a 5- or 6-line staff; ignored",
                    len(chain), first.y, gap)
            elif len(chain) == 6 and above:
                log.debug("Line run from y %.1f continues above at the same gap: not a TAB staff", first.y)
            elif len(chain) in (5, 6):
                chains.append(chain)
    chains.sort(key=lambda c: (len(c), sum(ln.x1 - ln.x0 for ln in c)), reverse=True)
    out: list[list[_Line]] = []
    for c in chains:
        if all(c[-1].y < o[0].y or c[0].y > o[-1].y for o in out):
            out.append(c)
    return sorted(out, key=lambda c: c[0].y)


def _extend(ln: _Line, on: np.ndarray, bridge: float) -> tuple[int, int]:
    """x extent of a line along its rows of the line map, joining runs separated by at most `bridge` px."""
    x0, x1 = ln.x0, ln.x1
    runs = _runs(on[ln.row0:ln.row1 + 1].any(axis=0))
    for a, b in reversed(runs):
        if b < x0 and x0 - b - 1 <= bridge:
            x0 = a
    for a, b in runs:
        if a > x1 and a - x1 - 1 <= bridge:
            x1 = b
    return x0, x1


def _share_ends(a: _Line, b: _Line, on: np.ndarray, tol: int) -> bool:
    """Each line has line pixels within tol of both ends of the other (ends of a broken or bridged line move by up to
    one gap plus one closing width; a partial line has none near the staff's ends)."""
    def near(ln: _Line, x: int) -> bool:
        return bool(on[ln.row0:ln.row1 + 1, max(0, x - tol):x + tol + 1].any())
    return near(b, a.x0) and near(b, a.x1) and near(a, b.x0) and near(a, b.x1)


def _barlines(mask: np.ndarray, string_y: list[float], s: float, x0: int, x1: int,
              notation: tuple[int, int, float] | None) -> list[tuple[int, int]]:
    """(left, right) x of the barline groups of one system, left to right (ADR 0001 step 5)."""
    w = mask.shape[1]
    top, bottom = int(round(string_y[0])), int(round(string_y[-1]))
    margin = int(round(s))
    lo, hi = max(0, x0 - margin), min(w, x1 + margin + 1)
    cover = mask[top:bottom + 1, lo:hi].mean(axis=0) >= layout.BARLINE_COVER
    end_tol = layout.BARLINE_END_S * s
    lines = []                                  # (left x, right x) of accepted barlines
    for a, b in _runs(cover):
        a, b = a + lo, b + lo
        if b - a + 1 > layout.BARLINE_MAX_W_S * s:
            continue
        if not _straight(mask, a, b, top, bottom, s):
            log.debug("Vertical run x %d-%d is curved (a ring side): not a barline", a, b)
            continue
        y_top, y_bot = _extent(_bare_profile(mask, a, b, top, bottom, s), top, bottom, s)
        # the only allowed overshoot is upward into the 5-line staff directly above (system barline)
        top_ok = y_top >= top - end_tol or (
            notation is not None and notation[0] - layout.BARLINE_END_S * notation[2] <= y_top <= notation[1] + end_tol)
        if top_ok and y_bot <= bottom + end_tol:
            lines.append((a, b))
        else:
            log.debug("Vertical run x %d-%d (y %d-%d) is not a barline", a, b, y_top, y_bot)
    groups: list[list[int]] = []
    for a, b in lines:
        if groups and a - groups[-1][1] <= layout.BARLINE_GROUP_S * s:
            groups[-1][1] = b
        else:
            groups.append([a, b])
    return [(a, b) for a, b in groups]


def _bars(barlines: list[tuple[int, int]], x0: int, x1: int, s: float) -> list[tuple[int, int]]:
    """Bars: from the right edge of each barline group to the left edge of the next; narrow segments are not bars.

    A staff end with no barline group within BARLINE_GROUP_S is a bar boundary itself, so a style without edge lines
    does not lose its first or last bar.
    """
    near = layout.BARLINE_GROUP_S * s
    bounds = list(barlines)
    if not bounds or bounds[0][0] - x0 > near:
        log.debug("No barline at the staff start x=%d; using the line end", x0)
        bounds.insert(0, (x0, x0))
    if x1 - bounds[-1][1] > near:
        log.debug("No barline at the staff end x=%d; using the line end", x1)
        bounds.append((x1, x1))
    bars = [(bounds[k][1], bounds[k + 1][0]) for k in range(len(bounds) - 1)]
    if len(bars) < 2:
        return bars
    # clef-only segment (dream), coda gap (dream t=116.6 s); whether it holds notes is checked by recognition (WP4)
    min_width = layout.BAR_MIN_RATIO * float(np.median([r - l for l, r in bars]))
    for left, right in bars:
        if right - left < min_width:
            log.debug("Segment x %d-%d narrower than %.0f px: not a bar", left, right, min_width)
    return [(left, right) for left, right in bars if right - left >= min_width]


def _straight(mask: np.ndarray, a: int, b: int, top: int, bottom: int, s: float) -> bool:
    """A barline is one straight column. Per staff row, the ink segment nearest to the run (in a window
    BARLINE_DRIFT_PAD_S wider on each side) is followed; rows where it is wider than the run + BARLINE_SEG_EXTRA_S
    (a string line, a digit or beam touching it) are skipped. At least BARLINE_ROWS of the rows must hold ink near the
    run, and the segment centres may move by at most BARLINE_DRIFT_S (10th-90th percentile). The near-vertical side of
    a ring around a chord column covers the staff too, but curves (dev-glyph WP4.1: 0.16 s over the staff at half-width 0.5 s)."""
    lo, hi, centre, limit = _window(mask, a, b, s)
    rows, centres = 0, []
    for row in mask[top:bottom + 1, lo:hi]:
        segment = _nearest_segment(row, centre)
        if segment is None:
            continue
        rows += 1
        if segment[1] - segment[0] + 1 <= limit:
            centres.append((segment[0] + segment[1]) / 2)
    if rows < layout.BARLINE_ROWS * (bottom - top + 1):
        return False
    if len(centres) < 3:
        return False                                      # never a bare column: a stroke wider than the run (ring)
    return float(np.percentile(centres, 90) - np.percentile(centres, 10)) <= layout.BARLINE_DRIFT_S * s


def _window(mask: np.ndarray, a: int, b: int, s: float) -> tuple[int, int, float, int]:
    """(lo, hi, run centre within the window, widest bare segment) around the column run a..b."""
    pad = max(2, int(round(layout.BARLINE_DRIFT_PAD_S * s)))
    lo, hi = max(0, a - pad), min(mask.shape[1], b + pad + 1)
    return lo, hi, (a + b) / 2 - lo, b - a + 1 + max(1, int(round(layout.BARLINE_SEG_EXTRA_S * s)))


def _nearest_segment(row: np.ndarray, centre: float) -> tuple[int, int] | None:
    segments = _runs(row)
    if not segments:
        return None
    return min(segments, key=lambda r: 0 if r[0] <= centre <= r[1] else min(abs(r[0] - centre), abs(r[1] - centre)))


def _bare_profile(mask: np.ndarray, a: int, b: int, top: int, bottom: int, s: float) -> np.ndarray:
    """Rows where the run's strongest column holds ink; beyond the outer lines only where that ink is not part of a
    mark wider than the barline itself (its median bare width inside the staff + BARLINE_TAIL_EXTRA_S): a digit merged
    with the barline at its end does not extend it (cr-frets: digits touching on both sides at k 1.5). Only where the
    ink beyond that line ends within a digit height (DIGIT_H_S): a stem or ring side runs on and always extends it."""
    lo, hi, centre, seg_limit = _window(mask, a, b, s)
    # the barline's own column: digit edges touching it can lie in the run too but end inside the staff's rows
    core = a + int(np.argmax(mask[top:bottom + 1, a:b + 1].sum(axis=0)))
    out = mask[:, core].copy()
    nearest = (_nearest_segment(row, centre) or (0, -1) for row in mask[top:bottom + 1, lo:hi])
    widths = [x1 - x0 + 1 for x0, x1 in nearest if 0 < x1 - x0 + 1 <= seg_limit]
    if not widths:
        return out
    limit = float(np.median(widths)) + max(1, int(round(layout.BARLINE_TAIL_EXTRA_S * s)))
    gap = max(1, int(round(layout.BARLINE_GAP_S * s)))         # rows next to an outer line are widened by the line
    # only a tail that ends within a digit height can be a merged digit; a stem runs on, whatever its width there
    raw_top, raw_bottom = _extent(out, top, bottom, s)
    tail = layout.DIGIT_H_S[1] * s                # a merged digit ends within a digit height
    for y in np.flatnonzero(out):
        stem_like = top - raw_top > tail if y < top else raw_bottom - bottom > tail
        if top - gap <= y <= bottom + gap or stem_like:
            continue
        segment = _nearest_segment(mask[y, lo:hi], centre)
        out[y] = segment is not None and segment[1] - segment[0] + 1 <= limit
    return out


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    """(first, last) index of each run of True values."""
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


def _extent(profile: np.ndarray, top: int, bottom: int, s: float) -> tuple[int, int]:
    """Top and bottom row of the ink run through rows top..bottom, bridging gaps up to BARLINE_GAP_S."""
    gap = max(1, int(round(layout.BARLINE_GAP_S * s)))
    y_top = top
    while y_top > 0:
        above = np.flatnonzero(profile[max(0, y_top - gap):y_top])
        if not len(above):
            break
        y_top = max(0, y_top - gap) + int(above[0])
    y_bot = bottom
    while y_bot < len(profile) - 1:
        below = np.flatnonzero(profile[y_bot + 1:y_bot + 1 + gap])
        if not len(below):
            break
        y_bot = y_bot + 1 + int(below[-1])
    return y_top, y_bot
