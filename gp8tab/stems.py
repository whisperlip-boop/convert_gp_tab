"""TAB-style rhythm marks (ADR 0004 §1, architecture §4.3/§4.4, WP5a part 1): stems, beams/flags, dots, stem heads
(note / strum slash / muted X / none = stem-only tie) and rests, read from a page's ink mask for one TAB system.

All sizes are ratios of the system's line spacing s; positions are working-resolution page pixels.

Join rule (for WP4's column events, applied in part 2): an event at x takes the stem whose x is nearest and within
STEM_EVENT_DX_S (0.35 s); one stem serves one event. A stem left without an event is an event of its own: head "slash"
or "muted" -> a strum slash, head "none" -> a stem-only tie. An event without a stem is a whole note in rhythm-in-TAB
style. A rest is an event of its own at Rest.x.
"""
import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import glyphs, ink, layout
from .recognize import DIGIT_LABELS, NOTE_LABELS, FretGlyph, RawBar, RawEvent, RawNote, RhythmMark, SystemRead
from .staff import System

log = logging.getLogger(__name__)

VALUES = {0: 4, 1: 8, 2: 16, 3: 32}          # beams/flags on a long stem -> note value



@dataclass
class Stem:
    x: float                     # stem column centre
    top: int                     # end towards the staff
    tip: int                     # end at the beam row
    side: str                    # "below" | "above" the staff
    short: bool                  # detached short stem near the beam row = half note
    beams: int                   # beams/flags at the tip (max of left and right)
    dots: int
    head: str                    # "note" | "slash" | "muted" | "none" (stem-only tie)
    value: int | None            # 2, 4, 8, 16, 32 (None = unreadable)
    confidence: float            # 1.0 clear; lower when a measurement was borderline


@dataclass
class Rest:
    x: float
    y: float
    box: tuple[int, int, int, int]   # x0, y0, x1, y1
    value: int | None                # 1 whole, 2 half, 4, 8, 16 (None = unknown shape)
    confidence: float
    dots: int = 0
    doubt: str = ""                  # [rhythm] text when shape and references disagree (logged with the location)


@dataclass(frozen=True)
class Style:
    """How a video draws its stems, measured over its pages (`estimate_style`)."""
    side: str                    # "below" | "above"
    tip_s: float                 # tip row distance from the outer string line, in s
    under_note: bool             # stems start right under their note (a gap above the stem = stem-only tie)


@dataclass
class Marks:
    side: str | None             # side the stems leave the staff; None = no TAB-style stems (e.g. interstellar)
    stems: list[Stem]
    rests: list[Rest]
    tip_s: float | None = None   # measured tip row offset (input to estimate_style)
    under_note: bool | None = None
    hollow: list[tuple[float, float, int, int]] = field(default_factory=list)   # (x0, y1, x1, y0) hollow slash heads


def read_marks(mask: np.ndarray, system: System, style: Style | None = None) -> Marks:
    """Rhythm marks of one TAB system.

    Without a style each side is measured on this page alone and the side with more long stems wins (a page
    needs STEM_MIN_COUNT long stems). With the video's style (`estimate_style` over all pages) only that side is read
    and the tip row comes from the style, so pages with few or only short stems are read too.
    Stems above a system with a 5-line staff directly above belong to that staff and are never read (§4.4).

    Args:
        mask: Ink mask of the page (bool, working pixels), e.g. `Page.ink`.
        system: The system (WP1).
        style: The video's stem style, if known.

    Returns:
        Stems on the chosen side, and rests inside the staff.
    """
    h = mask.shape[0]
    sides = [style.side] if style else ["below"] + ([] if system.notation else ["above"])
    found = {}
    for side in sides:
        m, sy = (mask, system) if side == "below" else (mask[::-1], _flipped(system, h))
        found[side] = _stems(m, sy, style)
    best = max(found, key=lambda k: -1 if found[k] is None else sum(not st.short for st in found[k][0]))
    if found[best] is None:
        return Marks(None, [], _rests(mask, system, []), hollow=_hollow_slashes(mask, system))
    stems, tip_s, under_note = found[best]
    if best == "above":
        stems = [Stem(st.x, h - 1 - st.top, h - 1 - st.tip, "above", st.short, st.beams, st.dots, st.head, st.value,
                      st.confidence) for st in stems]
    return Marks(best, stems, _rests(mask, system, stems), tip_s, under_note, _hollow_slashes(mask, system))


def estimate_style(pages: list[Marks]) -> Style | None:
    """The video's stem style from per-page reads without a style: the side with the most long stems, the median tip
    offset and the majority under-note flag of the pages on that side. None if no page shows TAB-style stems."""
    counts: dict[str, int] = {}
    for m in pages:
        if m.side:
            counts[m.side] = counts.get(m.side, 0) + sum(not st.short for st in m.stems)
    if not counts:
        return None
    side = max(counts, key=counts.get)
    on = [m for m in pages if m.side == side]
    return Style(side, float(np.median([m.tip_s for m in on])), sum(m.under_note for m in on) * 2 >= len(on))


def _flipped(system: System, h: int) -> System:
    ys = [h - 1 - y for y in reversed(system.string_y)]
    return System(ys, system.s, system.x0, system.x1, system.bars, None, system.barlines, system.span)


def _stems(mask: np.ndarray, system: System, style: Style | None) -> tuple[list[Stem], float, bool] | None:
    """Stems leaving the staff downwards (callers flip the mask for the upper side), the tip offset in s and the
    under-note flag; None if the page alone shows too few long stems and no style is given."""
    s = system.s
    h, w = mask.shape
    y0, y5 = system.string_y[0], system.string_y[-1]
    r0, r1 = max(0, int(y0)), min(h, int(y5 + layout.STEM_REACH_S * s))
    x0, x1 = max(0, system.x0), min(w, system.x1 + 1)
    band = mask[r0:r1, x0:x1].astype(np.uint8)
    for a, b in system.barlines:                 # barline columns never hold stems
        pad = int(round(layout.STEM_BARLINE_PAD_S * s))
        band[:, max(0, a - x0 - pad):max(0, b - x0 + pad + 1)] = 0
    vertical = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((ink.odd(layout.STEM_MIN_S * s), 1), np.uint8))
    n, vlabels, stats, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    cands = []                                   # (x0, top, width, bottom, label)
    for k in range(1, n):
        cx, cy, cw, ch, _ = stats[k]
        if cy + ch - 1 + r0 <= y5 + layout.STEM_BELOW_S * s:
            continue
        if cw > layout.STEM_MAX_W_S * s:
            # the box may be widened by a flag or beam start at the tip (marlboro bar 47: 5-px stems in 10-11 px
            # boxes): the stem's width is the median width of its rows
            rows = (vlabels[cy:cy + ch, cx:cx + cw] == k).sum(axis=1)
            if float(np.median(rows)) > layout.STEM_MAX_W_S * s:
                continue
            cols = np.flatnonzero((vlabels[cy:cy + ch, cx:cx + cw] == k).sum(axis=0) >= ch / 2)
            if not cols.size:
                continue                        # no column runs its height: not a stem
            # the stem's own width is its median row width (the dot allowance scales with it, bar 49)
            cx, cw = cx + int(cols[0]), max(int(cols[-1] - cols[0] + 1), int(round(float(np.median(rows)))))
        cands.append((cx + x0, cy + r0, cw, cy + ch - 1 + r0, k))
    if style is None:
        # long stems (starting near the staff) define the tip row; letters or text further out never start near it
        long_ = [c for c in cands if c[1] <= y5 + layout.STEM_SHORT_TOP_S * s]
        if len(long_) < layout.STEM_MIN_COUNT:
            return None
        tip_row = float(np.median([c[3] for c in long_]))
        # stems start right under their note (dream, summer, chauchau) or all below the staff (mishiranu); only in
        # the first style does a gap above the stem top mean "no note" (stem-only tie)
        under_note = float(np.median([c[1] for c in long_])) <= y5 + layout.STEM_UNDER_NOTE_S * s
    else:
        tip_row, under_note = y5 + style.tip_s * s, style.under_note
    stems = [c for c in cands if abs(c[3] - tip_row) <= layout.STEM_TIP_TOL_S * s]
    marks = _without_lines(mask, s)
    probe = cv2.dilate(marks.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0   # 1-px tolerance for the ray probes
    strokes = np.zeros(mask.shape, bool)         # the accepted stems: an X's height is measured without its stem
    strokes[r0:r1, x0:x1] = np.isin(vlabels, [c[4] for c in stems])
    strokes = cv2.dilate(strokes.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # stem edges, beam junctions
    digits = _digit_pixels(probe & ~strokes, system.string_y, s)
    xmap = np.where(digits, 0, _x_response(probe, s))
    out = []
    stem_w = float(np.median([cw for _, _, cw, _, _ in stems])) if stems else None   # the system's stem width
    for cx, top, cw, bottom, _ in stems:
        x = cx + (cw - 1) / 2
        short = top > y5 + layout.STEM_SHORT_TOP_S * s
        beams = _beams(mask, x, cw, bottom, s)
        dots = _dots(marks, x, cw, bottom, s, stem_w)
        head = _short_head(marks, digits, system, x, s) if short else _head(marks, probe, xmap, digits, system, x, top, s,
                                                                        under_note)
        value = 2 if short else VALUES.get(beams)
        out.append(Stem(x, top, bottom, "below", short, beams, dots, head, value, 1.0 if value else 0.0))
    out.sort(key=lambda st: st.x)
    log.debug("Stems: %d, tip row %.0f", len(out), tip_row)
    return out, (tip_row - y5) / s, under_note


def _without_lines(mask: np.ndarray, s: float) -> np.ndarray:
    """Ink minus staff lines and beams (horizontal runs >= 0.8 s)."""
    u = mask.astype(np.uint8)
    lines = cv2.morphologyEx(u, cv2.MORPH_OPEN, np.ones((1, ink.odd(layout.LINE_REMOVE_S * s)), np.uint8))
    return (u > 0) & (lines == 0)


def _beams(mask: np.ndarray, x: float, cw: int, tip: int, s: float, reach_s: float = layout.BEAM_REACH_S,
           strip_s: float = layout.BEAM_STRIP_S, fill: float = layout.BEAM_FILL,
           min_s: float = layout.BEAM_MIN_S) -> int:
    """Beams/flags: separate horizontal ink runs >= min_s thick touching the stem within reach_s of its tip, counted
    on each side; the larger count wins (ADR 0004 §1). The standard staff reads with its own spacing and constants
    (WP5c)."""
    h, w = mask.shape
    reach = int(round(reach_s * s))
    strip = max(2, int(round(strip_s * s)))
    rows = slice(max(0, tip - reach), min(h, tip + 2))
    best = 0
    for lo, hi in ((int(x - cw / 2) - strip, int(x - cw / 2)), (int(x + cw / 2) + 1, int(x + cw / 2) + 1 + strip)):
        lo, hi = max(0, lo), min(w, hi)
        if hi - lo < 2:
            continue
        filled = mask[rows, lo:hi].mean(axis=1) >= fill
        thick = min_s * s
        runs = [b - a + 1 for a, b in _runs(filled)]
        best = max(best, sum(1 for r in runs if r >= thick))
    return best


def _dots(marks: np.ndarray, x: float, cw: int, tip: int, s: float, stem_w: float | None = None) -> int:
    """Augmentation dot: a small blob DOT_DX_S right of the stem, from DOT_ABOVE_S above the tip (inside a beamed
    group the dot sits above the beam, dream t=105 s: 0.76 s) to DOT_BELOW_S below it. The window starts 2 px past
    the stem's edge (its edge pixels are not a dot) and the blob is roughly round: within DOT_SIZE_S, or a filled disc
    up to DOT_DISC_MAX_S (thick glowing ink: marlboro's 0.31-0.34 s dots)."""
    h, w = marks.shape
    xa, xb = int(np.ceil(x + cw / 2)) + 2, int(x + layout.DOT_DX_S[1] * s)
    ya, yb = int(tip - layout.DOT_ABOVE_S * s), int(tip + layout.DOT_BELOW_S * s)
    win = marks[max(0, ya):min(h, yb), max(0, xa):min(w, xb)].astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
    lo, hi = layout.DOT_SIZE_S[0] * s, layout.DOT_SIZE_S[1] * s
    # larger dots only where the system's stems are thick (marlboro); thin-stem videos keep DOT_SIZE_S (cr-p2)
    big = min(layout.DOT_DISC_MAX_S * s, max(hi, layout.DOT_STEM_W * (cw if stem_w is None else stem_w)))

    def dot(k: int) -> bool:
        w, h, area = stats[k, 2], stats[k, 3], stats[k, 4]
        if lo <= w <= hi and lo <= h <= hi and 0.5 <= w / h <= 2:
            return True
        # a larger blob only as a filled disc (marlboro's glowing dots; chauchau bars 16/56 hold looser blobs there)
        return (hi < max(w, h) <= big and min(w, h) >= lo and 1 / layout.DOT_DISC_ASPECT <= w / h
                <= layout.DOT_DISC_ASPECT and area >= layout.DOT_DISC_FILL * w * h)

    return int(any(dot(k) for k in range(1, n)))


def _short_head(marks: np.ndarray, digits: np.ndarray, system: System, x: float, s: float) -> str:
    """A short (half-note) stem is a note's when a fret digit or other ink (a ringed fret: dream t=113 s) stands in the
    staff above it (line-free ink within STEM_EVENT_DX_S), else a stem-only tie (marlboro bar 25: a half held by tie
    arcs from the column before)."""
    dx = int(round(layout.STEM_EVENT_DX_S * s))
    ya = max(0, int(system.string_y[0] - layout.HEAD_ABOVE_S * s))
    yb = int(np.ceil(system.string_y[-1] + layout.HEAD_GAP_S * s))
    cols = slice(max(0, int(x) - dx), int(x) + dx + 1)
    ink_rows = marks[ya:yb, cols].sum(axis=1) >= max(1, layout.HEAD_MIN_PX)
    return "note" if digits[ya:yb, cols].any() or ink_rows.any() else "none"


def _head(marks: np.ndarray, probe: np.ndarray, xmap: np.ndarray, digits: np.ndarray, system: System, x: float,
          top: int, s: float, under_note: bool) -> str:
    """What sits at the stem's top end: a fret ("note"), a strum slash, a muted X, or nothing (stem-only tie).

    Probes on the line-free ink (the stem itself kept): a slash is a straight stroke leaving the stem top up and to
    the right at 30-70 degrees for SLASH_LEN_S, its middle off the string lines (a "7" is centred on its line, §4.3
    guard); an X is a point off the lines near the stem top (X centres sit up to 0.5 s beside the stem, dream
    t=113 s) whose four diagonal arms are all ink. Otherwise ink
    right above the stem is a note; in the under-note style no ink within HEAD_GAP_S above is a stem-only tie.
    A digit box within HEAD_GAP_S above the stem top decides "note" first (tie arcs leave digits as long strokes).
    """
    lines = system.string_y
    h, w = marks.shape
    dx = int(round(layout.STEM_EVENT_DX_S * s))
    above = digits[max(0, int(top - layout.HEAD_GAP_S * s)):max(0, top), max(0, int(x) - dx):min(w, int(x) + dx + 1)]
    if above.any():                              # a digit right above the stem: a note, whatever strokes leave it
        return "note"
    if _x_near(xmap, lines, x, top, s):          # first: a run of touching X's also holds an up-right ray
        return "muted"
    if _slash_from(probe, digits, lines, x, top, s):
        return "slash"
    ya = max(0, int(lines[0] - layout.HEAD_ABOVE_S * s))
    col = marks[ya:max(ya, top - 1), max(0, int(x) - dx):min(w, int(x) + dx + 1)]
    rows = np.flatnonzero(col.sum(axis=1) >= max(1, layout.HEAD_MIN_PX))
    if not len(rows):
        return "none"
    if under_note and (top - 1 - ya) - rows[-1] > layout.HEAD_GAP_S * s:
        return "none"                            # stems start under their note; nothing right above = stem-only tie
    return "note"


def _ray(probe: np.ndarray, x0: float, y0: float, angle: float, start: float, length: float) -> float:
    """Inked fraction of the ray from (x0, y0) at `angle` degrees (counter-clockwise from +x, y up), from `start` to
    `length` px along it."""
    h, w = probe.shape
    t = np.arange(start, length + 1)
    xs = np.round(x0 + t * np.cos(np.radians(angle))).astype(int)
    ys = np.round(y0 - t * np.sin(np.radians(angle))).astype(int)
    ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
    return float(probe[ys[ok], xs[ok]].mean()) if ok.any() else 0.0


def _off_line(lines: list[float], y: float, s: float) -> bool:
    return min(abs(y - ly) for ly in lines) > layout.HEAD_ON_LINE_S * s


def _slash_from(probe: np.ndarray, digits: np.ndarray, lines: list[float], x: float, top: int, s: float) -> bool:
    """A straight stroke from the stem top up-right at HEAD_SLASH_ANGLE for SLASH_LEN_S, its middle off the lines and
    not inside a digit (a "2" or "7" right above the stem holds such a stroke too, summer t=21 s)."""
    length = layout.SLASH_LEN_S * s
    for dy in range(-int(layout.SLASH_START_S * s), int(layout.SLASH_START_S * s) + 1):
        for angle in range(int(layout.HEAD_SLASH_ANGLE[0]), int(layout.HEAD_SLASH_ANGLE[1]) + 1, 5):
            if _ray(probe, x, top + dy, angle, 0, length) >= layout.SLASH_FILL:
                mid_y = top + dy - length / 2 * np.sin(np.radians(angle))
                mid_x = int(round(x + length / 2 * np.cos(np.radians(angle))))
                inside = (0 <= int(mid_y) < digits.shape[0] and 0 <= mid_x < digits.shape[1]
                          and digits[int(mid_y), mid_x])
                if _off_line(lines, mid_y, s) and not inside:
                    return True
    return False


def _x_response(probe: np.ndarray, s: float) -> np.ndarray:
    """Per pixel, the smallest inked fraction of the four diagonal arms (X_ARM_S long, from 2 px out) around it."""
    h, w = probe.shape
    arm = max(2, int(round(layout.X_ARM_S * s)))
    pad = arm + 3
    padded = np.zeros((h + 2 * pad, w + 2 * pad), np.float32)
    padded[pad:pad + h, pad:pad + w] = probe
    diag = np.full((h, w), np.inf, np.float32)
    for sx, sy in ((1, -1), (-1, -1), (-1, 1), (1, 1)):
        acc = np.zeros((h, w), np.float32)
        for d in range(2, 2 + arm):
            acc += padded[pad + sy * d:pad + sy * d + h, pad + sx * d:pad + sx * d + w]
        diag = np.minimum(diag, acc / arm)
    return diag


def _digit_pixels(pieces: np.ndarray, lines: list[float], s: float) -> np.ndarray:
    """Boxes of digit-like components of `pieces` (stems removed): DIGIT_HEIGHT_S tall and centred on a string line
    (§4.3: digits are centred on their line). Neither a slash nor an X is read inside one (a bold "5" holds four
    diagonals; dream's muted X's are centred 0.3 s off their line)."""
    k = max(1, int(round(layout.DIGIT_OPEN_S * s)))      # cuts thin tie arcs off the digits they leave (summer t=21 s)
    opened = cv2.morphologyEx(pieces.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    heights = stats[:, cv2.CC_STAT_HEIGHT]
    centres = stats[:, cv2.CC_STAT_TOP] + (heights - 1) / 2
    on_line = np.min(np.abs(centres[:, None] - np.asarray(lines)[None, :]), axis=1) <= layout.HEAD_ON_LINE_S * s
    digit = on_line & (heights >= layout.DIGIT_HEIGHT_S[0] * s) & (heights <= layout.DIGIT_HEIGHT_S[1] * s)
    digit[0] = False
    out = np.zeros(pieces.shape, bool)
    for k in np.flatnonzero(digit):              # the whole box: a probe point may fall between a digit's strokes
        bx, by, bw, bh, _ = stats[k]
        out[by:by + bh, bx:bx + bw] = True
    return out


def _x_near(xmap: np.ndarray, lines: list[float], x: float, top: int, s: float) -> bool:
    """An X: a centre off the lines within X_DX_S of the stem and X_ABOVE_S above / X_BELOW_S below its top whose
    four diagonal arms are all ink (X_FILL)."""
    h, w = xmap.shape
    xa, xb = max(0, int(x - layout.X_DX_S * s)), min(w, int(x + layout.X_DX_S * s) + 1)
    for cy in range(max(0, int(top - layout.X_ABOVE_S * s)), min(h, int(top + layout.X_BELOW_S * s) + 1)):
        if _off_line(lines, cy, s) and xmap[cy, xa:xb].max() >= layout.X_FILL:
            return True
    return False


def _rests(mask: np.ndarray, system: System, stems: list[Stem]) -> list[Rest]:
    """Rests inside the staff: candidates by shape, type from the `rest` reference group (shape rule as fallback).

    Candidates: components of the ink with staff lines removed except where ink crosses them (a rest crossing a line
    stays whole), inside the staff band, away from stems and stem tops (a mark there is the stem's head), barlines
    and the clef zone at the staff start.
    - solid bar (fill >= REST_BLOCK_FILL, REST_BLOCK_W_S wide, REST_BLOCK_H_S tall): hanging from a line = whole (1),
      sitting on a line = half (2);
    - flag/zigzag rest (REST_H_S tall, REST_W_S wide, fill REST_FILL, stroke >= REST_STROKE_S): wide top and narrow
      bottom (bottom quarter < REST_TAPER x the wider of the top two quarters) = flagged rest, 8th below REST_16_H_S,
      else 16th; bottom quarter >= REST_WIDEN x the top one = quarter (summer: 0.35 -> 0.63 s; 8th/16th:
      0.7 -> 0.3 s); centred REST_CENTRE_S below the top line (a bend arrow above the staff is not a rest).
    """
    s = system.s
    h, w = mask.shape
    y0, y5 = system.string_y[0], system.string_y[-1]
    r0, r1 = max(0, int(y0 - layout.REST_BAND_S * s)), min(h, int(y5 + layout.REST_BAND_S * s) + 1)
    start = system.barlines[0][1] if system.barlines else system.x0   # lines may run past the edge line (chauchau)
    c0, c1 = max(0, int(start + layout.REST_CLEF_ZONE_S * s)), min(w, system.x1 + 1)
    if c1 <= c0:
        return []
    band = _crossing_marks(mask, s)[r0:r1, c0:c1].astype(np.uint8)
    pad = int(round(layout.STEM_BARLINE_PAD_S * s))
    for a, b in system.barlines:
        band[:, max(0, a - c0 - pad):max(0, b - c0 + pad + 1)] = 0
    gap = int(round(layout.REST_STEM_GAP_S * s))
    for st in stems:
        band[:, max(0, int(st.x) - c0 - gap):max(0, int(st.x) - c0 + gap + 1)] = 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    marks = _without_lines(mask, s)
    out = []
    for k in range(1, n):
        bx, by, bw, bh, area = stats[k]
        if bx == 0:
            continue                               # cut by the clef zone: part of the clef or time signature
        fill = area / (bw * bh)
        top, bottom = by + r0, by + bh - 1 + r0
        grow = layout.REST_STEM_TOP_S * s        # a mark at a stem's top end is that stem's head (slash, X, digit)
        if any(bx + c0 - grow <= st.x <= bx + c0 + bw - 1 + grow and top - grow <= st.top <= bottom + grow
               for st in stems):
            continue
        value = None
        if (fill >= layout.REST_BLOCK_FILL and layout.REST_BLOCK_W_S[0] * s <= bw <= layout.REST_BLOCK_W_S[1] * s
                and layout.REST_BLOCK_H_S[0] * s <= bh <= layout.REST_BLOCK_H_S[1] * s):
            if min(abs(top - y) for y in system.string_y) <= layout.REST_ON_LINE_S * s:
                value = 1
            elif min(abs(bottom - y) for y in system.string_y) <= layout.REST_ON_LINE_S * s:
                value = 2
            else:
                continue
        elif (layout.REST_H_S[0] * s <= bh <= layout.REST_H_S[1] * s
              and layout.REST_W_S[0] * s <= bw <= layout.REST_W_S[1] * s
              and layout.REST_FILL[0] <= fill <= layout.REST_FILL[1]
              and layout.REST_CENTRE_S[0] * s <= (top + bottom) / 2 - y0 <= layout.REST_CENTRE_S[1] * s):
            sub = (labels[by:by + bh, bx:bx + bw] == k).astype(np.uint8)
            if cv2.distanceTransform(sub, cv2.DIST_L2, 3).max() * 2 < layout.REST_STROKE_S * s:
                continue
            q = max(1, bh // 4)
            widths = []
            for i in range(4):
                cols = np.flatnonzero(sub[i * q:(i + 1) * q if i < 3 else bh].any(axis=0))
                widths.append(cols[-1] - cols[0] + 1 if len(cols) else 0)
            if widths[3] < layout.REST_TAPER * max(widths[0], widths[1]):
                value = 8 if bh < layout.REST_16_H_S * s else 16
            elif widths[3] >= layout.REST_WIDEN * widths[0]:
                value = 4
            else:
                continue                           # e.g. one side of a ring around a fret (dream t=113 s)
        else:
            continue
        # the type comes from the 'rest' reference group (rendered + harvested crops); the shape rule above stays
        # the fallback when the match is not confident (whole vs half is always the line contact: both are 'block')
        crop = (labels[by:by + bh, bx:bx + bw] == k).astype(np.uint8)
        m = glyphs.match(crop, "rest")
        confidence, doubt = m.score, ""
        if m.confident:
            if m.label != "block":
                value = int(m.label)
            elif value not in (1, 2):
                continue                           # a bar-shaped match where no bar rest is: not a rest
        elif (m.label == "block") != (value in (1, 2)) or (m.label != "block" and int(m.label) != value):
            # the shape rule's value stands, but never silently against the references (cr-frets W1)
            doubt = (f"[rhythm] rest read as {value} by shape, references say {m.label} ({m.score:.2f}, "
                     "not confident)")
        box = (bx + c0, top, bx + c0 + bw - 1, bottom)
        out.append(Rest(box[0] + (bw - 1) / 2, (top + bottom) / 2, box, value, confidence,
                        _rest_dot(marks, box, s), doubt))
    out.sort(key=lambda r: r.x)
    return out


def _rest_dot(marks: np.ndarray, box: tuple[int, int, int, int], s: float) -> int:
    """Augmentation dot of a rest: a blob of REST_DOT_SIZE_S, roughly round, its left edge REST_DOT_DX_S right of the
    rest's box and its centre within REST_DOT_DY_S of the rest's centre height (qa-staff: summer p54)."""
    h, w = marks.shape
    xa, xb = int(box[2] + layout.REST_DOT_DX_S[0] * s), int(box[2] + layout.REST_DOT_DX_S[1] * s)
    cy = (box[1] + box[3]) / 2
    ya, yb = int(cy - layout.REST_DOT_DY_S * s - layout.REST_DOT_SIZE_S[1] * s), int(cy + (layout.REST_DOT_DY_S +
                                                                                      layout.REST_DOT_SIZE_S[1]) * s)
    win = marks[max(0, ya):min(h, yb), max(0, xa):min(w, xb)].astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(win, connectivity=8)
    lo, hi = layout.REST_DOT_SIZE_S[0] * s, layout.REST_DOT_SIZE_S[1] * s
    return int(any(lo <= stats[k, 2] <= hi and lo <= stats[k, 3] <= hi and 0.5 <= stats[k, 2] / stats[k, 3] <= 2
                   and stats[k, 0] <= (layout.REST_DOT_DX_S[1] - layout.REST_DOT_DX_S[0]) * s
                   and abs(cents[k][1] + max(0, ya) - cy) <= layout.REST_DOT_DY_S * s for k in range(1, n)))


def _hollow_slashes(mask: np.ndarray, system: System) -> list[tuple[float, float, int, int]]:
    """Hollow slash heads (ADR 0004 §4, mishiranu p39), found by their counter in the ink with its string lines (the
    head's outline and the lines it crosses enclose it): a blank area HOLLOW_H_S tall, HOLLOW_W_S wide, at least
    HOLLOW_HOLE_S (s^2), only HOLLOW_ROW_W_S wide per row (the gap between two neighbouring slashes is wider), centred
    at least HOLLOW_OFF_LINE_S off every line (digit counters sit on their line) and rising to the right (its left
    end lower by HOLLOW_SLANT of its height). Returns the counter box (x0, y1, x1, y0): its lower-left corner is
    where a stem would join the head."""
    s = system.s
    lines = system.string_y
    h, w = mask.shape
    r0, r1 = max(0, int(lines[0] - layout.REST_BAND_S * s)), min(h, int(lines[-1] + layout.REST_BAND_S * s) + 1)
    c0, c1 = max(0, system.x0), min(w, system.x1 + 1)
    ink = mask[r0:r1, c0:c1]
    n, labels, stats, _ = cv2.connectedComponentsWithStats((~ink).astype(np.uint8), connectivity=4)
    # the head's own outline joins its two sides; two neighbouring slashes are separate marks inside the staff band
    _, parts = cv2.connectedComponents(_lines_blanked(ink, lines, r0, s).astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        bx, by, bw, bh, area = stats[k]
        if bx == 0 or by == 0 or bx + bw >= ink.shape[1] or by + bh >= ink.shape[0]:
            continue                                       # open to the border: not a counter
        if not (layout.HOLLOW_H_S[0] * s <= bh <= layout.HOLLOW_H_S[1] * s
                and layout.HOLLOW_W_S[0] * s <= bw <= layout.HOLLOW_W_S[1] * s
                and area >= layout.HOLLOW_HOLE_S * s * s):
            continue
        cy = by + r0 + bh / 2
        if min(abs(cy - y) for y in lines) < layout.HOLLOW_OFF_LINE_S * s:
            continue
        sub = labels[by:by + bh, bx:bx + bw] == k
        widths = sub.sum(axis=1)
        if not layout.HOLLOW_ROW_W_S[0] * s <= float(np.median(widths[widths > 0])) <= layout.HOLLOW_ROW_W_S[1] * s:
            continue
        ys, xs = np.nonzero(sub)
        if ys[xs <= xs.min() + 1].mean() - ys[xs >= xs.max() - 1].mean() < layout.HOLLOW_SLANT * bh:
            continue                                       # it must rise to the right
        row = by + bh // 2
        inside = np.flatnonzero(labels[row, bx:bx + bw] == k) + bx
        left = np.flatnonzero(parts[row, :inside.min()])
        right = np.flatnonzero(parts[row, inside.max() + 1:])
        if not len(left) or not len(right) or parts[row, left[-1]] != parts[row, inside.max() + 1 + right[0]]:
            continue                                       # bounded by two different marks, not one outline
        out.append((float(bx + c0), float(by + r0 + bh - 1), int(bx + c0 + bw - 1), int(by + r0)))
    return out


def _lines_blanked(ink: np.ndarray, lines: list[float], r0: int, s: float) -> np.ndarray:
    """A copy of `ink` (rows from page row r0) without its string-line pixels; a line pixel stays where a mark
    crosses (ink just above and just below, +-2 px sideways for a slanted stroke). Short horizontal strokes off the
    lines (an arc's top, a head's edge) stay, unlike in _crossing_marks."""
    out = ink.copy()
    half = max(1, int(round(layout.HOLLOW_LINE_S * s)))
    near = np.ones((1, 5), np.uint8)
    for y in lines:
        a, b = int(round(y)) - half - r0, int(round(y)) + half - r0
        if a - 3 < 0 or b + 4 > out.shape[0]:
            continue
        above = cv2.dilate(ink[a - 3:a].any(axis=0).astype(np.uint8)[None], near)[0] > 0
        below = cv2.dilate(ink[b + 1:b + 4].any(axis=0).astype(np.uint8)[None], near)[0] > 0
        out[a:b + 1] &= above & below
    return out


def _crossing_marks(mask: np.ndarray, s: float) -> np.ndarray:
    """Ink minus staff lines, except where ink continues straight above and below the line (a crossing mark)."""
    u = mask.astype(np.uint8)
    lines = cv2.morphologyEx(u, cv2.MORPH_OPEN, np.ones((1, ink.odd(layout.LINE_REMOVE_S * s)), np.uint8)) > 0
    t = max(2, int(round(layout.REST_CROSS_S * s)))
    up = np.zeros_like(mask)
    up[t:] = mask[:-t]
    down = np.zeros_like(mask)
    down[:-t] = mask[t:]
    return (mask & ~lines) | (lines & up & down)


def _runs(on: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.r_[0, on.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1).tolist(), (np.flatnonzero(d == -1) - 1).tolist()))


@dataclass
class Note:
    """A notehead of the standard staff with its stem (WP5c)."""
    x: float                     # head centre
    y: float
    up: bool                     # stem up (head at its bottom end)
    filled: bool
    beams: int
    dots: int
    value: int | None            # 2, 4, 8, 16, 32 (None = more beams than a 32nd)


def read_notation(mask: np.ndarray, system: System) -> list[Note]:
    """Noteheads with stems of the 5-line staff above a TAB system (architecture §4.4 standard-staff style, WP5c).
    Durations only: the staff is never a note source. A stem is vertical ink >= NOTE_STEM_MIN_S tall in the notation
    band; a head is looked for at both ends (left of an up-stem's bottom, right of a down-stem's top; retried a
    little towards the stem, never high above the staff where chord names sit);
    filled heads with 0 / 1 / 2 beams or flags at the tip are quarter / 8th / 16th, hollow heads with a stem halves;
    a dot right of the head adds half. All sizes in the notation staff's own spacing.

    Args:
        mask: Ink mask of the page (bool), e.g. Page.ink.
        system: A system with `notation` (top, bottom, spacing).

    Returns:
        The notes, in x order; [] without a 5-line staff.
    """
    if system.notation is None:
        return []
    top, _, sn = system.notation
    h, w = mask.shape
    r0, r1 = max(0, int(top - layout.NOTE_REACH_S * sn)), min(h, int(system.string_y[0] - layout.NOTE_TAB_GAP_S
                                                                       * system.s))
    x0, x1 = max(0, system.x0), min(w, system.x1 + 1)
    band = mask[r0:r1, x0:x1].astype(np.uint8)
    for a, b in system.barlines:                 # barline columns hold no stems
        band[:, max(0, a - x0 - 2):max(0, b - x0 + 3)] = 0
    vertical = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((ink.odd(layout.NOTE_STEM_MIN_S * sn), 1), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    # without long horizontal runs (staff and ledger lines, beams) a head is a blob beside its stem end; a beam end
    # leaves nothing there and a flag reaches less far (cr-wp5c M1: the tip is never read as a hollow head)
    u = mask.astype(np.uint8)
    runs = cv2.morphologyEx(u, cv2.MORPH_OPEN, np.ones((1, ink.odd(layout.NOTE_RUN_REMOVE_S * sn)), np.uint8))
    short = (u > 0) & (runs == 0)
    out = []
    for k in range(1, n):
        cx, cy, cw, ch, _ = stats[k]
        if cw > layout.NOTE_STEM_MAX_W_S * sn:
            continue
        x, a, b = cx + x0 + (cw - 1) / 2, cy + r0, cy + ch - 1 + r0
        # either end may carry a head (an up-stem's bottom, a down-stem's top); a beam's ink at the other end must
        # not decide it, so each end with head ink is read (a spurious one finds no TAB column or a longer value)
        for up, end, side in ((True, b, -1), (False, a, 1)):
            for y in (end, end + side * layout.NOTE_HEAD_RETRY_S * sn):     # at the end, then towards the stem
                if (_head_fill(mask, x, y, sn, side) >= layout.NOTE_HEAD_MIN_FILL
                        and _head_extent(short, x, cw, y, sn, side)):
                    break
            else:
                continue
            hx, hy = x + side * layout.NOTE_HEAD_DX_S * sn, y
            if hy < top - layout.NOTE_HEAD_ABOVE_S * sn:
                continue
            filled = _centre_fill(mask, hx, hy, sn) >= layout.NOTE_FILLED
            flipped = mask[::-1] if up else mask
            tip = h - 1 - a if up else b
            beams = _beams(flipped, x, cw, tip, sn, layout.NOTE_BEAM_REACH_S, layout.NOTE_BEAM_STRIP_S,
                           layout.NOTE_BEAM_FILL, layout.NOTE_BEAM_MIN_S)
            value = VALUES.get(beams) if filled else 2
            out.append(Note(hx, hy, up, filled, beams, _note_dot(mask, hx, hy, sn), value))
    out.sort(key=lambda nt: nt.x)
    log.debug("Standard staff: %d notes", len(out))
    return out


def _head_extent(short: np.ndarray, x: float, cw: int, y: float, sn: float, side: int) -> bool:
    """Ink beside the stem end (rows within NOTE_HEAD_ROWS_S, long runs removed) reaches as far as a head does."""
    h, w = short.shape
    rows = slice(max(0, int(y - layout.NOTE_HEAD_ROWS_S * sn)), min(h, int(y + layout.NOTE_HEAD_ROWS_S * sn) + 1))
    edge = int(np.ceil(x + cw / 2)) if side > 0 else int(x - cw / 2)
    far = int(layout.NOTE_HEAD_EXTENT_S[1] * sn * 1.6)
    cols = short[rows, edge:min(w, edge + far)] if side > 0 else short[rows, max(0, edge - far):edge][:, ::-1]
    on = cols.any(axis=0)
    gap = max(2, int(round(layout.NOTE_HEAD_GAP_S * sn)))
    reach, empty = 0, 0
    for k, filled in enumerate(on):     # ink contiguous from the stem (a dot beyond a gap is not the head)
        if filled:
            reach, empty = k + 1, 0
        else:
            empty += 1
            if empty >= gap and reach:
                break
    return layout.NOTE_HEAD_EXTENT_S[0] * sn <= reach <= layout.NOTE_HEAD_EXTENT_S[1] * sn


def _head_fill(mask: np.ndarray, x: float, y: float, sn: float, side: int) -> float:
    """Ink share of the head box beside a stem end (side -1 left, +1 right)."""
    hw, hh = int(layout.NOTE_HEAD_BOX_S[0] * sn), int(layout.NOTE_HEAD_BOX_S[1] * sn)
    xa = int(x - hw) if side < 0 else int(x + 1)
    box = mask[max(0, int(y - hh / 2)):max(0, int(y + hh / 2)), max(0, xa):max(0, xa + hw)]
    return float(box.mean()) if box.size else 0.0


def _centre_fill(mask: np.ndarray, x: float, y: float, sn: float) -> float:
    dx, dy = layout.NOTE_CENTRE_S[0] * sn, layout.NOTE_CENTRE_S[1] * sn
    box = mask[max(0, int(y - dy)):int(y + dy) + 1, max(0, int(x - dx)):int(x + dx) + 1]
    return float(box.mean()) if box.size else 0.0


def _note_dot(mask: np.ndarray, x: float, y: float, sn: float) -> int:
    """An augmentation dot: a whole small component in the window right of the head (a clipped piece of a
    neighbouring head is not one)."""
    h, w = mask.shape
    ya, yb = int(y - layout.NOTE_DOT_DY_S * sn), int(y + layout.NOTE_DOT_DY_S * sn)
    xa, xb = int(x + layout.NOTE_DOT_DX_S[0] * sn), int(x + layout.NOTE_DOT_DX_S[1] * sn)
    pad = int(sn)
    oy, ox = max(0, ya - pad), max(0, xa - pad)
    big = mask[oy:min(h, yb + pad), ox:min(w, xb + pad)].astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(big, connectivity=8)
    lo, hi = layout.NOTE_DOT_SIZE_S[0] * sn, layout.NOTE_DOT_SIZE_S[1] * sn
    for k in range(1, n):
        bx, by, bw, bh, _ = stats[k]
        bx, by = bx + ox, by + oy
        if xa <= bx and bx + bw <= xb and ya <= by and by + bh <= yb and lo <= bw <= hi and lo <= bh <= hi:
            return 1
    return 0


def notation_value(notes: list[Note], x: float, sn: float) -> tuple[int, int] | None:
    """(value, dots) of the TAB column at x: the shortest of the heads above it (the event lasts until the next onset;
    a longer note of another voice is held under it); None when no head with a readable value is there."""
    near = _column(notes, x, sn)
    if not near:
        return None
    best = min(near, key=lambda nt: DOT_FACTOR[nt.dots] / nt.value)
    return best.value, best.dots


def _column(notes: list[Note], x: float, sn: float) -> list[Note]:
    return [nt for nt in notes if abs(nt.x - x) <= layout.NOTE_COLUMN_S * sn and nt.value is not None]


def _held(notes: list[Note], x: float, sn: float) -> bool:
    """A head of the column at x lasts longer than the column's shortest one (another voice is held under it)."""
    lengths = {DOT_FACTOR[nt.dots] / nt.value for nt in _column(notes, x, sn)}
    return len(lengths) > 1


def mark_from_notation(bars: list, notes: list[Note], sn: float) -> None:
    """Standard-staff marks for the TAB events of a video without TAB rhythm marks (WP5c): a bar whose every note
    column has a staff value gets them (RhythmMark.staff); a bar with any column the staff does not give keeps no
    marks - it resolves by spacing as before, never a mix - and records those x in `staff_missing`."""
    for bar in bars:
        events = [e for e in bar.events if e.kind == "notes"]
        values = [notation_value(notes, e.x, sn) for e in events]
        bar.staff_missing = [float(e.x) for e, v in zip(events, values) if v is None]
        bar.held_voice = any(_held(notes, e.x, sn) for e in events)    # logged by the pipeline with its bar number
        if not events or bar.staff_missing:
            continue
        for e, (value, dots) in zip(events, values):
            e.mark = RhythmMark(value, dots, None, False, 1.0, False, staff=True)


def head_shape(mask: np.ndarray, x: float, y: float, sn: float) -> tuple[str, float]:
    """Shape of the notehead centred near (x, y) (WP5: harmonics are printed as diamonds): stems and staff/ledger lines
    (runs >= SHAPE_RUN_S) are removed, a row a line crossed is rebuilt from the clean rows next to it (their union, so
    a diamond point lying on a line keeps its tip), and the head is filled by its convex hull (hollow heads too).
    Pointedness = mean height of its outer SHAPE_ENDS columns / its height: a diamond ends in points (low), an oval,
    tilted or not, does not.

    Returns:
        (shape, pointedness): shape "diamond" / "oval" / "unsure" (between DIAMOND_MAX and OVAL_MIN), or "" when no
        head-sized blob (SHAPE_SIZE_S) is there (a beam corner, a clef piece) - "" is never a diamond.
    """
    h, w = mask.shape
    reach = layout.SHAPE_RUN_S + 2.5            # a stem is longer than a head: look far enough to see it whole
    ty0, ty1 = max(0, int(y - reach * sn)), min(h, int(y + reach * sn) + 1)
    x0, x1 = max(0, int(x - 2 * sn)), min(w, int(x + 2 * sn) + 1)
    tall = mask[ty0:ty1, x0:x1].astype(np.uint8)
    if tall.size == 0:
        return "", 0.0
    k = ink.odd(layout.SHAPE_RUN_S * sn)
    vertical = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
    lines = cv2.morphologyEx(tall, cv2.MORPH_OPEN, np.ones((1, k), np.uint8))
    clean = tall & (1 - vertical) & (1 - lines)
    cx, cy = x - x0, y - ty0
    crossed = np.where(lines[:, max(0, int(cx - 0.7 * sn)):int(cx + 0.7 * sn) + 1].any(axis=1))[0]
    kept = np.setdiff1d(np.arange(clean.shape[0]), crossed)
    rebuilt = clean.copy()
    for r in crossed:
        above, below = kept[kept < r], kept[kept > r]
        rebuilt[r] = (clean[above[-1]] if len(above) else 0) | (clean[below[0]] if len(below) else 0)
    r0 = max(0, int(cy - layout.SHAPE_HALF_S * sn))
    win = rebuilt[r0:int(cy + layout.SHAPE_HALF_S * sn) + 1]
    n, labels, _, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
    c = cy - r0
    core = labels[max(0, int(c - 0.3 * sn)):int(c + 0.3 * sn) + 1, max(0, int(cx - 0.5 * sn)):int(cx + 0.5 * sn) + 1]
    counts = np.bincount(core.ravel(), minlength=n)
    counts[0] = 0
    if n < 2 or counts.max() == 0:
        return "", 0.0
    # heads are convex: the hull fills a hollow head and bridges the gap a removed stem leaves in its outline
    solid = np.zeros_like(labels, np.uint8)
    cv2.fillConvexPoly(solid, cv2.convexHull(cv2.findNonZero((labels == counts.argmax()).astype(np.uint8))), 1)
    bx, by, bw, bh = cv2.boundingRect(solid)
    (w_lo, w_hi), (h_lo, h_hi) = layout.SHAPE_SIZE_S
    if not (w_lo * sn <= bw <= w_hi * sn and h_lo * sn <= bh <= h_hi * sn):
        return "", 0.0
    heights = solid[by:by + bh, bx:bx + bw].sum(axis=0) / bh
    e = max(1, int(round(layout.SHAPE_ENDS * bw)))
    pointed = float((heights[:e].mean() + heights[-e:].mean()) / 2)
    if pointed <= layout.DIAMOND_MAX:
        return "diamond", pointed
    return ("oval" if pointed >= layout.OVAL_MIN else "unsure"), pointed


def mark_heads(bars: list, notes: list[Note], sn: float, mask: np.ndarray) -> None:
    """WP5: the staff head over each parenthesised fret, on its RawNote.head - "diamond" if a head of the TAB
    column (`_column`) is a diamond (a harmonic, never a tie; pipeline.check_ties), else "unsure" if one is unsure,
    else "" (the tie rule decides). Only columns with a parenthesised fret are measured."""
    for bar in bars:
        for e in bar.events:
            parens = [n for n in e.notes if n.tie_dest]
            if not parens:
                continue
            shapes = [(head_shape(mask, nt.x, nt.y, sn), nt) for nt in _column(notes, e.x, sn)]
            for (shape, pointed), nt in shapes:
                log.debug("x=%.0f: head at (%.0f, %.0f) %s (pointedness %.2f)", e.x, nt.x, nt.y,
                          shape or "not head-sized", pointed)
            found = {shape for (shape, _), _ in shapes}
            head = "diamond" if "diamond" in found else "unsure" if "unsure" in found else ""
            for n in parens:
                n.head = head


def strum_arrows(read: SystemRead, bars: list[RawBar], mask: np.ndarray) -> None:
    """WP7: a strum / arpeggio arrow drawn inside the TAB staff onto the chord to its right (RawEvent.brush). The
    arrow is a vertical line that is no barline, crosses ARROW_STRINGS string lines, ends within ARROW_OUT_S of the
    outer lines and passes one of them by ARROW_LEAVE_S, with a head at exactly one end (rows ARROW_HEAD_W_S wide,
    narrowing to a tip) and a plain line at the other. Head at the top (towards the high strings) = "down", at the
    bottom = "up" (GP8 Brush; the user's GP8-corrected chauchau bar 120 has the top head as Brush Down). A line that
    passes the line gates without exactly one clear head, or an arrow with no chord of >= 2 notes within ARROW_X_S
    to its right, is a [note] WARNING (Notes to check) and not converted."""
    system = read.system
    s = system.s
    ys = system.string_y
    top, bottom = ys[0], ys[-1]
    y0 = max(0, int(top - (layout.ARROW_OUT_S + 1) * s))
    y1 = min(mask.shape[0], int(bottom + (layout.ARROW_OUT_S + 1) * s) + 1)
    x0, x1 = max(0, system.x0), min(mask.shape[1], system.x1 + 1)
    band = mask[y0:y1, x0:x1].astype(np.uint8)
    vertical = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((int(np.ceil(layout.STEM_OPEN_S * s)), 1), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(vertical, connectivity=8)
    events = [e for bar in bars for e in bar.events]
    for k in range(1, n):
        lx, ly, lw, lh = (int(v) for v in st[k, :4])
        a, b = ly + y0, ly + lh + y0                  # page rows of the line
        if lw > layout.STEM_MAX_W_S * s or any(lx + x0 < right + layout.BARLINE_PAD_S * s
                                                and left - layout.BARLINE_PAD_S * s < lx + lw + x0
                                                for left, right in system.barlines):
            continue
        if (sum(a <= y <= b for y in ys) < layout.ARROW_STRINGS or a < top - layout.ARROW_OUT_S * s
                or b > bottom + layout.ARROW_OUT_S * s
                or not (a <= top - layout.ARROW_LEAVE_S * s or b >= bottom + layout.ARROW_LEAVE_S * s)):
            continue
        x = lx + x0 + lw / 2
        ends = [_arrow_end(band, ly, lx, lw, ys, y0, s, +1), _arrow_end(band, ly + lh - 1, lx, lw, ys, y0, s, -1)]
        log.debug("%s: vertical line in the staff rows %d-%d, ends %s", read.at(x), a, b, ends)
        if sorted(ends) != ["head", "tail"]:
            log.warning("%s: [note] vertical line across the staff (strum arrow?) without one clear arrowhead "
                        "(ends: %s); not converted", read.at(x), ", ".join(ends))
            continue
        if _arrow_shaft_width(band, ly, lh, lx, lw, ys, y0, s) > layout.ARROW_SHAFT_W_S * s:
            log.warning("%s: [note] wavy line across the staff (arpeggio arrow?) not converted", read.at(x))
            continue
        brush = "down" if ends[0] == "head" else "up"
        right = [e for e in events if e.kind == "notes" and len(e.notes) >= 2 and 0 < e.x - x <= layout.ARROW_X_S * s]
        if not right:
            log.warning("%s: [note] strum arrow ('%s') with no chord right of it; not converted", read.at(x), brush)
            continue
        event = min(right, key=lambda e: e.x - x)
        event.brush = brush
        log.info("%s: strum arrow '%s' on the chord at x=%.0f", read.at(x), brush, event.x)


def _arrow_shaft_width(band: np.ndarray, ly: int, lh: int, lx: int, lw: int, ys: list[float], y0: int,
                       s: float) -> float:
    """Median width of the ink run through the line over its rows (string-line rows left out): a straight shaft is
    thin, a wavy arpeggio line is wider (it zigzags)."""
    widths = []
    for r in range(ly, ly + lh):
        if any(abs(r + y0 - y) <= layout.ARROW_LINE_S * s for y in ys) or not band[r, lx:lx + lw].any():
            continue
        c0, c1 = lx, lx + lw
        while c0 > 0 and band[r, c0 - 1]:
            c0 -= 1
        while c1 < band.shape[1] and band[r, c1]:
            c1 += 1
        widths.append(c1 - c0)
    return float(np.median(widths)) if widths else 0.0


def _arrow_end(band: np.ndarray, row: int, lx: int, lw: int, ys: list[float], y0: int, s: float, step: int) -> str:
    """One end of a vertical line (its end row, `step` +1 = going down from the top end): "head" when the ink run
    through the line is ARROW_HEAD_W_S wide in the rows near the end and narrower at the tip, "tail" when no row is
    that wide (a digit touching the line end is narrower: chauchau bar 120), else "unclear". Rows on a string line are skipped (the line is a full
    row of ink)."""
    widths = []
    for r in range(row, row + step * int(np.ceil(layout.ARROW_HEAD_S * s)), step):
        if not 0 <= r < band.shape[0] or any(abs(r + y0 - y) <= layout.ARROW_LINE_S * s for y in ys):
            continue
        line = band[r]
        c0, c1 = lx, lx + lw
        while c0 > 0 and line[c0 - 1]:
            c0 -= 1
        while c1 < line.size and line[c1]:
            c1 += 1
        widths.append(c1 - c0 if line[lx:lx + lw].any() else 0)
    if not widths:
        return "unclear"
    lo, hi = layout.ARROW_HEAD_W_S
    wide = max(widths)
    if wide < lo * s:
        return "tail"
    tip = widths[:max(1, len(widths) // 6)]
    if lo * s <= wide <= hi * s and max(tip) < wide and widths.index(wide) > 0:
        return "head"
    return "unclear"


def read_hairpins(read: SystemRead, bars: list[RawBar], mask: np.ndarray) -> None:
    """WP8: hairpins under the TAB onto the events within their x extent (+- HAIRPIN_PAD_S; RawEvent.hairpin). A
    hairpin is one ink component within HAIRPIN_REACH_S below the bottom line, at least HAIRPIN_W_S long and
    HAIRPIN_H_S open, whose top and bottom edges are each straight (HAIRPIN_FIT_PX) and meet at one end (HAIRPIN_TIP x
    the opening): closed at the left = "Crescendo", at the right = "Decrescendo". Beams and staff lines do not open,
    ties and slurs curve, an accent is short. A hairpin-shaped component with no event under it is a [note] WARNING,
    as is a pair of lines that diverge but meet at neither end (_open_hairpin_parts)."""
    system = read.system
    s = system.s
    bottom = system.string_y[-1]
    y0, y1 = int(bottom + 1), min(mask.shape[0], int(bottom + layout.HAIRPIN_REACH_S * s) + 1)
    x0, x1 = max(0, system.x0), min(mask.shape[1], system.x1 + 1)
    band = mask[y0:y1, x0:x1].astype(np.uint8)
    n, labels, st, _ = cv2.connectedComponentsWithStats(band, connectivity=8)
    events = [e for bar in bars for e in bar.events]
    lines: list[tuple[int, int, float, float]] = []     # thin straight strokes: x from, x to, y at each end
    for k in range(1, n):
        lx, ly, lw, lh = (int(v) for v in st[k, :4])
        if lw >= layout.HAIRPIN_W_S * s and ly > 0:
            ends = _thin_line(labels[ly:ly + lh, lx:lx + lw] == k, s)
            if ends is not None:
                lines.append((lx, lx + lw, ly + ends[0], ly + ends[1]))
        if lw < layout.HAIRPIN_W_S * s or not layout.HAIRPIN_H_S[0] * s <= lh <= layout.HAIRPIN_H_S[1] * s:
            continue
        kind = _hairpin_kind(labels[ly:ly + lh, lx:lx + lw] == k)
        if kind is None:
            continue
        a, b = lx + x0, lx + lw + x0
        under = [e for e in events if a - layout.HAIRPIN_PAD_S * s <= e.x <= b + layout.HAIRPIN_PAD_S * s]
        if not under:
            log.warning("%s: [note] %s hairpin with no note or rest over it; not converted", read.at((a + b) / 2),
                        kind.lower())
            continue
        for e in under:
            e.hairpin = kind
        log.info("%s: %s hairpin x=%d-%d over %d events", read.at((a + b) / 2), kind.lower(), a, b, len(under))
    _open_hairpin_parts(read, lines, x0)


def _open_hairpin_parts(read: SystemRead, lines: list[tuple[int, int, float, float]], x0: int) -> None:
    """cr-final m3: two thin straight lines over the same x range that diverge (the narrow end <= HAIRPIN_OPEN x the
    wide one, the wide end HAIRPIN_H_S open) but meet at neither end are the part of a hairpin continued from or
    onto another system: not converted (GP8 has one hairpin per beat run; which system it belongs to is not read),
    but a [note] WARNING so 'Notes to check' lists it instead of it being dropped silently."""
    s = read.system.s
    used: set[int] = set()
    for i, (a1, b1, l1, r1) in enumerate(lines):
        for j in range(i + 1, len(lines)):
            a2, b2, l2, r2 = lines[j]
            a, b = max(a1, a2), min(b1, b2)
            if i in used or j in used or b - a < 0.9 * min(b1 - a1, b2 - a2):
                continue
            at_a = abs((l2 + (r2 - l2) * (a - a2) / (b2 - a2)) - (l1 + (r1 - l1) * (a - a1) / (b1 - a1)))
            at_b = abs((l2 + (r2 - l2) * (b - a2) / (b2 - a2)) - (l1 + (r1 - l1) * (b - a1) / (b1 - a1)))
            narrow, wide = min(at_a, at_b), max(at_a, at_b)
            if (layout.HAIRPIN_TIP * wide < narrow <= layout.HAIRPIN_OPEN * wide
                    and layout.HAIRPIN_H_S[0] * s <= wide <= layout.HAIRPIN_H_S[1] * s):
                used |= {i, j}
                log.warning("%s: [note] hairpin part open at both ends x=%d-%d (continued from or onto another "
                            "system?); not converted", read.at(x0 + (a + b) / 2), x0 + a, x0 + b)


def _thin_line(blob: np.ndarray, s: float) -> tuple[float, float] | None:
    """(y at the left end, y at the right end) of a component that is one thin straight stroke (every column inked,
    at most HAIRPIN_LINE_S thick, its centre within HAIRPIN_FIT_PX of a fitted line), else None."""
    h, w = blob.shape
    cols = [np.flatnonzero(blob[:, c]) for c in range(w)]
    if any(c.size == 0 for c in cols) or max(c[-1] - c[0] + 1 for c in cols) > layout.HAIRPIN_LINE_S * s:
        return None
    xs = np.arange(w, dtype=float)
    mid = np.array([(c[0] + c[-1]) / 2 for c in cols])
    coef = np.polyfit(xs, mid, 1)
    if np.sqrt(np.mean((mid - np.polyval(coef, xs)) ** 2)) > layout.HAIRPIN_FIT_PX:
        return None
    return float(np.polyval(coef, 0)), float(np.polyval(coef, w - 1))


def _hairpin_kind(blob: np.ndarray) -> str | None:
    """'Crescendo' / 'Decrescendo' for a hairpin-shaped component (read_hairpins), else None."""
    h, w = blob.shape
    cols = [np.flatnonzero(blob[:, c]) for c in range(w)]
    xs = np.array([c for c in range(w) if cols[c].size])
    if xs.size < 0.9 * w:
        return None
    tops = np.array([cols[c][0] for c in xs], float)
    bots = np.array([cols[c][-1] for c in xs], float)
    for edge in (tops, bots):
        fit = np.polyval(np.polyfit(xs, edge, 1), xs)
        if np.sqrt(np.mean((edge - fit) ** 2)) > layout.HAIRPIN_FIT_PX:
            return None
    e = max(1, int(0.05 * w))
    left, right = float(np.mean(bots[:e] - tops[:e])), float(np.mean(bots[-e:] - tops[-e:]))
    if left <= layout.HAIRPIN_TIP * right:
        return "Crescendo"
    if right <= layout.HAIRPIN_TIP * left:
        return "Decrescendo"
    return None


def read_slides(read: SystemRead, bars: list[RawBar], mask: np.ndarray) -> None:
    """WP8: an unexplained mark (recognize, pieces within MARK_MERGE_S merged) that is a slide into the note right of
    it sets that note's RawNote.slide and is no longer unexplained: one straight stroke (SLIDE_FIT_S) SLIDE_LEN_S long
    at SLIDE_ANGLE to the lines, with a note within SLIDE_X_S right of it on the string nearest its centre and none
    just left of it on that string. Rising to the right = slide in from below (Flags 16, chauchau), falling = from
    above (32). A stroke between two notes (a slide from one to the other) is left unexplained, as are all others;
    each decision is logged at DEBUG."""
    system = read.system
    s = system.s
    ys = system.string_y
    gap = layout.MARK_MERGE_S * s
    for bar in bars:
        groups: list[list[tuple[float, float, int, int]]] = []
        for m in sorted((m for m in read.marks if m[0] in bar.unexplained), key=lambda m: m[0]):
            if groups and m[0] - m[2] / 2 - max(g[0] + g[2] / 2 for g in groups[-1]) <= gap:
                groups[-1].append(m)
            else:
                groups.append([m])
        for group in groups:
            x0 = int(min(m[0] - m[2] / 2 for m in group)) - 1
            x1 = int(np.ceil(max(m[0] + m[2] / 2 for m in group))) + 2
            y0 = int(min(m[1] - m[3] / 2 for m in group)) - 1
            y1 = int(np.ceil(max(m[1] + m[3] / 2 for m in group))) + 2
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            flags, why = _slide_flags(mask, x0, y0, x1, y1, ys, s)
            if not flags:
                log.debug("%s: mark %d-%d is no slide (%s)", read.at(cx), x0, x1, why)
                continue
            line = int(np.argmin([abs(cy - y) for y in ys]))
            string = len(ys) - 1 - line                 # GP numbering: the top line is string 5
            on = [(e, n) for e in bar.events if e.kind == "notes" for n in e.notes if n.string == string]
            right = [(e, n) for e, n in on if 0 < e.x - cx <= layout.SLIDE_X_S * s]
            left = [(e, n) for e, n in on if 0 < cx - e.x <= layout.SLIDE_X_S * s]
            if not right or left:
                log.debug("%s: slide-shaped mark %d-%d %s; left unexplained", read.at(cx), x0, x1,
                          "between two notes" if right else "with no note right of it")
                continue
            event, note = min(right, key=lambda en: en[0].x)
            note.slide = flags
            bar.unexplained = [x for x in bar.unexplained if not x0 <= x <= x1]
            log.info("%s: slide into fret %d on string %d (flags %d)", read.at(cx), note.fret, string, flags)


def read_graces(read: SystemRead, bars: list[RawBar], mask: np.ndarray) -> None:
    """ADR 0008: an unexplained mark (unmerged: the arc end beside it would join it) that is a small fret - GRACE_H_S
    tall, a digit wide, centred on a line, between two notes events on that string with no event between them, read
    as a confident digit with the staff lines removed - becomes RawEvent.grace of the event right of it. It is a
    candidate only and stays in `unexplained`: pipeline._settle_graces takes it out once an H/P arc confirms it
    (annotations.read_hopos), else drops the candidate. Each decision is logged at DEBUG."""
    system = read.system
    s = system.s
    ys = system.string_y
    pad = int(layout.LINE_REMOVE_S * s) + 2      # room for a whole line run, so _without_lines sees it as a line
    for bar in bars:
        events = sorted(bar.events, key=lambda e: e.x)
        for cx, cy, w, h in read.marks:
            if cx not in bar.unexplained:
                continue
            if not (layout.GRACE_H_S[0] * s <= h <= layout.GRACE_H_S[1] * s and w <= layout.DIGIT_MAX_W_S * s):
                continue
            line = int(np.argmin([abs(cy - y) for y in ys]))
            if abs(cy - ys[line]) > layout.LINE_DIST_S * s:
                continue
            string = len(ys) - 1 - line                 # GP numbering: the top line is string 5
            left = [e for e in events if e.x < cx]
            right = [e for e in events if e.x > cx]
            if not (left and right and all(e.kind == "notes" and any(n.string == string for n in e.notes)
                                           for e in (left[-1], right[0]))):
                log.debug("%s: small mark at x=%.0f has no note on its string right before and after it",
                          read.at(cx, line), cx)
                continue
            event = right[0]
            x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
            a, b = max(0, x0 - pad), max(0, y0 - 1)
            clean = _without_lines(mask[b:y0 + h + 1, a:x0 + w + pad], s)[y0 - b:y0 - b + h, x0 - a:x0 - a + w]
            m = glyphs.match(clean.astype(np.uint8), "fret")
            if event.grace is not None or not (m.confident and m.label in DIGIT_LABELS):
                log.debug("%s: small mark at x=%.0f is no grace fret (read '%s' %.2f%s)", read.at(cx, line), cx,
                          m.label, m.score, ", its note has one" if event.grace is not None else "")
                continue
            event.grace = RawNote(string, int(m.label), False, False, m)
            event.grace_x = cx
            log.debug("%s: grace fret %s on string %d before x=%.0f (candidate)", read.at(cx, line), m.label,
                      6 - string, event.x)


def _slide_flags(mask: np.ndarray, x0: int, y0: int, x1: int, y1: int, ys: list[float], s: float) -> tuple[int, str]:
    """(16 rising / 32 falling, "") for one straight slide stroke in the box (string-line rows left out), else
    (0, reason)."""
    crop = mask[max(0, y0):y1, max(0, x0):x1]
    pts = np.argwhere(crop)
    if len(pts) < 5:
        return 0, "too little ink"
    rows = pts[:, 0] + max(0, y0)
    pts = pts[np.array([all(abs(r - y) > 1.5 for y in ys) for r in rows])].astype(float)
    if len(pts) < 5:
        return 0, "only line ink"
    centre = pts.mean(axis=0)
    _, sv, vt = np.linalg.svd(pts - centre, full_matrices=False)
    dy, dx = vt[0]
    along = (pts - centre) @ vt[0]
    length = float(along.max() - along.min())
    rms = float(sv[1] / np.sqrt(len(pts)))
    angle = float(np.degrees(np.arctan2(abs(dy), abs(dx))))
    if not layout.SLIDE_LEN_S[0] * s <= length <= layout.SLIDE_LEN_S[1] * s:
        return 0, f"length {length / s:.2f} s"
    if not layout.SLIDE_ANGLE[0] <= angle <= layout.SLIDE_ANGLE[1]:
        return 0, f"angle {angle:.0f}"
    if rms > layout.SLIDE_FIT_S * s:
        return 0, f"not straight (rms {rms / s:.2f} s)"
    return (16 if dy * dx < 0 else 32), ""      # image y grows downward: rising to the right = dy and dx of opposite sign


DOT_FACTOR = {0: 1.0, 1: 1.5, 2: 1.75}
SIXTEENTHS = {4: 4, 8: 2, 16: 1, 32: 0.5}     # stem value -> 16ths


def long_note_duration(ringed: bool, stem: str | None, beams: int, dots: int, alone: bool, bar_len: float,
                       others: float | None, rings_in_video: bool) -> tuple[float, list[str]]:
    """Duration in 16ths of an event by the ring + stem table (architecture §4.4 "Long notes: ring + stem").

    Args:
        ringed: The event's notes are drawn inside a ring (RawEvent.ringed; a ringed chord is one event).
        stem: "none" (no stem where the video draws stems), "short" (detached short stem, no beam/flag), "full"
            (long stem), or None when there is no readable stem evidence (no TAB-style stems on this page).
        beams: Beams/flags on a full stem.
        dots: Augmentation dots.
        alone: The event is the only event (note or rest) of its bar.
        bar_len: Length of the bar in 16ths (16 in 4/4, 12 in 3/4).
        others: Sum of the bar's other events in 16ths, None if not known yet.
        rings_in_video: The video draws rings somewhere (then a missing ring on a long note is worth a WARNING).

    Returns:
        (duration in 16ths, [rhythm] WARNING texts without the location, which the caller adds).

    Rules: ringed or not, no stem -> fills the bar ("fills" = bar_len: whole in 4/4, dotted half in 3/4, the latter
    an inference); short stem -> half, dotted half with a dot. Ringed + full stem -> the reading (ring: fills the bar
    if alone, else half; stem: its beams) that completes the bar; if neither or both do, the stem, with a WARNING
    naming both. No stem evidence -> bar population: alone fills the bar, else half. With stem evidence the population
    is only a cross-check: one WARNING on a mismatch, the stem reading stays. Not ringed + full stem -> the stem.
    """
    factor = DOT_FACTOR.get(dots, 1.0)
    half = 8 * factor
    if stem is None:
        return (bar_len if alone else half), []
    if stem == "full":
        stem_reading = SIXTEENTHS.get(4 * 2 ** beams, 0.5) * factor
        if not ringed:
            return stem_reading, []
        ring_reading = bar_len if alone else half
        fits = [r for r in (ring_reading, stem_reading) if others is not None and others + r == bar_len]
        chosen = fits[0] if len(fits) == 1 else stem_reading
        return chosen, [f"[rhythm] ringed note with a full stem: ring reads {ring_reading:g}, stem reads "
                        f"{stem_reading:g} 16ths; {chosen:g} used"]
    warnings = []
    reading = bar_len if stem == "none" else half
    if alone != (stem == "none"):
        warnings.append(f"[rhythm] {'no stem' if stem == 'none' else 'short stem'} reads {reading:g} 16ths, but the "
                        f"note {'is not' if stem == 'none' else 'is'} alone in its bar; stem reading kept")
    if not ringed and rings_in_video:
        warnings.append(f"[rhythm] long note without a ring ({'no stem' if stem == 'none' else 'short stem'}) in a "
                        f"video that draws rings; read as {reading:g} 16ths")
    return reading, warnings


LENGTH_VALUE = {24: (1, 1), 16: (1, 0), 14: (2, 2), 12: (2, 1), 8: (2, 0), 7: (4, 2), 6: (4, 1), 4: (4, 0),
                3: (8, 1), 2: (8, 0), 1.5: (16, 1), 1: (16, 0), 0.5: (32, 0)}     # 16ths -> (note value, dots)


@dataclass
class EventMark:
    """Rhythm reading of one event (becomes its recognize.RhythmMark in mark_bars)."""
    value: int | None                # 1, 2, 4, 8, 16, 32; None = unreadable
    dots: int = 0
    rest: bool = False
    warnings: list[str] = field(default_factory=list)   # [rhythm] texts without the location
    confidence: float = 1.0          # the stem's / rest's measured confidence
    fixed: bool = False              # from long_note_duration (ring / long-note rules)


def event_marks(bars: list, marks: Marks, s: float, bar_len: float | list[float],
                rings_in_video: bool) -> list[list[EventMark]]:
    """Assign one system's stems and rests to its events by x and read each event's value (ADR 0004 §1, §4.4).

    Args:
        bars: The system's bars; each has `.events` with `.x`, `.kind` ("notes" | "rest" | "slash" | "tie") and
            `.ringed`.
        marks: read_marks of the system.
        s: Line spacing.
        bar_len: Bar length in 16ths (16 in 4/4, 12 in 3/4), or one per bar (each bar's own meter).
        rings_in_video: The video draws rings somewhere (long_note_duration).

    Returns:
        Per bar, per event, its EventMark. A rest event takes the nearest typed rest within STEM_EVENT_DX_S; another
        event the nearest stem. One stem serves one event: an event whose nearest stem is nearer to another event is
        unreadable (WARNING), and a second stem within reach is named in a WARNING. An unringed event with a full stem
        takes the stem's value (none for >= 4 beams/flags: WARNING); ringed events and events with a short or no stem
        go through long_note_duration (fixed); an unringed event without TAB-style stems on the page is unreadable.
    """
    reach = layout.STEM_EVENT_DX_S * s
    owner: dict[int, object] = {}                # id(stem) -> the event nearest to it
    for e in (e for bar in bars for e in bar.events if e.kind != "rest"):
        stem = _nearest(marks.stems, e.x, reach)
        if stem is not None and (id(stem) not in owner or abs(e.x - stem.x) < abs(owner[id(stem)].x - stem.x)):
            owner[id(stem)] = e
    out = []
    lengths = bar_len if isinstance(bar_len, list) else [bar_len] * len(bars)
    for bar, bar_len in zip(bars, lengths):
        found = [_nearest(marks.rests if e.kind == "rest" else marks.stems, e.x, reach) for e in bar.events]
        plain = [_plain(e.kind, item, bar_len) for e, item in zip(bar.events, found)]
        row = []
        for k, (e, item) in enumerate(zip(bar.events, found)):
            if e.kind == "rest":
                row.append(EventMark(item.value, item.dots, True, [item.doubt] if item.doubt else [], item.confidence)
                           if item is not None else EventMark(None, 0, True, confidence=0.0))
                continue
            if item is not None and owner.get(id(item)) is not e:
                text = (f"[rhythm] the stem at x={item.x:.0f} belongs to the event at x={owner[id(item)].x:.0f}; "
                        "value unreadable")
                row.append(EventMark(None, warnings=[text], confidence=0.0))
                continue
            warnings = []
            second = [st for st in marks.stems if st is not item and abs(st.x - e.x) <= reach
                      and owner.get(id(st)) in (None, e)]
            if item is not None and second:
                warnings.append(f"[rhythm] stems at x={item.x:.0f} and x={second[0].x:.0f} are both within reach; "
                                f"the nearer (x={item.x:.0f}) is used")
            stem = "none" if item is None else "short" if item.short else "full"
            if marks.side is None:
                stem = None
            if stem == "full" and not e.ringed:
                if item.value is None:
                    warnings.append(f"[rhythm] stem with {item.beams} beams/flags; value unreadable")
                row.append(EventMark(item.value, item.dots, False, warnings,
                                     item.confidence if item.value is not None else 0.0))
                continue
            if stem is None and not e.ringed:
                row.append(EventMark(None, warnings=warnings, confidence=0.0))
                continue
            rest_of_bar = plain[:k] + plain[k + 1:]
            others = None if any(p is None for p in rest_of_bar) else float(sum(rest_of_bar))
            length, more = long_note_duration(e.ringed, stem, item.beams if item else 0, item.dots if item else 0,
                                              len(bar.events) == 1, bar_len, others, rings_in_video)
            warnings += more
            value, dots = LENGTH_VALUE.get(length, (None, 0))
            if value is None:
                warnings.append(f"[rhythm] long note reads {length:g} 16ths, which is no single note value")
            if stem == "none" and len(bar.events) > 1 and not e.ringed:
                # no stem = fills the bar, yet the bar holds other events: a contradiction (marlboro: a lost stem or
                # flag), a low-confidence mark the resolver may correct (lead, F-P24c); its WARNING stays. A ringed
                # note keeps its fixed long-note value (the ring is its own evidence)
                row.append(EventMark(value, dots, False, warnings, layout.CONTRADICTED_CONFIDENCE, False))
                continue
            row.append(EventMark(value, dots, False, warnings, item.confidence if item else 1.0, value is not None))
        out.append(row)
    return out


def _nearest(items: list[Stem] | list[Rest], x: float, reach: float) -> Stem | Rest | None:
    near = [it for it in items if abs(it.x - x) <= reach]
    return min(near, key=lambda it: abs(it.x - x)) if near else None


def _plain(kind: str, item: Stem | Rest | None, bar_len: float) -> float | None:
    """16ths of an event read from its stem or rest alone (no ring); None = not known without the bar context."""
    if item is None or item.value is None:
        return None
    if kind == "rest" and item.value == 1:
        return bar_len
    return 16 / item.value * DOT_FACTOR.get(item.dots, 1.0)


def _fret_above(frets: list[FretGlyph], stem: Stem, reach: float, s: float) -> bool:
    """A note glyph within reach of the stem's x and within HEAD_GAP_S of its top: the stem is that note's (cr-frets
    W2: parentheses or a ring around the digit can read as a muted X)."""
    for g in frets:
        if g.match is None or g.match.label not in NOTE_LABELS:
            continue
        gap = max(g.y - stem.top, stem.top - (g.y + g.h), 0)
        if g.x - reach <= stem.x <= g.x + g.w + reach and gap <= layout.HEAD_GAP_S * s:
            return True
    return False


def mark_bars(read: SystemRead, bars: list[RawBar], marks: Marks, bar_len: float | list[float],
              rings_in_video: bool) -> None:
    """Add the stem-defined events of one system to its bars and set every event's RhythmMark (WP5a, §4.3, §4.4).

    A stem with a slash or muted-X head becomes a "slash" event, a stem without a head a "tie" (stem only) event,
    unless a note event stands at its x (then it is that note's stem) or a fret glyph sits on its top (WARNING, no
    event); every typed rest becomes a "rest" event. Unexplained marks within MARK_EVENT_CLEAR_S of an added event (up
    to MARK_SLASH_REACH_S right of a slash, to a rest's dot) are dropped from its bar (recognize.warn_marks reports the
    rest). [rhythm] WARNINGs carry the event's location (whether a bar's marks fill the meter is rhythm.py's).

    Args:
        read: The system's first-pass read (fret glyphs, location of messages).
        bars: The system's finalized bars; their event lists are extended in place, kept in x order.
        marks: read_marks of the system.
        bar_len: Bar length in 16ths, or one per bar.
        rings_in_video: The video draws rings somewhere.
    """
    s = read.system.s
    reach = layout.STEM_EVENT_DX_S * s
    notes_x = [e.x for bar in bars for e in bar.events if e.kind == "notes"]
    added = []
    for x0, y1, x1, _ in marks.hollow:
        # a hollow head on a stem (its lower-left corner) is a half strum, without one a whole (ADR 0004 §4)
        stem = next((st for st in marks.stems
                     if abs(st.x - x0) <= reach and abs(st.top - y1) <= layout.HEAD_GAP_S * s), None)
        if stem is not None:
            stem.short, stem.head, stem.value = True, "slash", 2
            continue
        x = (x0 + x1) / 2
        # one event per head: not where a note, a stem-made slash or an earlier hollow head already stands
        taken = notes_x + [st.x for st in marks.stems if st.head in ("slash", "muted")] + [e.x for e, _ in added]
        if not any(abs(other - x) <= reach for other in taken):
            added.append((RawEvent(x, "slash", [], extent=(x0, x1)), x1 + layout.MARK_EVENT_CLEAR_S * s))
    for stem in marks.stems:
        if any(abs(x - stem.x) <= reach for x in notes_x):
            continue
        if stem.head == "note" or _fret_above(read.glyphs, stem, reach, s):
            log.warning("%s: [note] stem with a note head but no fret read there; not converted", read.at(stem.x))
            continue
        right = layout.MARK_SLASH_REACH_S if stem.head in ("slash", "muted") else layout.MARK_EVENT_CLEAR_S
        added.append((RawEvent(stem.x, "tie" if stem.head == "none" else "slash", [], muted=stem.head == "muted"),
                      stem.x + right * s))
    for r in marks.rests:
        dot = (layout.REST_DOT_DX_S[1] + layout.REST_DOT_SIZE_S[1]) * s if r.dots else 0.0
        added.append((RawEvent(r.x, "rest", []), max(r.x + layout.MARK_EVENT_CLEAR_S * s, r.box[2] + dot)))
    for e, hi in added:
        bar = next((b for b in bars if b.x0 <= e.x < b.x1), None)
        if bar is None:
            log.warning("%s: [note] %s event outside every bar; not converted", read.at(e.x), e.kind)
            continue
        bar.events = sorted(bar.events + [e], key=lambda ev: ev.x)
        # the slash, X or rest glyph (and a rest's dot) is that event, not a mark; a slash rises up-right from its stem
        lo = e.x - layout.MARK_EVENT_CLEAR_S * s
        bar.unexplained = [x for x in bar.unexplained if not lo <= x <= hi]
    for bar, row in zip(bars, event_marks(bars, marks, s, bar_len, rings_in_video)):
        for e, m in zip(bar.events, row):
            e.mark = RhythmMark(m.value, m.dots, None, m.rest, m.confidence, m.fixed)
            for text in m.warnings:
                log.warning("%s: %s", read.at(e.x), text)
