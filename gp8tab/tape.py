"""Tape videos (ADR 0007 §3-4): the bars of overlapping views placed on tape coordinates and written once.

Each view is recognised like a Phase 1 page; `video.scan` gives every view its tape offset (Page.offset, working px).
Only complete bars (both bounds are barlines, not line ends: RawBar.edge) are emitted, in tape order. A bar whose
two boundaries match the last emitted bar's (within TAPE_DUP_S) is the same bar seen in another view: the two
readings are compared and the better one is kept. A bar spanning a bar line that another view shows is a bar line
missed in its view: the view with the bar line wins for that span when its bars cover it.
"""
import logging
from dataclasses import dataclass

from . import layout, recognize, rhythm

log = logging.getLogger(__name__)


@dataclass
class Placed:
    """An emitted bar: its view (video.Page), its RawBar and its span on the tape (working px)."""
    page: object
    bar: recognize.RawBar
    x0: float
    x1: float


def merge(raw_pages: list[tuple[object, list[recognize.RawBar]]], scale: float = 1.0,
          meter: tuple[int, int] = (4, 4)) -> list[Placed]:
    """The complete bars of all views in tape order, each once (ADR 0007 §3).

    Args:
        raw_pages: (view, its RawBars) in time order; views carry `offset`, `index`, `t0` and `systems`.
        scale: The video's working scale (locations).
        meter: The meter read for the tape (time signature), the yardstick of differing readings.

    Returns:
        The emitted bars in tape order. A gap wider than the barline group before a bar + TAPE_DUP_S gets a [page]
        WARNING; two readings of one bar that differ get one located [note] WARNING; a bar line seen in one view
        only gets one [page] WARNING.
    """
    complete: list[Placed] = []
    edges = 0
    multi = []
    for page, bars in raw_pages:
        if any(b.system for b in bars):
            multi.append(page.index + 1)
        for bar in bars:
            if bar.system:
                continue
            if bar.edge:
                edges += 1
                continue
            complete.append(Placed(page, bar, page.offset + bar.x0, page.offset + bar.x1))
    if multi:
        log.warning("[page] tape views with more than one system (views %s): only the first system is read",
                    ", ".join(map(str, multi)))
    complete = _without_missed_barlines(complete, scale)
    complete.sort(key=lambda p: (p.x0, p.page.index))
    out: list[Placed] = []
    seen = 0
    for p in complete:
        tol = layout.TAPE_DUP_S * p.page.systems[0].s
        if out and p.x0 < out[-1].x1 - tol:
            seen += 1
            if abs(p.x0 - out[-1].x0) <= tol and abs(p.x1 - out[-1].x1) <= tol:     # both boundaries: the same bar
                out[-1] = _cross_check(out[-1], p, scale, meter)
            continue                    # else a bar line seen in one view only, warned by _without_missed_barlines
        if out and p.x0 - out[-1].x1 > _group_width(p) + tol:
            last = out[-1]
            log.warning("%s: [page] bar missing between views %d and %d (tape gap of %.1f staff spaces after the bar "
                        "ending at view %d x=%.0f)", _at(p.page, p.bar, scale), last.page.index + 1,
                        p.page.index + 1, (p.x0 - last.x1) / p.page.systems[0].s, last.page.index + 1,
                        last.bar.x1)
        out.append(p)
    log.info("Tape: %d bars written from %d views; %d complete bars seen twice (cross-checked), %d edge segments "
             "(partial bars at the view edges) not written", len(out), len(raw_pages), seen, edges)
    return out


def _without_missed_barlines(complete: list[Placed], scale: float) -> list[Placed]:
    """cr-p2 M4: a bar with a bar line of another view inside it (beyond TAPE_DUP_S of its ends) read two bars as one.
    When the other views' complete bars cover its whole span, they replace it; else it stays. One [page] WARNING
    each, naming the bar line and both views."""
    out = []
    dropped: set[int] = set()
    for w in complete:
        if id(w) in dropped:
            continue
        tol = layout.TAPE_DUP_S * w.page.systems[0].s
        others = [p for p in complete if p.page is not w.page]
        inside = sorted({x for p in others for x in (p.x0, p.x1) if w.x0 + tol < x < w.x1 - tol})
        if not inside:
            out.append(w)
            continue
        cover = sorted((p for p in others if p.x0 >= w.x0 - tol and p.x1 <= w.x1 + tol), key=lambda p: p.x0)
        reach = w.x0
        for p in cover:
            if p.x0 <= reach + _group_width(p) + tol:
                reach = max(reach, p.x1)
        seer = next(p for p in others if any(abs(x - inside[0]) < 1 for x in (p.x0, p.x1)))
        covered = reach >= w.x1 - tol
        log.warning("%s: [page] bar line at tape x=%.0f seen in view %d, not in view %d; %s", _at(w.page, w.bar, scale),
                    inside[0], seer.page.index + 1, w.page.index + 1,
                    f"view {seer.page.index + 1}'s bars are written there" if covered else
                    "no view shows both bars complete: written as one bar")
        if not covered:
            out.append(w)
            # its parts read in other views are that bar again, not bars of their own
            dropped |= {id(p) for p in others if p.x0 >= w.x0 - tol and p.x1 <= w.x1 + tol}
            out = [p for p in out if id(p) not in dropped]
    return out


def _group_width(p: Placed) -> float:
    """Width of the barline group that ends where the bar starts (in its own view)."""
    return next((b - a for a, b in p.page.systems[0].barlines if b == p.bar.x0), 0.0)


def _at(page, bar: recognize.RawBar, scale: float) -> str:
    return recognize.where(page.index, page.t0, bar.x0, None, scale, bar.system)


def _reading(bar: recognize.RawBar) -> list[tuple]:
    """What two readings of one bar must share: per event its kind, notes (dead, tie), muted flag, pick stroke and
    rhythm mark."""
    out = []
    for e in bar.events:
        mark = (e.mark.value, e.mark.dots, e.mark.rest) if e.mark is not None else None
        out.append((e.kind, sorted((n.string, n.fret, n.dead, n.tie_dest) for n in e.notes), e.muted, mark,
                    e.stroke))
    return out


def _uncertain(bar: recognize.RawBar) -> int:
    return sum(1 for e in bar.events for n in e.notes
               if isinstance(n, recognize.RawNote) and (n.uncertain or not n.match.confident))


def _fits(bar: recognize.RawBar, meter: tuple[int, int]) -> bool:
    """The bar's printed marks sum to the meter without edits."""
    length = rhythm.bar_length(meter)
    lengths = [rhythm.mark_length(e.mark, length) for e in bar.events]
    return bool(lengths) and None not in lengths and sum(lengths) == length


def _describe(bar: recognize.RawBar) -> str:
    """Compact reading for the log: events left to right, notes as string:fret (string 1 = high e)."""
    parts = []
    for kind, notes, muted, mark, stroke in _reading(bar):
        head = "+".join(f"{6 - s}:{'X' if dead else fret}{'(tie)' if tie else ''}" for s, fret, dead, tie in notes)
        head = head or kind
        if mark is not None and mark[0] is not None:
            head += f"/{mark[0]}" + "." * mark[1]
        parts.append(head + (" muted" if muted else "") + (f" {stroke}" if stroke else ""))
    return " ".join(parts) or "empty"


def _cross_check(kept: Placed, other: Placed, scale: float, meter: tuple[int, int]) -> Placed:
    """ADR 0007 §4: the two readings of a bar complete in two views must agree; otherwise one located [note] WARNING
    naming both, and the better reading is written: the one whose marks sum to the meter without edits, then the one
    with more notes and events, then fewer uncertain notes, then the earlier view (lead, qa-glyph bar 58)."""
    if _reading(kept.bar) == _reading(other.bar):
        # ADR 0008: a grace is not part of the reading; the view that confirmed more graces is written
        graces = [sum(e.grace is not None for e in p.bar.events) for p in (kept, other)]
        return other if graces[1] > graces[0] else kept

    def rank(p: Placed) -> tuple:
        notes = sum(len(e.notes) + (e.grace is not None) for e in p.bar.events)    # a confirmed grace is a note
        return (_fits(p.bar, meter), notes + len(p.bar.events), -_uncertain(p.bar), -p.page.index)

    best = max((kept, other), key=rank)
    log.warning("%s: [note] bar read differently in view %d (%s; %d uncertain) and view %d (%s; %d uncertain); "
                "view %d's reading is written", _at(best.page, best.bar, scale), kept.page.index + 1,
                _describe(kept.bar), _uncertain(kept.bar), other.page.index + 1, _describe(other.bar),
                _uncertain(other.bar), best.page.index + 1)
    return best
