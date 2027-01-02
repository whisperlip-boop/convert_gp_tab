"""RawBar -> model.Bar: per-bar rhythm resolution from the printed marks (ADR 0004 §3, architecture §4.4).

Durations are resolved in 32nds (a printed 32nd is written as a 32nd). Each bar is resolved against its meter:
printed values first (fixed ring / long-note values are never changed, confident values are never edited),
low-confidence or missing values by the solver with the video's spacing as the judge, and spacing alone where a bar
has no usable marks. Every bar sums to its meter (or to its own plain meter when confident marks exceed it); frets
never depend on the rhythm result. At most one [rhythm] WARNING per final bar.
"""
import itertools
import logging
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from . import layout
from .model import Bar, Beat, Note
from .recognize import RawBar, RawEvent, RhythmMark

log = logging.getLogger(__name__)

# length in 32nds -> (note value, dots); greedy splitting uses the largest that fits
LENGTHS = {32: (1, 0), 28: (2, 2), 24: (2, 1), 16: (2, 0), 14: (4, 2), 12: (4, 1), 8: (4, 0), 7: (8, 2), 6: (8, 1),
           4: (8, 0), 3: (16, 1), 2: (16, 0), 1: (32, 0)}
FILL = (2, 4, 6, 8, 12, 14, 16, 24, 28, 32)      # lengths (32nds) the solver may give an unmarked event: 16ths and up
DOT_FACTOR = {0: 1.0, 1: 1.5, 2: 1.75}
METERS = {32: (4, 4), 24: (3, 4), 16: (2, 4), 48: (6, 4)}            # voted bar sum (32nds) -> meter (ADR 0004 §2)
PLAIN = {16: (2, 4), 24: (3, 4), 32: (4, 4), 40: (5, 4), 48: (6, 4)}  # a bar's own sum (32nds) -> its time signature
NAMES = {1: "32nd", 2: "16th", 3: "dotted 16th", 4: "8th", 6: "dotted 8th", 7: "double-dotted 8th", 8: "quarter",
         12: "dotted quarter", 14: "double-dotted quarter", 16: "half", 24: "dotted half", 28: "double-dotted half",
         32: "whole"}


def bar_length(meter: tuple[int, int]) -> int:
    """32nds in one bar of the meter."""
    return meter[0] * 32 // meter[1]


def staff_marked(raw: RawBar) -> bool:
    """The bar's durations come from the standard staff (WP5c): its only outcomes are an exact sum (source 'staff') or
    the spacing path - never a solver edit nor a meter change (cr-wp5c M2); its other events count in the sum."""
    return any(e.mark is not None and e.mark.staff for e in raw.events)


def mark_length(mark: RhythmMark | None, bar_len: float) -> float | None:
    """32nds of a printed mark (an undotted whole note or rest fills the bar; a dotted whole is 48, a 12/8 bar);
    None if unreadable."""
    if mark is None or mark.value is None:
        return None
    if mark.value == 1 and not mark.dots:
        return bar_len
    return 32 / mark.value * DOT_FACTOR.get(mark.dots, 1.0)


def vote_meter(raw_bars: list[RawBar]) -> tuple[int, int]:
    """The meter before any time-signature glyph (ADR 0004 §2): voted_meter, else 4/4 with a WARNING."""
    voted = voted_meter(raw_bars)
    if voted is None:
        warn_no_vote(raw_bars)
    return voted or (4, 4)


def warn_no_vote(raw_bars: list[RawBar]) -> None:
    log.warning("[rhythm] No meter could be voted from the marks (%d fully marked bars); 4/4 assumed",
                len(_vote_sums(raw_bars)))


def voted_meter(raw_bars: list[RawBar]) -> tuple[int, int] | None:
    """The mode of the bar sums of fully marked bars if >= METER_MIN_BARS bars and >= METER_AGREE of them agree on a
    known meter, else None. Bars holding a bar-filling (whole) or fixed ring/long-note value fit every meter and do
    not vote (cr-rhythm M2)."""
    sums = _vote_sums(raw_bars)
    if sums:
        total, count = Counter(sums).most_common(1)[0]
        if len(sums) >= layout.METER_MIN_BARS and count >= layout.METER_AGREE * len(sums) and total in METERS:
            log.info("Meter %d/%d by vote over %d fully marked bars (%d agree)", *METERS[total], len(sums), count)
            return METERS[total]
    return None


def _vote_sums(raw_bars: list[RawBar]) -> list[int]:
    sums = []
    for raw in raw_bars:
        marks = [e.mark for e in raw.events]
        if not marks or any(m is None or m.value is None or m.value == 1 or m.fixed for m in marks):
            continue
        sums.append(round(sum(mark_length(m, 32) for m in marks)))
    return sums


def _summing(raw_bars: list[RawBar], meter: tuple[int, int]) -> list[tuple[RawBar, list[float]]]:
    bar_len = bar_length(meter)
    out = []
    for raw in raw_bars:
        lengths = [mark_length(e.mark, bar_len) for e in raw.events]
        if len(lengths) >= 2 and None not in lengths and abs(sum(lengths) - bar_len) < 1e-6:
            out.append((raw, lengths))
    return out


def spacing_unit(raw_bars: list[RawBar], meter: tuple[int, int] = (4, 4)) -> float | None:
    """The video's spacing unit u: median px per 16th over bars whose marks sum to the meter, or None when the
    spacing is not linear (fewer than SPACING_LINEAR of those bars within SPACING_TOL of u) or there are none."""
    units = [unit * 2 for raw, lengths in _summing(raw_bars, meter)
             if (unit := _unit([e.x for e in raw.events], lengths)) is not None]
    if not units:
        return None
    u = statistics.median(units)
    near = sum(abs(v / u - 1) <= layout.SPACING_TOL for v in units)
    return u if near >= layout.SPACING_LINEAR * len(units) else None


def spacing_pads(raw_bars: list[RawBar], u: float | None,
                 meter: tuple[int, int] = (4, 4)) -> tuple[float, float] | None:
    """(lead, tail) px of the summing bars: bar start to the first event, and the last event's room past its value to
    the bar end (medians); None without a unit. They let the spacing judge the first and the last event too."""
    if u is None:
        return None
    rows = [(raw.events[0].x - raw.x0, raw.x1 - raw.events[-1].x - u / 2 * lengths[-1])
            for raw, lengths in _summing(raw_bars, meter)]
    if not rows:
        return None
    return statistics.median(r[0] for r in rows), statistics.median(r[1] for r in rows)


def fill_slashes(raw_bars: list[RawBar], where: Callable[[RawBar, float], str],
                 last: list | None = None) -> dict[str, int]:
    """Decision D2 (architecture §4.3), in play order: a strum slash copies the frets of the latest sounding chord
    column (the most recent event with a note that is not dead; ties cleared, dead strings stay dead); a muted slash
    writes those strings dead; a stem-only tie repeats the previous event's frets as tie destinations. With nothing
    before it, the event becomes a rest with a WARNING.

    Args:
        last: The chord sounding before the first bar (a repeated page's later play: its own last chord).

    Returns:
        Counts of filled slashes, muted slashes, ties and of those turned into rests.
    """
    counts = {"slash": 0, "muted": 0, "tie": 0, "rest": 0}
    last = list(last or [])
    for raw in raw_bars:
        for e in raw.events:
            if e.kind == "notes":
                if any(not n.dead for n in e.notes):       # an all-X mute column is no chord to copy
                    last = e.notes
                continue
            if e.kind not in ("slash", "tie"):
                continue
            if not last:
                log.warning("%s: [note] %s with no chord before it; written as a rest", where(raw, e.x),
                            "stem-only tie" if e.kind == "tie" else "strum slash")
                e.kind, counts["rest"] = "rest", counts["rest"] + 1
                continue
            if e.kind == "tie":
                e.notes = [Note(n.string, n.fret, dead=n.dead, tie_dest=True) for n in last]
                counts["tie"] += 1
            else:
                e.notes = [Note(n.string, n.fret, dead=e.muted or n.dead) for n in last]
                counts["muted" if e.muted else "slash"] += 1
                if not e.muted:
                    last = e.notes
    return counts


def last_chord(raw_bars: list[RawBar]) -> list:
    """The chord sounding after the bars (fill_slashes' rule: the latest event with a sounding note, a filled strum
    slash included)."""
    last: list = []
    for raw in raw_bars:
        for e in raw.events:
            if e.kind in ("notes", "slash") and not e.muted and any(not n.dead for n in e.notes):
                last = e.notes
    return last


@dataclass
class _Plan:
    lengths: list[int]                   # 32nds per event
    source: str                          # "marks" | "solved" | "spacing" | "empty"
    message: str | None = None           # the bar's one [rhythm] WARNING text (without the location)
    rest_at: int | None = None           # rest after event i; -1 at the bar end, -2 before the first event
    rest_len: int = 0
    meter: tuple[int, int] | None = None  # the bar's own time signature (marks over the meter, spacing mode)
    merged: dict[int, int] | None = None  # event index -> index of the event it is played with (overflow only)


def spacing_grid(raw_bars: list[RawBar]) -> float | None:
    """The video's column grid for spacing mode (ADR 0004 §3d): the smallest recurring gap between consecutive event
    columns (a gap shared by >= GRID_MIN_SHARE of the gaps within SPACING_TOL), taken as one 16th; None without gaps."""
    gaps = sorted(b.x - a.x for raw in raw_bars for a, b in zip(raw.events, raw.events[1:]) if b.x > a.x)
    for v in gaps:
        near = [g for g in gaps if abs(g - v) <= layout.SPACING_TOL * v]
        if len(near) >= max(3, layout.GRID_MIN_SHARE * len(gaps)):
            return statistics.median(near)
    return None


COMPOUND = ((12, 8), (6, 4))      # the two meters of a 24-step (16ths) bar


def to_bars(raw: RawBar, meter: tuple[int, int], u: float | None, bar_no: int, at: str, span: int = 1,
            cuts: list[float] | None = None, pads: tuple[float, float] | None = None, grid: float | None = None,
            note: str = "", free_meter: bool | None = None, neighbour: tuple[int, int] | None = None,
            held: bool = False) -> list[Bar]:
    """Resolve one recognised bar into model bars (ADR 0004 §3).

    Args:
        raw: The recognised bar; its events carry RhythmMarks (None values where unreadable); every event's resolved
            `length` (16ths) is set.
        meter: Time signature of the bar(s).
        u: The video's spacing unit (px per 16th), None if its spacing is not linear.
        bar_no: Number of the first final bar (WARNINGs name the final bar).
        at: Location "page p @ mm:ss" of the bar.
        span: Bars the staff geometry suggests this recognised bar stands for (§4.2): used only when its marks sum
            to span x meter; marks summing to one meter make it one (wide) bar.
        cuts: x of the fret columns hiding its inner bar lines (System.span_cuts), where a split by position cuts.
        pads: `spacing_pads` of the video.
        grid: Spacing mode's column grid (px per 16th): `u`, else `spacing_grid`.
        note: Text appended to the bar's one [rhythm] message (a part of a bar split by position).
        free_meter: Spacing mode may estimate the bar's meter even when its columns fit the given meter (a video
            without rhythm marks, interstellar); default: when there is no spacing unit `u`.
        neighbour: Meter of the previous bar of the same page, when spacing mode estimated it (12/8 vs 6/4 tie-break).
        held: `meter` is a time signature read at this or an earlier bar. Marked bars: their marks decide; another
            plain meter is used instead, with "meter change without a time signature?" in the bar's one WARNING.
            Spacing-mode bars of a video without marks (lead ruling F-72a): the meter holds and the grid step takes
            the plain note value that fills it; only columns that fit no plain step take their own meter, with
            "meter change without a time signature?" in the bar's one WARNING.

    Returns:
        The final bars, each summing to its own meter.
    """
    bar_len = bar_length(meter)
    where = f"Bar {bar_no} ({at})"
    if span > 1:
        lengths = [mark_length(e.mark, bar_len) for e in raw.events]
        if raw.events and None not in lengths and sum(lengths) == bar_len:
            log.info("%s: wide bar, one measure (marks sum to one %d/%d bar)", where, *meter)
            span = 1
    free = u is None if free_meter is None else free_meter
    # 12/8 vs 6/4 undecided by pulse, accents and pattern: a held time signature, else the bar before on the page
    prefer = (meter, " (time signature read earlier)") if held and meter in COMPOUND else \
        (neighbour, " (as the bar before)") if neighbour in COMPOUND else None
    plan = _resolve(raw, bar_len, bar_len * span, u, pads, span, grid if grid is not None else u, free, prefer,
                    meter if held else None)
    if held and span == 1 and plan.meter and plan.meter != meter and plan.source != "marks":
        note = "; ".join(t for t in (f"meter change to {plan.meter[0]}/{plan.meter[1]} without a time signature? "
                                     f"({meter[0]}/{meter[1]} read earlier)", note) if t)
    raw.span = span
    if span > 1 and (plan.source not in ("marks", "solved") or plan.rest_at is not None or plan.meter):
        return _split_by_position(raw, meter, u, bar_no, at, span, cuts, pads, grid, free, held)
    unread = ", ".join(f"{x:.0f}" for x in raw.unexplained) if plan.source == "empty" and raw.unexplained else ""
    text = "; ".join(t for t in (plan.message, f"bar empty but holds unread marks at x={unread}; written as a "
                                 f"whole-bar rest" if unread else "", note) if t)
    if text:
        log.warning("[rhythm] %s: %s", where, text)
    elif plan.source == "empty":
        log.info("%s: bar empty: whole-bar rest", where)
    if plan.source == "marks" and staff_marked(raw):
        plan.source = "staff"           # durations read from the standard staff (WP5c), not estimated
    return _beats(raw, plan, plan.meter or meter, span, where)


def _resolve(raw: RawBar, bar_len: int, total: int, u: float | None, pads: tuple[float, float] | None,
             span: int, grid: float | None, free: bool = True,
             prefer: tuple[tuple[int, int], str] | None = None, held: tuple[int, int] | None = None) -> _Plan:
    events = raw.events
    if not events:
        return _Plan([], "empty")
    xs = [e.x for e in events]
    lengths = [mark_length(e.mark, bar_len) for e in events]
    lengths = [v if v is not None and v == int(v) else None for v in lengths]      # a dotted 32nd: not a 32nd length
    known = [v for v in lengths if v is not None]
    if not known:
        return _spacing(raw, total, grid, free, "no readable marks; durations estimated from spacing",
                        prefer, held)
    if staff_marked(raw) and (len(known) < len(lengths) or sum(known) != total):
        # standard-staff durations (WP5c) are the shortest head per column: a rest or a missed head in another voice
        # makes them sum wrong; that is a misreading, never a meter change - the bar is resolved by spacing
        return _spacing(raw, total, grid, free, f"durations from the standard staff sum to {sum(known) / 2:g}/16, "
                        f"not {total / 2:g}/16; durations estimated from spacing", prefer, held)
    unit = u / 2 if u is not None else None                                        # px per 32nd
    tail = (raw.x1 - pads[1]) if pads else None
    if len(known) == len(lengths):
        printed = [int(v) for v in known]
        s = sum(printed)
        if s == total:
            return _Plan(printed, "marks")
        if held is not None and span == 1 and s > total and s in PLAIN and all(e.mark.confidence >= 1.0
                                                                                for e in events):
            # lead ruling F-P24a: under a read time signature, confident marks summing to MORE than it in another
            # plain meter make one irregular bar with its own length (a shortfall keeps the rest rule below); the
            # held meter is the pipeline's (3 such bars in a row change it)
            own = PLAIN[s]
            return _Plan(printed, "marks", f"marks sum to {s}/32 != {total}/32: irregular bar written as "
                         f"{own[0]}/{own[1]} ({held[0]}/{held[1]} held)", meter=own)
        if unit is not None:
            limit = _cost(xs, printed, unit, tail) + layout.SPACING_TOL * unit * 2 * len(xs)
            edited = _edits(events, printed, total, xs, unit, tail, limit)
            if edited is not None:
                new, text = edited
                return _Plan(new, "solved", f"marks sum to {s / 2:g}/16 of {total / 2:g}/16; {text}")
        kept = "printed values kept (tuplets are not read)"
        if s < total:
            missing = total - s
            at, place = _rest_place(raw, xs, printed, unit, pads)
            return _Plan(printed, "solved", f"marks sum to {s / 2:g}/16 of {total / 2:g}/16; {missing / 2:g}/16 rest "
                         f"inserted {place}; {kept}", at, missing)
        if span == 1 and s in PLAIN:
            own = PLAIN[s]
            return _Plan(printed, "marks", f"marks sum to {s}/32 \u2260 {total}/32 (meter change or misread); bar "
                         f"written as {own[0]}/{own[1]}; {kept}", meter=own)
        return _spacing(raw, total, grid, free, f"marks sum to {s / 2:g}/16, more than {total / 2:g}/16; durations "
                                                f"estimated from spacing", prefer)
    unknown = [i for i, v in enumerate(lengths) if v is None]
    if len(unknown) <= layout.MAX_UNMARKED:
        rest = total - sum(known)
        best: list[tuple[float, tuple[int, ...]]] = []
        for combo in itertools.product(FILL, repeat=len(unknown)):
            if sum(combo) != rest:
                continue
            trial = list(lengths)
            for i, v in zip(unknown, combo):
                trial[i] = v
            best.append((_cost(xs, trial, unit, tail), combo))
        if best:
            best.sort()
            cost, combo = best[0]
            tie = len(best) > 1 and abs(best[1][0] - cost) < 1e-6
            filled = list(lengths)
            for i, v in zip(unknown, combo):
                filled[i] = v
            names = ", ".join(f"x={xs[i]:.0f} {NAMES.get(v, f'{v / 2:g}/16')}" for i, v in zip(unknown, combo))
            return _Plan([int(v) for v in filled], "solved",
                         f"{len(unknown)} unreadable mark(s) filled from the bar sum: {names}"
                         + ("; another reading fits the spacing equally" if tie else ""))
    return _spacing(raw, total, grid, free, f"{len(unknown)} unreadable mark(s); durations estimated from spacing",
                    prefer)


def _rest_place(raw: RawBar, xs: list[float], lengths: list[int], unit: float | None,
                pads: tuple[float, float] | None) -> tuple[int, str]:
    """Lead (M7): the shortfall rest goes where the spacing has the most room beyond the printed values: before the
    first event (a pickup), after an event, or at the bar end (ties and no unit: the bar end)."""
    if unit is None:
        return -1, "at the bar end"
    lead, tail = pads if pads else (0.0, 0.0)
    room = [(raw.x1 - tail - xs[-1] - unit * lengths[-1], 2, -1)]
    room += [(xs[i + 1] - xs[i] - unit * lengths[i], 1, i) for i in range(len(xs) - 1)]
    room.append((xs[0] - raw.x0 - lead, 0, -2))
    best = max(room, key=lambda r: (round(r[0], 6), r[1]))
    if best[2] == -1:
        return -1, "at the bar end"
    if best[2] == -2:
        return -2, f"before the first event x={xs[0]:.0f}"
    return best[2], f"after x={xs[best[2]]:.0f}"


def _edits(events: list[RawEvent], lengths: list[int], total: int, xs: list[float], unit: float,
           tail: float | None, limit: float) -> tuple[list[int], str] | None:
    """ADR 0004 §3c with the lead's limits: up to MAX_EDITS single-step edits (beam/stem class +-1 = x2 or /2, dot
    toggle) on low-confidence, non-fixed marks only (a confident value is never edited: tuplets are not read), that
    reach the bar sum and fit the spacing no worse than the printed values (within the tolerance in `limit`)."""
    def steps(i: int) -> list[tuple[int, str]]:
        v, out = lengths[i], []
        dots = events[i].mark.dots
        for new in (v * 2, v / 2, v * 1.5 if dots == 0 else v / 1.5):
            if new == int(new) and 1 <= new <= total and int(new) in LENGTHS:
                out.append((int(new), f"x={xs[i]:.0f} {NAMES.get(v, v)} -> {NAMES.get(int(new), int(new))}"))
        return out

    pool = [i for i, e in enumerate(events)
            if e.mark is not None and not e.mark.fixed and e.mark.confidence < 1.0]
    found: list[tuple[float, list[int], list[str]]] = []
    for k in range(1, layout.MAX_EDITS + 1):
        for chosen in itertools.combinations(pool, k):
            for picks in itertools.product(*(steps(i) for i in chosen)):
                trial = list(lengths)
                for i, (v, _) in zip(chosen, picks):
                    trial[i] = v
                if sum(trial) == total and (cost := _cost(xs, trial, unit, tail)) <= limit:
                    found.append((cost, trial, [text for _, text in picks]))
        if found:
            found.sort(key=lambda f: f[0])
            return found[0][1], "edited " + ", ".join(found[0][2])
    return None


def _cost(xs: list[float], lengths: list, unit: float | None, tail: float | None) -> float:
    """Spacing cost sum |gap_i - unit * d_i| over consecutive events, plus the last event against the bar end (minus
    the video's tail pad) when known; 0 without a unit."""
    if unit is None:
        return 0.0
    cost = sum(abs(xs[i + 1] - xs[i] - unit * lengths[i]) for i in range(len(xs) - 1))
    if tail is not None:
        cost += abs(tail - xs[-1] - unit * lengths[-1])
    return cost


def _unit(xs: list[float], lengths: list) -> float | None:
    """Median px per 32nd of consecutive events with a length."""
    ratios = [(xs[i + 1] - xs[i]) / lengths[i] for i in range(len(xs) - 1) if lengths[i]]
    return statistics.median(ratios) if ratios else None


def _spacing(raw: RawBar, total: int, grid: float | None, free: bool, message: str,
             prefer: tuple[tuple[int, int], str] | None = None, held: tuple[int, int] | None = None) -> _Plan:
    """ADR 0004 §3d: every event is its own onset (distinct columns are never merged, order is kept) on the column
    grid (one step = one 16th, an assumption WP5c supersedes): each gap a whole number of steps, at least one. The bar
    keeps its meter (`total`) when the columns fit and the meter is not free (a video with rhythm marks); otherwise
    it takes the smallest plain meter that holds the columns (12 -> 3/4, 16 -> 4/4, 24 -> 12/8 or 6/4 by
    `_compound`) as its own time signature. When none holds them, the bar keeps its meter with durations
    scaled from the spacing (in 32nds) and a WARNING: a meter is never invented. Under a time signature read in a
    video without marks (`held`, lead ruling F-72a) the step's value is unknown: it is the plain value (16th, 8th,
    quarter; dotted ones in a compound meter) that leaves the least room after the last column, and the bar keeps
    the read meter; columns no plain step fits fall through to the rules above."""
    xs = [e.x for e in raw.events]
    if grid is None or grid <= 0:
        gaps = [b - a for a, b in zip(xs, xs[1:])] or [1.0]
        grid = statistics.median(gaps)
    steps = [max(1, round((b - a) / grid)) for a, b in zip(xs, xs[1:])]
    need = sum(steps) + 1
    if held is not None and free:
        compound = held[1] == 8 and held[0] % 3 == 0
        fits = [(total - v * need, v) for v in ((2, 3, 4, 6, 8, 12) if compound else (2, 4, 8)) if v * need <= total]
        if fits:
            v = min(fits)[1]
            return _Plan([v * k for k in steps] + [total - v * sum(steps)], "spacing",
                         f"{message}; grid step written as {NAMES.get(v, f'{v}/32')} in {held[0]}/{held[1]}")
    if not free and 2 * need <= total:
        return _Plan([2 * k for k in steps] + [total - 2 * sum(steps)], "spacing", message)
    fits = [n for n in (12, 16, 24) if n >= need]
    if not fits:
        return _scaled(raw.events, total, message + "; bar length could not be determined: durations scaled from "
                                                     "spacing")
    n16 = fits[0]
    why = ""
    own = {12: (3, 4), 16: (4, 4)}.get(n16)
    if own is None:
        own, why = _compound(steps, raw.events, prefer)
    lengths = [2 * k for k in steps] + [2 * (n16 - sum(steps))]
    return _Plan(lengths, "spacing", message + f"; meter estimated from spacing: {own[0]}/{own[1]}{why}", meter=own)


def _compound(steps: list[int], events: list[RawEvent],
              prefer: tuple[tuple[int, int], str] | None) -> tuple[tuple[int, int], str]:
    """A 24-step bar (16ths) is 12/8 when it groups in dotted quarters, 6/4 when in quarters: first by the onsets
    (all on a 6-step pulse but not on a 4-step one, or the reverse), then by its accents (the bass = lowest string,
    and columns after a gap LONG_GAP x the usual one; >= 3 of them; interstellar p13, p17), then by the period of its
    note pattern (the
    columns repeat every 3 or 6 vs every 4 or 8, >= GROUP_MATCH of them), then `prefer` (a time signature read
    earlier, else the previous spacing bar of the page); else 6/4, named in the WARNING."""
    onsets = [0] + list(itertools.accumulate(steps))
    on6, on4 = all(o % 6 == 0 for o in onsets), all(o % 4 == 0 for o in onsets)
    if on6 != on4:
        return ((12, 8), " (dotted-quarter pulse)") if on6 else ((6, 4), " (quarter pulse)")
    # accents mark the beat of an even run of 16ths: the bass (the bar's lowest string) and a column after a gap
    # clearly longer than the others (the engraver's space between beat groups)
    low = min((n.string for e in events for n in e.notes), default=None)
    xs = [e.x for e in events]
    gaps = [b - a for a, b in zip(xs, xs[1:])]
    usual = statistics.median(gaps) if gaps else 0.0
    accents = {o for o, e in zip(onsets, events) if any(n.string == low for n in e.notes)}
    accents |= {onsets[i + 1] for i, g in enumerate(gaps) if usual and g >= layout.LONG_GAP * usual}
    if len(accents) >= 3:
        a6, a4 = all(o % 6 == 0 for o in accents), all(o % 4 == 0 for o in accents)
        if a6 != a4:
            pulse = ((12, 8), " (accents on a dotted-quarter pulse)"), ((6, 4), " (accents on a quarter pulse)")
            return pulse[0] if a6 else pulse[1]
    seq = [frozenset((n.string, n.fret) for n in e.notes) for e in events]

    def repeats(p: int) -> bool:
        pairs = [(seq[i], seq[i + p]) for i in range(len(seq) - p)]
        return len(seq) >= 2 * p and sum(a == b for a, b in pairs) >= layout.GROUP_MATCH * len(pairs)
    three, two = any(repeats(p) for p in (3, 6)), any(repeats(p) for p in (4, 8))
    if three != two:
        return ((12, 8), " (pattern in threes)") if three else ((6, 4), " (pattern in twos)")
    if prefer is not None:
        return prefer
    return (6, 4), " (grouping undecided)"


def _scaled(events: list[RawEvent], total: int, message: str) -> _Plan:
    """Durations (32nds) proportional to the gaps (the last event gets the mean gap), each at least a 32nd, summing to
    the bar by largest remainder. A bar never comes out overfull: with more onsets than 32nds it takes the smallest
    plain meter that holds them (OVERFLOW_METERS); beyond all of them the excess onsets at the densest spot (smallest
    gaps) are played with the onset before them; a note on a string that onset already sounds cannot be written and
    is named in the WARNING."""
    xs = [e.x for e in events]
    meter, merged = None, {}
    if len(xs) > total:
        fits = [n for n in sorted(PLAIN) if n >= len(xs)]
        if fits:
            total, meter = fits[0], PLAIN[fits[0]]
            message += f"; {len(xs)} onsets need {meter[0]}/{meter[1]} at a 32nd each"
        else:
            total, meter = max(PLAIN), PLAIN[max(PLAIN)]
            keep = list(range(len(xs)))
            while len(keep) > total:                       # merge the smallest gap's later onset into the earlier
                k = min(range(1, len(keep)), key=lambda m: xs[keep[m]] - xs[keep[m - 1]])
                merged[keep[k]] = keep[k - 1]
                del keep[k]
            for i, lead in list(merged.items()):           # follow chains to the onset that stays
                while lead in merged:
                    lead = merged[lead]
                merged[i] = lead
            message += f"; {len(merged)} onsets played together with a neighbour (no room for them even in " \
                       f"{meter[0]}/{meter[1]})"
            sounding = {lead: {n.string for n in events[lead].notes} for lead in set(merged.values())}
            lost = []
            for k in sorted(merged):
                for n in events[k].notes:
                    if n.string in sounding[merged[k]]:
                        lost.append(f"string {6 - n.string} fret {'X' if n.dead else n.fret}")
                    sounding[merged[k]].add(n.string)
            if lost:
                message += f"; not written (string taken at that onset): {', '.join(lost)}"
            strokes = [f"x={events[k].x:.0f} '{events[k].stroke}'" for k in sorted(merged) if events[k].stroke]
            if strokes:
                message += f"; pick strokes not written (onset played with a neighbour): {', '.join(strokes)}"
    kept = [x for i, x in enumerate(xs) if i not in merged]
    gaps = [b - a for a, b in zip(kept, kept[1:])]
    gaps.append(statistics.mean(gaps) if gaps else 1.0)
    gaps = [max(g, 1e-6) for g in gaps]
    exact = [g / sum(gaps) * total for g in gaps]
    out = [max(1, int(v)) for v in exact]
    order = sorted(range(len(out)), key=lambda i: exact[i] - int(exact[i]), reverse=True)
    k = 0
    while sum(out) < total:
        out[order[k % len(out)]] += 1
        k += 1
    while sum(out) > total:
        out[max(range(len(out)), key=lambda i: out[i])] -= 1
    lengths, it = [], iter(out)
    for i in range(len(xs)):
        lengths.append(0 if i in merged else next(it))
    return _Plan(lengths, "spacing", message, meter=meter, merged=merged or None)


def _split_by_position(raw: RawBar, meter: tuple[int, int], u: float | None, bar_no: int, at: str, span: int,
                       cuts: list[float] | None, pads: tuple[float, float] | None,
                       grid: float | None, free: bool, held: bool = False) -> list[Bar]:
    """Architecture §4.4: a span bar whose marks do not sum to m x meter is cut at the hiding fret columns (the column
    opens the next bar; without System.span_cuts the >= SPAN_COLUMN_STRINGS column nearest each boundary within
    SPAN_COLUMN_TOL of a bar width, else the boundary itself), and each part resolved alone; the split is named in
    each part's one [rhythm] WARNING, addressed by its final bar number."""
    width = (raw.x1 - raw.x0) / span
    if not cuts or len(cuts) != span - 1:
        cuts = []
        for j in range(1, span):
            edge = raw.x0 + j * width
            columns = [e.x for e in raw.events if len(e.notes) >= layout.SPAN_COLUMN_STRINGS
                       and abs(e.x - edge) <= layout.SPAN_COLUMN_TOL * width]
            cuts.append(min(columns, key=lambda x: abs(x - edge)) if columns else edge)
    edges = [raw.x0] + list(cuts) + [raw.x1]
    out = []
    for j in range(span):
        a, b = edges[j], edges[j + 1]
        part = RawBar(raw.page, raw.system, raw.slot, a, b, [e for e in raw.events if a <= e.x < b],
                      [c for c in raw.chords if a <= c.x < b], [], raw.restored)
        out += to_bars(part, meter, u, bar_no + j, at, pads=pads, grid=grid,
                       note="hidden barline: bar split by position", free_meter=free, held=held)
    return out


def _beats(raw: RawBar, plan: _Plan, meter: tuple[int, int], span: int, where: str = "") -> list[Bar]:
    """Beats of the resolved bar, cut into `span` bars at the meter; a note crossing a cut is tied over."""
    bar_len = bar_length(meter)
    items: list[tuple[RawEvent | None, int]] = []
    merged = plan.merged or {}
    extra: dict[int, list] = {}                  # id(event) -> notes of the onsets played with it (overflow)
    for i, lead in merged.items():
        extra.setdefault(id(raw.events[lead]), []).extend(raw.events[i].notes)
    if plan.rest_at == -2:
        items.append((None, plan.rest_len))
    for i, (e, n) in enumerate(zip(raw.events, plan.lengths)):
        e.length = n / 2 if n % 2 else n // 2
        if i in merged:
            if e.grace is not None and e.grace.hopo_dest:
                log.warning("[note] %s: grace fret %d on string %d at x=%.0f dropped: its note is played with "
                            "another onset", where, e.grace.fret, 6 - e.grace.string, e.x)
            continue
        items.append((e, n))
        if plan.rest_at == i:
            items.append((None, plan.rest_len))
    if plan.rest_at == -1:
        items.append((None, plan.rest_len))
    if not items:
        items = [(None, bar_len * span)]
    bars: list[list[Beat]] = [[] for _ in range(span)]
    first_beat: dict[int, Beat] = {}
    onset = 0
    for e, n in items:
        sounding = (e.notes + extra.get(id(e), [])) if e is not None else []
        first: dict[int, object] = {}
        for x in sounding:                       # one note per string at an onset
            first.setdefault(x.string, x)
        notes = [Note(x.string, x.fret, dead=x.dead, tie_dest=x.tie_dest, ghost=x.ghost, hopo_origin=x.hopo_origin,
                      hopo_dest=x.hopo_dest, slide=x.slide) for x in first.values()]
        left, prev = n, None
        while left > 0:
            k = min(onset // bar_len, span - 1)
            room = (k + 1) * bar_len - onset if k < span - 1 else left
            part = min(left, room)
            if prev is not None and notes:
                for x in prev[-1].notes:
                    x.tie_origin = True
                notes = [Note(x.string, x.fret, dead=x.dead, tie_dest=True) for x in notes]
            beats = _split(notes, part)
            if e is not None and e.kind == "slash" and notes:   # every part of a strum slash stays a slash
                for b in beats:
                    b.slashed = True
            if e is not None and e.hairpin:         # GP8 marks every beat under a hairpin, tied parts too
                for b in beats:
                    b.hairpin = e.hairpin
            if e is not None and id(e) not in first_beat:
                first_beat[id(e)] = beats[0]
                beats[0].stroke = e.stroke
                beats[0].brush = e.brush
                beats[0].fermata = e.fermata
                if e.grace is not None and e.grace.hopo_dest:   # ADR 0008: a confirmed grace, before its note
                    g = e.grace
                    bars[k].append(Beat([Note(g.string, g.fret, hopo_origin=g.hopo_origin, hopo_dest=g.hopo_dest)],
                                        layout.GRACE_VALUE, grace=True))
            bars[k] += beats
            prev, onset, left = beats, onset + part, left - part
            notes = beats[-1].notes
    for c in raw.chords:
        heads = [e for e in raw.events if id(e) in first_beat]
        if not heads:
            target = bars[0][0]
        else:
            x = c.x if c.at is None else c.at
            target = first_beat[id(min(heads, key=lambda e: abs(e.x - x)))]
        if target.chord == c.text:
            continue                    # the same name read twice: the kept reading's flag stays (cr-wp7)
        if target.chord:
            log.warning("[text] %s: chords %s and %s on the same beat at x=%.0f%s; keeping %s", where, target.chord,
                        c.text, c.x, "" if heads else " (a bar without notes)", target.chord)
            continue
        target.chord = c.text
        target.chord_uncertain = c.uncertain
    return [Bar(beats, meter, plan.source) for beats in bars]


def _split(notes: list[Note], length: int) -> list[Beat]:
    """One beat if the length (32nds) is representable, else tied notes (or consecutive rests), largest first."""
    beats = []
    while length > 0:
        part = max(k for k in LENGTHS if k <= length)
        value, dots = LENGTHS[part]
        if beats and notes:
            for n in beats[-1].notes:
                n.tie_origin = True
            notes = [Note(n.string, n.fret, dead=n.dead, tie_dest=True) for n in notes]
        beats.append(Beat(notes, value, dots))
        length -= part
    return beats
