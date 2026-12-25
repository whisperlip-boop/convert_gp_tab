"""Fret-level comparison of recognised bars with a fixture page (tests/fixtures/<video>.json, architecture §9).

Used by tests/test_frets.py and tools/check_video.py --fixtures. Frets, strings and bar membership; the printed rhythm
of every event (`expected_rhythm`, `got_rhythm`, `compare_rhythm`: rest, slash and stem-only tie events and the
durations of "tab_stems" events, WP5a).
A recognised bar with span m (hidden barline, architecture §4.2) stands for m printed bars; their notes are compared
as one bar (the rhythm places the hidden barline, WP5b).
"""
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gp8tab import recognize  # noqa: E402

LOCATION = re.compile(r"(?:page|view) (\d+) @ [^,]*, string (\d+), x=(\d+)")


def expected(page: dict) -> list[tuple[int, tuple[str, ...], bool, bool, bool]]:
    """(bar index, 6 fret tokens high e -> low E, marked uncertain, harmonic, ringed) of the fixture's note events in
    reading order. A "harmonic" event is compared without parentheses on either side: whether its "(n)" is a tie is
    §4.6's decision (same fret as the earlier note), not the reader's (architecture §9). "ringed" must match exactly."""
    return [(k, tuple(t.strip("()") for t in e["frets"]) if e.get("harmonic") else tuple(e["frets"]),
             bool(e.get("uncertain")), bool(e.get("harmonic")), bool(e.get("ringed")))
            for k, bar in enumerate(page["bars"]) for e in bar["events"] if e.get("kind") == "notes"]


def printed_bars(bars: list[recognize.RawBar], spans: list[int] | None = None) -> list[tuple[float, float]]:
    """(x0, x1) of every printed bar; a spanned recognised bar repeats its range for each printed bar it holds."""
    out = []
    for bar, m in zip(bars, spans or [1] * len(bars)):
        out += [(bar.x0, bar.x1)] * m
    return out


def got(bars: list[recognize.RawBar], spans: list[int] | None = None) -> list[tuple[int, tuple[str, ...], bool]]:
    """(printed bar index, 6 fret tokens, ringed) of the recognised note events in reading order. Events of a spanned bar
    (hidden barline) get the bar's first printed index: where the hidden barline falls is decided by the rhythm
    (WP5b), so membership is compared per recognised bar (`collapse`)."""
    first, k = [], 0
    for m in spans or [1] * len(bars):
        first.append(k)
        k += m
    out = []
    for bar, start in zip(bars, first):
        for e in bar.events:
            if e.kind != "notes":
                continue
            tokens = ["-"] * 6
            for n in e.notes:
                mark = "X" if n.dead else str(n.fret)
                tokens[5 - n.string] = f"({mark})" if n.tie_dest else mark
            out.append((start, tuple(tokens), e.ringed))
    return out


def collapse(exp: list, spans: list[int]) -> list:
    """`expected(page)` with the printed bars of each spanned recognised bar numbered by its first printed bar."""
    first, k = {}, 0
    for m in spans:
        for j in range(m):
            first[k + j] = k
        k += m
    return [(first.get(b, b), *rest) for b, *rest in exp]


def spans_of(bars: list[recognize.RawBar], systems: list) -> list[int]:
    """Span of each recognised bar from its system (restored narrow segments count 1)."""
    out = []
    for bar in bars:
        sy = systems[bar.system]
        if bar.span is not None:                    # as resolved by the rhythm (a wide bar may be one bar, WP5b)
            out.append(bar.span)
        else:
            out.append(sy.span[sy.bars.index((bar.x0, bar.x1))] if (bar.x0, bar.x1) in sy.bars else 1)
    return out


def warned(messages: list[str], page: int | None = None) -> list[tuple[int, float]]:
    """(string number, x) of every located message (recognize.where format), optionally of one 0-based page."""
    out = []
    for text in messages:
        for m in LOCATION.finditer(text):
            if page is None or int(m.group(1)) == page + 1:
                out.append((int(m.group(2)), float(m.group(3))))
    return out


def compare(exp: list, rec: list, ranges: list[tuple[float, float]], where: str,
            located: list[tuple[int, float]], n_bars: int | None = None) -> list[str]:
    """Note-level differences, bar membership included. Exact match is required for every note event; an event the
    fixture marks uncertain is excluded from the exact match (architecture §9) but any difference there must carry
    a WARNING naming that string at an x inside its bar (located, never only bar-level; lead F2).

    Args:
        exp: `expected(page)`.
        rec: `got(bars, spans)`.
        ranges: `printed_bars(bars, spans)`.
        where: Prefix of each problem line.
        located: `warned(...)` of the page.
        n_bars: The fixture page's bar count; any other number of recognised (printed) bars is a difference.

    Returns:
        One line per difference; empty if the page matches.
    """
    exp = [(*e, False) if len(e) == 4 else e for e in exp]           # (bar, tokens, uncertain, harmonic, ringed)
    rec = [(*r, False) if len(r) == 2 else r for r in rec]           # (bar, tokens, ringed)
    problems = []
    expected_bars = max((k for k, *_ in exp), default=-1) + 1 if n_bars is None else n_bars
    if len(ranges) < expected_bars or (n_bars is not None and len(ranges) != n_bars):
        problems.append(f"{where}: {len(ranges)} bars recognised, the fixture page has {expected_bars}")
    harmonic = {i for i, e in enumerate(exp) if e[3]}
    a = [f"{k}|{' '.join(t)}|{'R' if r else ''}" for k, t, _, _, r in exp]
    b = [f"{k}|{' '.join(t)}|{'R' if r else ''}" for k, t, r in rec]
    # a recognised event aligned with a harmonic one loses its parentheses before the comparison
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for d in range(min(i2 - i1, j2 - j1)):
            if i1 + d in harmonic:
                k, t, r = rec[j1 + d]
                rec = rec[:j1 + d] + [(k, tuple(x.strip("()") for x in t), r)] + rec[j1 + d + 1:]
    b = [f"{k}|{' '.join(t)}|{'R' if r else ''}" for k, t, r in rec]
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for d in range(max(i2 - i1, j2 - j1)):
            bar_e, e, unsure, _, ring_e = exp[i1 + d] if i1 + d < i2 else (None, ("-",) * 6, False, False, False)
            bar_g, g, ring_g = rec[j1 + d] if j1 + d < j2 else (None, ("-",) * 6, False)
            bar = bar_e if bar_e is not None else bar_g
            if bar_e is not None and bar_g is not None and e == g and ring_e != ring_g:
                problems.append(f"{where} bar {bar}: note event {' '.join(e)} ringed {ring_g}, expected {ring_e}")
            if not unsure and bar_e is not None and bar_g is not None and bar_e != bar_g and e == g:
                problems.append(f"{where}: note event {' '.join(e)} in bar {bar_g}, expected bar {bar_e}")
            for k in range(6):
                if e[k] == g[k]:
                    continue
                text = f"{where} bar {bar} string {k + 1}: got {g[k]}, expected {e[k]}"
                if not unsure:
                    problems.append(text)
                elif not (bar is not None and bar < len(ranges) and any(
                        line == k + 1 and ranges[bar][0] <= x < ranges[bar][1] for line, x in located)):
                    problems.append(text + " (fixture-uncertain event, no located WARNING)")
    return problems


DOT_FACTOR = {0: 1.0, 1: 1.5, 2: 1.75}


def expected_rhythm(page: dict, spans: list[int] | None = None) -> list[tuple]:
    """(bar index, kind, duration in 16ths, muted, scored) of every fixture event in reading order. Only events with
    a read rhythm (rhythm_src "tab_stems", or "std_staff" since WP5c; a duration, the event not uncertain) are scored;
    the others take part in the alignment."""
    out = [(k, e["kind"], e.get("dur"), bool(e.get("muted")),
            e.get("rhythm_src") in ("tab_stems", "std_staff") and e.get("dur") is not None and "uncertain" not in e)
           for k, bar in enumerate(page["bars"]) for e in bar["events"]]
    return collapse(out, spans) if spans else out


def got_rhythm(bars: list[recognize.RawBar], bar_len: float, spans: list[int] | None = None) -> list[tuple]:
    """(printed bar index, kind, duration in 16ths or None, muted) of every recognised event; a whole note (value 1)
    fills the bar (bar_len)."""
    first, k = [], 0
    for m in spans or [1] * len(bars):
        first.append(k)
        k += m
    out = []
    for bar, start in zip(bars, first):
        for e in bar.events:
            mark = e.mark
            if e.length is not None:
                dur = e.length                      # resolved by rhythm.to_bars (WP5b)
            elif mark is None or mark.value is None:
                dur = None
            else:
                dur = (bar_len if mark.value == 1 else 16 / mark.value) * DOT_FACTOR.get(mark.dots, 1.0)
            out.append((start, e.kind, dur, e.muted))
    return out


def compare_rhythm(exp: list[tuple], rec: list[tuple], where: str) -> list[str]:
    """Rhythm differences: rest, slash and tie events missing or extra (note events are `compare`'s), and on aligned
    scored events a different duration or muted flag.

    Returns:
        One line per difference; empty if the page matches.
    """
    a = [f"{b}|{kind}" for b, kind, *_ in exp]
    b = [f"{b}|{kind}" for b, kind, *_ in rec]
    problems = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for (bar, kind, dur, muted, scored), (_, _, got, got_muted) in zip(exp[i1:i2], rec[j1:j2]):
                if scored and (got != dur or got_muted != muted):
                    problems.append(f"{where} bar {bar}: {kind} event lasts {_fmt(got, got_muted)}, expected "
                                    f"{_fmt(dur, muted)}")
            continue
        # an unscored fixture event read as another kind in its place is part of its doubt (e.g. a tie stem with a
        # slash-shaped head), not a missing and an extra event
        n = min(i2 - i1, j2 - j1)
        pairs = [d for d in range(n) if not exp[i1 + d][4]]
        lost = [e for d, e in enumerate(exp[i1:i2]) if d not in pairs]
        added = [r for d, r in enumerate(rec[j1:j2]) if d not in pairs]
        problems += [f"{where} bar {bar}: {kind} event missing" for bar, kind, *_ in lost if kind != "notes"]
        problems += [f"{where} bar {bar}: extra {kind} event" for bar, kind, *_ in added if kind != "notes"]
    return problems


def compare_strokes(page: dict, bars: list[recognize.RawBar], where: str) -> list[str]:
    """Pick-stroke differences (lead, F-P24e/g): on events aligned by bar and kind, the fixture's stroke ("down",
    "up" or None = no mark) against the recognised one. Missing or extra events are compare_rhythm's."""
    exp = [(k, e["kind"], e.get("stroke")) for k, bar in enumerate(page["bars"]) for e in bar["events"]]
    rec = [(k, e.kind, e.stroke) for k, bar in enumerate(bars) for e in bar.events]
    a = [f"{b}|{kind}" for b, kind, _ in exp]
    b = [f"{b}|{kind}" for b, kind, _ in rec]
    problems = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op != "equal":
            continue
        for (bar, kind, want), (_, _, got) in zip(exp[i1:i2], rec[j1:j2]):
            if want != got:
                problems.append(f"{where} bar {bar}: {kind} event stroke {got}, expected {want}")
    return problems


def _fmt(dur: float | None, muted: bool) -> str:
    return ("unread" if dur is None else f"{dur:g} 16ths") + (" (muted)" if muted else "")
