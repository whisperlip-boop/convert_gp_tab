"""Per-video report (docs/architecture.md §8.2).

    python tools/check_video.py <video> [--golden score.json] [--fixtures tests/fixtures/<v>.json]
                                [--pages-only [--turns turns.json [--allow-extra F ...]]] [--write-golden PREFIX]

Prints pages, bars, meter, tempo/capo, bars-sum-to-meter, fret range, chords and WARNING counts per module.
Exit 0 only if every bar sums to the meter and `--golden` / `--fixtures` (when given) match.
--fixtures (WP4): note events (frets, strings, dead, tie marks; not rhythm) of every fixture page, exact, in reading order;
the page is the scan page that holds the fixture's frame.
--pages-only (WP2): probe share, cuts, TAB pages and screens with times, pages >= LONG_PAGE x the median page duration
(possible missed cuts), decode time; with --turns, which listed page-turn frames are found within +-1 frame.
Exit 1 on a missed turn or on an extra cut not in --allow-extra (cuts checked on their frames, e.g. chauchau 5815).
"""
import json
import argparse
import collections
import logging
import sys
import time
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fixture_cmp  # noqa: E402
import score_json  # noqa: E402
from gp8tab import layout, pipeline, video  # noqa: E402
from gp8tab.model import Beat, Score  # noqa: E402

DOT_FACTOR = {0: Fraction(1), 1: Fraction(3, 2), 2: Fraction(7, 4)}
# WARNING texts (gp8tab.recognize / rhythm) that mark an uncertain note, or a fret mark not converted to a note
UNCERTAIN_NOTE = ("uncertain fret", "uncertain two-digit reading", "slash-like glyph", "read as uncertain")
DROPPED_MARK = ("unreadable fret mark dropped", "fret-shaped mark", "no free 16th left", "two marks on one string",
                "event outside every bar")
LONG_PAGE = 1.8


class _CountWarnings(logging.Handler):
    """Counts WARNING-and-above records per logger name."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.counts: collections.Counter[str] = collections.Counter()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.counts[record.name] += 1
        self.messages.append(record.getMessage())


def beat_length(beat: Beat) -> Fraction | None:
    """Length in whole notes; None for a dot count the report does not know (counts as off-meter)."""
    if beat.dots not in DOT_FACTOR:
        return None
    return Fraction(1, beat.value) * DOT_FACTOR[beat.dots]


def bars_off_meter(score: Score) -> list[int]:
    """1-based numbers of the bars whose beats do not sum to the meter."""
    off = []
    for i, bar in enumerate(score.bars, 1):
        lengths = [beat_length(b) for b in bar.beats if not b.grace]     # a grace beat takes no time (ADR 0008)
        if None in lengths or sum(lengths) != Fraction(*bar.time_sig):
            off.append(i)
    return off


def pages_dict(scan: video.VideoScan) -> list[dict]:
    return [{"index": p.index, "first_frame": p.first_frame, "last_frame": p.last_frame, "repeat": p.repeat}
            for p in scan.pages]


def geometry_dict(scan: video.VideoScan) -> list[dict]:
    out = []
    for p in scan.pages:
        if len(p.systems) == 1 and len(p.systems[0].bars) >= 2:
            sy = p.systems[0]                       # left, middle, outermost right (as the WP0 geometry golden)
            bar_x = [sy.bars[0][0], (sy.bars[0][1] + sy.bars[1][0]) / 2, sy.x1]
            out.append({"index": p.index, "string_y": [round(y, 1) for y in sy.string_y], "bar_x": bar_x})
        else:
            out.append({"index": p.index, "string_y": None, "bar_x": None})
    return out


def pages_report(path: Path, turns_path: Path | None, allowed: list[int], t0: float) -> int:
    """--pages-only: the page segmentation (WP2). Exit 1 on a refusal, a listed turn not found, or an extra cut
    not in `allowed`."""
    try:
        scan = video.scan(path, lambda f, m: None)
    except video.VideoError as e:
        print(f"Error: {e}  ({time.perf_counter() - t0:.1f} s)")
        return 1
    pr = scan.profile
    print(f"probe: TAB on {pr.tab_share:.0%} of the probe frames, polarity {pr.polarity}, s {pr.s:.2f}, "
          f"digit area {pr.glyph_area:.0f} px at 1/{pr.scale}, working scale k {pr.work_scale:.3f}")
    print(f"cuts ({len(scan.cuts)}): {' '.join(map(str, scan.cuts))}")
    print(f"pages: {len(scan.pages)}  screens: {len(scan.screens)}  slides: {scan.slides}  "
          f"decode {scan.decode_seconds:.1f} s ({1000 * scan.decode_seconds / max(1, pr.frames):.1f} ms/frame)  "
          f"total {time.perf_counter() - t0:.1f} s")
    for sc in scan.screens:
        print(f"  screen: frames {sc.first_frame}-{sc.last_frame} ({sc.first_frame / scan.fps:.2f}-"
              f"{(sc.last_frame + 1) / scan.fps:.2f} s)")
    durations = [p.t1 - p.t0 for p in scan.pages]
    median = sorted(durations[1:-1] or durations)[len(durations[1:-1] or durations) // 2]
    for p in scan.pages:
        long = "  LONG" if p.t1 - p.t0 >= LONG_PAGE * median else ""
        text = "" if p.text_change is None else f"  text changes @{p.text_change}"
        print(f"  page {p.index}: frames {p.first_frame}-{p.last_frame} ({p.t0:.2f}-{p.t1:.2f} s) x{p.repeat} "
              f"bars {[len(sy.bars) for sy in p.systems]}{long}{text}")
    print(f"median page {median:.2f} s; pages >= {LONG_PAGE}x: "
          f"{sum(p.t1 - p.t0 >= LONG_PAGE * median for p in scan.pages)}; "
          f"pages with in-page text change: {sum(p.text_change is not None for p in scan.pages)}")
    if turns_path is None:
        return 0
    turns = json.loads(turns_path.read_text(encoding="utf-8"))
    missed = [c for c in turns if not any(abs(c - x) <= 1 for x in scan.cuts)]
    extra = [x for x in scan.cuts if not any(abs(c - x) <= 1 for c in turns)]
    unexplained = [x for x in extra if not any(abs(a - x) <= 1 for a in allowed)]
    print(f"turns: {len(turns)} listed, {len(turns) - len(missed)} found +-1 frame; missed {missed}; extra cuts {extra}"
          f" (not allowed: {unexplained})")
    return 1 if missed or unexplained else 0


def fixtures_report(path: Path, raw_pages: list, messages: list[str]) -> int:
    """Compare the note events of every fixture page; print the differences. Returns the exit status (0 = match)."""
    fixture = json.loads(path.read_text(encoding="utf-8"))
    if "tape" in fixture:
        return _tape_fixtures_report(fixture, raw_pages, messages)
    status = 0
    for fp in fixture["pages"]:
        hit = [(page, bars) for page, bars in raw_pages if page.first_frame <= fp["frame"] <= page.last_frame]
        if not hit:
            print(f"fixtures t={fp['t']}: no recognised page holds frame {fp['frame']}")
            status = 1
            continue
        page, bars = hit[0]
        spans = fixture_cmp.spans_of(bars, page.systems)
        exp, got = fixture_cmp.collapse(fixture_cmp.expected(fp), spans), fixture_cmp.got(bars, spans)
        problems = fixture_cmp.compare(exp, got, fixture_cmp.printed_bars(bars, spans), f"t={fp['t']}",
                                       fixture_cmp.warned(messages, page.index), len(fp["bars"]))
        bar_len = 4 * layout.TIME_SIG[0]
        problems += fixture_cmp.compare_rhythm(fixture_cmp.expected_rhythm(fp, spans),
                                               fixture_cmp.got_rhythm(bars, bar_len, spans), f"t={fp['t']}")
        notes = sum(t != "-" for _, toks, unsure, *_ in exp if not unsure for t in toks)
        print(f"fixtures t={fp['t']} (page {page.index}): {notes} notes, "
              + ("exact" if not problems else f"{len(problems)} differences"))
        for line in problems[:20]:
            print("  " + line)
        status |= 1 if problems else 0
    print("fixtures: " + ("all pages exact" if status == 0 else "DIFFERENT"))
    return status


def _tape_fixtures_report(fixture: dict, raw_pages: list, messages: list[str]) -> int:
    """A tape video's fixture (ADR 0007): its pages are views, `bar_no` the tape bar number. Every fixture bar is
    compared with the bar written at that place of the tape (raw_pages: tape.merge's bars in tape order, from
    whichever view was written); the tape's bar count too. Located WARNINGs count from the views of those bars."""
    written = [(page, bar) for page, bars in raw_pages for bar in bars]
    status = 0
    if len(written) != fixture["tape"]["bars"]:
        print(f"fixtures: {len(written)} bars written, the tape has {fixture['tape']['bars']}")
        status = 1
    for fp in fixture["pages"]:
        numbers = [b["bar_no"] for b in fp["bars"]]
        if max(numbers) > len(written):
            print(f"fixtures view {fp['view']}: bars {numbers} not all written")
            status = 1
            continue
        hit = [written[n - 1] for n in numbers]
        bars = [bar for _, bar in hit]
        spans = [1] * len(bars)
        located = [loc for index in sorted({page.index for page, _ in hit})
                   for loc in fixture_cmp.warned(messages, index)]
        where = f"view {fp['view']}"
        problems = fixture_cmp.compare(fixture_cmp.expected(fp), fixture_cmp.got(bars, spans),
                                       fixture_cmp.printed_bars(bars, spans), where, located, len(fp["bars"]))
        problems += fixture_cmp.compare_rhythm(fixture_cmp.expected_rhythm(fp, spans),
                                               fixture_cmp.got_rhythm(bars, 4 * layout.TIME_SIG[0], spans), where)
        problems += fixture_cmp.compare_strokes(fp, bars, where)                  # the tape gate scores strokes
        print(f"fixtures {where} (bars {numbers[0]}-{numbers[-1]}, written from views "
              f"{sorted({page.index for page, _ in hit})}): " + ("exact" if not problems else
                                                                f"{len(problems)} differences"))
        for line in problems[:40]:
            print("  " + line)
        status |= 1 if problems else 0
    print("fixtures: " + ("all pages exact" if status == 0 else "DIFFERENT"))
    return status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Per-video check report")
    ap.add_argument("video", type=Path)
    ap.add_argument("--golden", type=Path, help="score JSON to compare with")
    ap.add_argument("--fixtures", type=Path, help="fixture JSON (tests/fixtures/<v>.json): note events must match")
    ap.add_argument("--pages-only", action="store_true", help="scan only: list the pages, no recognition")
    ap.add_argument("--turns", type=Path, help="with --pages-only: JSON list of expected page-turn frames")
    ap.add_argument("--allow-extra", type=int, nargs="*", default=[], metavar="FRAME",
                    help="with --turns: extra cut frames already checked on their frames (+-1)")
    ap.add_argument("--write-golden", type=Path, metavar="PREFIX",
                    help="write PREFIX.json, PREFIX_pages.json and PREFIX_geometry.json")
    args = ap.parse_args(argv)

    sys.stdout.reconfigure(errors="backslashreplace")
    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)        # INFO progress lines would bury the report
    logging.getLogger().addHandler(console)
    warnings = _CountWarnings()
    logging.getLogger("gp8tab").addHandler(warnings)
    logging.getLogger("gp8tab").setLevel(logging.INFO)

    t0 = time.perf_counter()
    if args.pages_only:
        return pages_report(args.video, args.turns, args.allow_extra, t0)
    try:
        raw_pages: list = []
        score, result = pipeline.build_score(args.video, lambda f, m: None, raw_out=raw_pages)
        scan = result.scan
    except pipeline.ConversionError as e:
        print(f"Error: {e}")
        return 1
    total = time.perf_counter() - t0

    frets = [n.fret for bar in score.bars for b in bar.beats for n in b.notes if not n.dead]
    chords = sorted({b.chord for bar in score.bars for b in bar.beats if b.chord})
    off = bars_off_meter(score)
    print(f"pages: {len(scan.pages)}  bars: {len(score.bars)}")
    print(f"meter: {score.time_sig[0]}/{score.time_sig[1]} in every bar (current engine: fixed)")
    print(f"tempo: {result.tempo.value:g} ({result.tempo.source})  capo: {result.capo.value} ({result.capo.source})  "
          f"meter: {result.meter.value[0]}/{result.meter.value[1]} ({result.meter.source})")
    print(f"warnings: {result.warnings} {result.warnings_by_category}; uncertain notes {result.uncertain_notes}, "
          f"chords {result.uncertain_chords}; dropped {result.dropped_marks}; technique {result.technique_marks}; "
          f"estimated bars {result.estimated_bars}; notes {result.notes}")
    for notice in result.notices:
        print(f"notice: {notice}")
    print(f"bars summing to the meter: {len(score.bars) - len(off)}/{len(score.bars)}"
          + (f"  OFF: {off[:20]}" if off else ""))
    if frets:
        print(f"fret range: {min(frets)}..{max(frets)}  frets used: {sorted(set(frets))}")
    print(f"chords used: {' '.join(chords) if chords else '-'}")
    written = sum(len(b.notes) for bar in score.bars for b in bar.beats)
    unsure = sum(any(k in m for k in UNCERTAIN_NOTE) for m in warnings.messages)
    dropped = sum(any(k in m for k in DROPPED_MARK) for m in warnings.messages)
    print(f"notes written: {written}  uncertain notes: {unsure}  dropped/unconverted fret marks: {dropped}"
          "  (notes from the score, repeats included; the other two counted from WARNINGs)")
    events = [e for _, bars in raw_pages for bar in bars for e in bar.events]
    kinds = collections.Counter(e.kind for e in events)
    marked = sum(e.mark is not None and e.mark.value is not None for e in events)
    print(f"rhythm marks: {marked} events with a value, {len(events) - marked} without; rests {kinds['rest']}, "
          f"slashes {kinds['slash']} (muted {sum(e.muted for e in events)}; written as the chord's frets "
          f"{sum(e.kind == 'slash' and bool(e.notes) for e in events)}), stem-only ties {kinds['tie']}; "
          f"[rhythm] WARNINGs {sum('[rhythm]' in m for m in warnings.messages)}  (recognised pages, no repeats)")
    sources = collections.Counter(bar.source for bar in score.bars)
    per_bar = collections.Counter(m.split(" (")[0] for m in warnings.messages if m.startswith("[rhythm] Bar "))
    print(f"rhythm resolution: from marks {sources['marks']}, from the standard staff {sources['staff']}, "
          f"solver-corrected {sources['solved']}, spacing "
          f"{sources['spacing']}, empty {sources['empty']}; bars with more than one bar-level [rhythm] WARNING "
          f"{sum(n > 1 for n in per_bar.values())}; split by position "
          f"{sum('split by position' in m for m in warnings.messages)}")
    print("warnings: " + (", ".join(f"{k}={v}" for k, v in sorted(warnings.counts.items())) or "0"))
    print(f"time: {total:.1f} s")

    status = 1 if off else 0
    got = score_json.score_to_dict(score)
    if args.golden:
        diffs = score_json.diff(score_json.load(args.golden), got)
        if diffs:
            print("golden: DIFFERENT")
            print("\n".join(diffs))
            status = 1
        else:
            print(f"golden: identical ({len(score.bars)} bars)")
    if args.fixtures:
        status |= fixtures_report(args.fixtures, raw_pages, warnings.messages)
    if args.write_golden:
        prefix = args.write_golden
        prefix.parent.mkdir(parents=True, exist_ok=True)
        score_json.save(got, prefix.with_name(prefix.name + ".json"))
        score_json.save(pages_dict(scan), prefix.with_name(prefix.name + "_pages.json"))
        score_json.save(geometry_dict(scan), prefix.with_name(prefix.name + "_geometry.json"))
        print(f"golden written: {prefix}*.json")
    return status


if __name__ == "__main__":
    sys.exit(main())
