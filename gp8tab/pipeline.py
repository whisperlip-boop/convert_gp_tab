"""Video -> .gp conversion pipeline (runs on a worker thread; reports progress via a callback)."""
import contextlib
import copy
import logging
import math
import os
import re
import statistics
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import annotations, glyphs, gpwriter, layout, recognize, rhythm, staff, stems, tape, video
from .model import Bar, Note, Score

log = logging.getLogger(__name__)

Progress = Callable[[float, str], None]
_clock = recognize.clock
MAX_SKIPPED_PAGES = 0.10


CATEGORIES = ("note", "rhythm", "technique", "text", "page")     # WARNING tags (architecture §6)
_TAG = re.compile(r"\[(note|rhythm|technique|text|page)\]")


class ConversionError(Exception):
    """Conversion failed for a reason the user can act on; the message is user-facing English."""


@dataclass(frozen=True)
class Options:
    """User settings (GUI / CLI); None = automatic."""
    bpm: float | None = None
    capo: int | None = None


@dataclass(frozen=True)
class Setting:
    """A final value and where it came from: "user" | "video text" | "time signature" | "rhythm vote" |
    "spacing estimate" | "page timing" | "cursor estimate" (tape videos) | "default"."""
    value: float | int | tuple[int, int]
    source: str


@dataclass
class ConversionResult:
    """What a conversion produced (architecture §4.0); str() is the output path."""
    out_path: Path
    log_path: Path
    tempo: Setting
    capo: Setting
    meter: Setting                  # of the first bar
    pages: int                      # TAB pages converted
    bars: int
    notes: int                      # notes written, repeats included (tie continuations not counted)
    warnings: int                   # WARNING records logged during this conversion
    warnings_by_category: dict[str, int]    # per CATEGORIES ("other" only if an untagged one was logged)
    uncertain_notes: int            # notes written from an uncertain glyph (D1), repeats included
    uncertain_chords: int           # chord names written but uncertain, repeats included
    staff_confirmed: int            # uncertain glyphs resolved by the staff pitch check (WP5c-2; 0 until then)
    dropped_marks: int              # fret marks below the hard floor, not written (D1)
    technique_marks: int            # marks not converted: unexplained marks + tie/slur arcs
    estimated_bars: int             # bars resolved by edits or spacing mode (ADR 0004 §3c/3d)
    notes_to_check: list[str]       # what to check in Guitar Pro, by bar (frets, chords, rhythm, jumps)
    notices: list[str]              # end-of-run notices (D8, small notation, clipped chord line, decode stopped)
    scan: video.VideoScan | None = field(default=None, repr=False)     # the page scan (tools and tests)
    staff_bars: int = 0             # bars with durations read from the standard staff (WP5c)

    def __str__(self) -> str:
        return str(self.out_path)


class _Tally(logging.Handler):
    """Counts the gp8tab WARNING records of one conversion by category and keeps the [note] ones (§4.0)."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.by: Counter = Counter()
        self.messages: list[str] = []       # every one, in log order

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        tag = _TAG.search(message)
        self.by[tag.group(1) if tag else "other"] += 1
        self.messages.append(message)


@contextlib.contextmanager
def _tallied():
    tally = _Tally()
    logger = logging.getLogger("gp8tab")
    logger.addHandler(tally)
    try:
        yield tally
    finally:
        logger.removeHandler(tally)


def convert(video_path: Path, out_path: Path, progress: Progress, options: Options = Options()) -> ConversionResult:
    """Convert a TAB video into a Guitar Pro 8 file.

    Args:
        video_path: Input video.
        out_path: Output .gp path (overwritten).
        progress: Called with (fraction 0..1, message); fractions never decrease.
        options: User settings (tempo, capo); None values are taken from the video.

    Returns:
        The result: settings with their sources, counts, notes to check and notices (also logged as the summary).

    Raises:
        ConversionError: The video or output cannot be used (see message).
    """
    video_path, out_path = Path(video_path), Path(out_path)
    _check_output(video_path, out_path)
    with _tallied() as tally:
        score, run = _build(video_path, progress, options)
        log.info("Output: %s", out_path)
        progress(0.95, "Writing Guitar Pro file")
        t = time.perf_counter()
        try:
            gpwriter.write(score, out_path)
        except OSError as e:
            raise ConversionError(f"Cannot write the output file {out_path}: {e.strerror or e}") from e
        log.info("Stage write: %.1f s", time.perf_counter() - t)
    result = _result(score, run, tally, out_path, _log_path())
    _log_summary(result)
    progress(1.0, "Done")
    return result


def _check_output(video_path: Path, out_path: Path) -> None:
    """Before any work (Gate 3 M2): the output is not the input video, and its folder exists and is writable.

    Raises:
        ConversionError: The output cannot be used (see message).
    """
    if out_path.resolve() == video_path.resolve():
        raise ConversionError("The output file must not be the input video.")
    folder = out_path.resolve().parent
    if not folder.is_dir():
        raise ConversionError(f"The output folder does not exist: {folder}")
    if not os.access(folder, os.W_OK):
        raise ConversionError(f"The output folder is not writable: {folder}")


def build_score(video_path: Path, progress: Progress, options: Options = Options(),
                raw_out: list | None = None, keep_pages: bool = False) -> tuple[Score, ConversionResult]:
    """Scan and recognise a video without writing a file (progress 0 -> 0.95); used by tools and tests.

    Args:
        video_path: Input video.
        progress: Progress callback.
        options: User settings.
        raw_out: If given, receives the recognised (page, RawBars) pairs (check reports).
        keep_pages: Keep the pages' image, ink and late image (tools); by default they are released after their
            last reader (Gate 3 M3).

    Returns:
        The score and the result (out_path empty; `scan` holds the page scan).

    Raises:
        ConversionError: The video cannot be used (see message).
    """
    with _tallied() as tally:
        score, run = _build(Path(video_path), progress, options, raw_out, keep_pages)
    result = _result(score, run, tally, Path(), _log_path())
    _log_summary(result)
    return score, result


def _build(video_path: Path, progress: Progress, options: Options,
           raw_out: list | None = None, keep_pages: bool = False) -> tuple[Score, "_Run"]:
    """Scan and recognise (see build_score)."""
    log.info("Input: %s", video_path)
    _check_references()

    t = time.perf_counter()
    try:
        progress(0.0, "Checking video")
        profile = video.probe(video_path)
        progress(0.03, "Reading video")
        scan = video.scan(video_path, lambda f, m: progress(0.03 + 0.57 * f, m), profile)
    except video.VideoError as e:
        raise ConversionError(str(e)) from e
    log.info("Stage scan: %.1f s", time.perf_counter() - t)

    return _assemble(video_path.stem, scan, progress, options, raw_out, keep_pages)


def _check_references() -> None:
    """Fret and rest references load now; the text groups (about 80 MB) only have to exist and load when a chord, meta
    or time-signature band is read (WP7 7.5).

    Raises:
        ConversionError: A reference file is missing or unreadable.
    """
    try:
        for group in ("fret", "rest"):
            glyphs.references(group)
        for group in ("chord", "stroke", "meta", "meter"):
            if not glyphs.reference_path(group).is_file():
                raise glyphs.TemplateError(f"Cannot read glyph references {glyphs.reference_path(group)}")
    except glyphs.TemplateError as e:
        raise ConversionError(f"Glyph templates are missing: {e}") from e


def score_from_scan(title: str, scan: video.VideoScan, progress: Progress, raw_out: list | None = None,
                    options: Options = Options(), keep_pages: bool = True) -> Score:
    """Recognise every page and assemble the score (progress 0.60 -> 0.95).

    Raises:
        ConversionError: Too many pages without a staff.
    """
    return _assemble(title, scan, progress, options, raw_out, keep_pages)[0]


@dataclass
class _Run:
    """What the result needs besides the score."""
    scan: video.VideoScan
    raw_pages: list
    text: "_Text"
    tempo: Setting
    capo: Setting
    meter: Setting
    notices: list[str]


def _assemble(title: str, scan: video.VideoScan, progress: Progress, options: Options,
              raw_out: list | None = None, keep_pages: bool = False) -> tuple[Score, _Run]:
    t = time.perf_counter()
    text = _Text()
    scale = scan.profile.work_scale if scan.profile else 1.0
    with recognize.places("view" if scan.tape else "page"):
        return _assemble_in(title, scan, progress, options, raw_out, keep_pages, t, text, scale)


def _assemble_in(title: str, scan: video.VideoScan, progress: Progress, options: Options, raw_out: list | None,
                 keep_pages: bool, t: float, text: "_Text", scale: float) -> tuple[Score, "_Run"]:
    """_assemble's body, with locations naming views in tape mode."""
    if scan.tape:
        raw_pages = _recognize_tape(scan, progress, text, release=not keep_pages)
    else:
        raw_pages = _recognize(scan, progress, text, release=not keep_pages)
    check_ties(raw_pages, scale, tape=scan.tape)
    if raw_out is not None:
        raw_out.extend(raw_pages)
    log.info("Stage recognize: %.1f s", time.perf_counter() - t)

    progress(0.90, "Assembling score")
    text.prelude = _rhythm_prelude(raw_pages, scale, text)
    timing_notes: list[str] = []
    page_bpm = None
    if not scan.tape:                           # page timing and repeats mean nothing for overlapping views (ADR 0007 §6)
        with _silenced(log), _silenced(rhythm.log):     # one play per page: its beats (the full pass reports)
            _resolve_rhythm(raw_pages, scale, text, once=True)
        page_bpm = _page_timing([page for page, _ in raw_pages], text.page_beats, timing_notes)
    _settle_late(_distinct([page for page, _ in raw_pages]), text, scan.fps, scale)
    text.clipped_uncertain = _clipped_uncertain(raw_pages, text)
    bars = _resolve_rhythm(raw_pages, scale, text)
    text.notices += _held_voice_notices(raw_pages, text)
    text.notices += _harmonic_notices(raw_pages, text)
    if not scan.tape:
        bpm = page_bpm or layout.DEFAULT_BPM
        _check_wide_bars([page for page, _ in raw_pages], text.page_beats, bpm, text.wide, scale)
        _check_page_times([page for page, _ in raw_pages], text.page_beats, bpm, text.page_bars, scale)
        if text.bar_numbers:
            _check_bar_numbers(raw_pages, text.bar_numbers, scale)
    resolve_ties(bars)
    resolve_hopos(bars)
    meter = Setting(bars[0].time_sig if bars else (4, 4), text.meter_source)
    meta = _read_meta(scan)
    if not keep_pages:
        _release(scan, "meta")
    cursor_bpm = None
    if scan.tape and options.bpm is None and meta.tempo is None:
        cursor_bpm = _cursor_bpm(scan, meter.value, text)
    tempo, capo = _settings(options, meta, page_bpm, cursor_bpm)
    text.notices += _timing_notices(tempo, timing_notes)
    for what, user, read in (("Tempo", options.bpm, meta.tempo), ("Capo", options.capo, meta.capo)):
        if user is not None and read is not None and round(read) != round(user):
            log.info("%s %g typed by the user; the video text says %g", what, user, read)
    log.info("Time signature %d/%d (%s), tempo %g BPM (%s), capo %d (%s), %d bars", *meter.value, meter.source,
             tempo.value, tempo.source, capo.value, capo.source, len(bars))
    for i, bar in enumerate(bars, 1):
        chords = [b.chord for b in bar.beats if b.chord]
        if chords:
            log.info("Bar %d chords: %s", i, " ".join(chords))
    score = Score(title, tempo.value, meter.value, bars, capo=capo.value, tuning=meta.tuning)
    return score, _Run(scan, raw_pages, text, tempo, capo, meter, _notices(scan, meta, text))


def _timing_notices(tempo: Setting, notes: list[str]) -> list[str]:
    """The page-timing notices apply only when the tempo is the page-timing estimate (cr-final)."""
    return list(notes) if tempo.source == "page timing" else []


def _settings(options: Options, meta: annotations.MetaText, page_bpm: int | None,
              cursor_bpm: int | None = None) -> tuple[Setting, Setting]:
    """Tempo and capo by precedence user > video text > estimate (§4.0; a tape video's estimate is the cursor's)."""
    if options.bpm is not None:
        tempo = Setting(round(options.bpm), "user")
    elif meta.tempo is not None:
        tempo = Setting(round(meta.tempo), "video text")
    elif cursor_bpm is not None:
        tempo = Setting(cursor_bpm, "cursor estimate")
    else:
        tempo = Setting(page_bpm, "page timing") if page_bpm else Setting(layout.DEFAULT_BPM, "default")
    if options.capo is not None:
        capo = Setting(int(options.capo), "user")
    elif meta.capo is not None:
        capo = Setting(int(meta.capo), "video text")
    else:
        capo = Setting(0, "default")
    return tempo, capo


def _notices(scan: video.VideoScan, meta: annotations.MetaText, text: "_Text") -> list[str]:
    """End-of-run notices (D8, ADR 0006 §4, WP7): small notation, decode stopped early, tuning text, a chord line cut
    by the frame top (one for the whole video, with its one [text] WARNING; the per-system reports are INFO)."""
    out = list(scan.notices) + list(text.notices)
    profile = scan.profile
    if profile is not None and scan.frames_decoded and scan.frames_decoded < profile.frames - 1:
        out.append(f"The video could be read only up to {_clock(scan.frames_decoded / profile.fps)} "
                   f"({scan.frames_decoded} of {profile.frames} frames); notation after that point is missing.")
    if meta.tuning_text:
        line = meta.tuning_line         # the line that gave the shift, never another one (cr-final m6)
        written = gpwriter.TUNING_NAMES[meta.tuning] if meta.tuning else "standard tuning"
        out.append(f"Tuning text found in the video{f' ({line})' if line else ''}; the file is written in {written}.")
    if text.cut or text.clipped_uncertain:
        pages = sorted({page + 1 for page, _, _ in text.cut})
        lost = sum(n for _, _, n in text.cut)
        where = f"; {lost} marks could not be read (page{'s' if len(pages) > 1 else ''} " \
                f"{', '.join(map(str, pages))})" if pages else ""
        notice = (f"Chord names touch the top edge of the video frame: {text.clipped_uncertain} chord names were "
                  f"written as uncertain{where}. Check the chord names against the video.")
        log.warning("[text] %s", notice)
        out.append(notice)
    return out


def _result(score: Score, run: _Run, tally: _Tally, out_path: Path, log_path: Path) -> ConversionResult:
    first = [(page, raw) for page, bars in run.raw_pages for raw in bars]
    # notes read from a glyph (a strum slash's copied chord notes carry none: counted where they were read)
    uncertain = sum(page.repeat for page, raw in first for e in raw.events for n in e.notes
                    if isinstance(n, recognize.RawNote) and (n.uncertain or not n.match.confident))
    by = {c: tally.by.get(c, 0) for c in CATEGORIES}
    if tally.by.get("other"):
        by["other"] = tally.by["other"]
    return ConversionResult(
        out_path, log_path, run.tempo, run.capo, run.meter, len(run.scan.pages), len(score.bars),
        sum(1 for bar in score.bars for b in bar.beats for n in b.notes if not n.tie_dest),
        sum(tally.by.values()), by, uncertain,
        sum(1 for bar in score.bars for b in bar.beats if b.chord and b.chord_uncertain), 0, run.text.dropped,
        run.text.arcs + sum(len(raw.unexplained) for _, raw in first),
        sum(1 for bar in score.bars if bar.source in ("solved", "spacing")),
        _notes_to_check(tally.messages, run.raw_pages, run.text), list(run.notices), run.scan,
        sum(1 for bar in score.bars if bar.source == "staff"))


def summary_lines(result: ConversionResult) -> list[str]:
    """The end-of-run summary (§4.0): the GUI shows these lines; the log ends with them."""
    m = result.meter.value
    out = [f"Tempo {result.tempo.value:g} ({result.tempo.source}), Capo {result.capo.value} ({result.capo.source}), "
           f"{m[0]}/{m[1]} ({result.meter.source})",
           f"{result.uncertain_notes} uncertain notes, {result.dropped_marks} unreadable marks dropped, "
           f"{result.estimated_bars} bars with estimated rhythm - see "
           f"{result.log_path if result.log_path != Path() else 'the log'}"]
    if result.uncertain_chords:
        out.append(f"{result.uncertain_chords} uncertain chord names")
    if result.technique_marks:
        out.append(f"{result.technique_marks} technique marks not converted (slides, bends, ...)")
    if result.staff_bars:
        out.append(f"{result.staff_bars} bars with durations read from the standard staff")
    out.append(f"{result.warnings} warnings: " + ", ".join(f"{k} {v}" for k, v in result.warnings_by_category.items()))
    return out + list(result.notices)


def _log_summary(result: ConversionResult) -> None:
    log.info("Summary: %d pages, %d bars, %d notes", result.pages, result.bars, result.notes)
    for line in summary_lines(result):
        log.info("Summary: %s", line)
    log.info("Notes to check (%d):", len(result.notes_to_check))
    for line in result.notes_to_check:
        log.info("  %s", line)


def _log_path() -> Path:
    """The log file the app set up (a FileHandler on the root logger), else an empty path."""
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.FileHandler):
            return Path(handler.baseFilename)
    return Path()


class _Text:
    """Annotations of a video that the rhythm needs (WP7 7.2): late-frame bars per page (ADR 0003 §10) and the read
    time signatures, (page index, system, bar slot) -> meter."""

    def __init__(self) -> None:
        self.late: dict[int, list[recognize.RawBar]] = {}
        self.meters: dict[tuple[int, int, int], tuple[int, int]] = {}
        self.meter_source = "default"          # of the first bar: "time signature" | "rhythm vote" |
        #                                         "spacing estimate" | "default"
        self.cut: list[tuple[int, float, int]] = []     # clipped chord rows: (page index, x, unread marks)
        self.clipped_uncertain = 0              # chord names uncertain because they touch the frame top
        self.arcs = 0                           # tie/slur arcs not converted
        self.dropped = 0                        # fret marks below the hard floor
        self.notices: list[str] = []            # end-of-run notices decided while assembling (spacing-mode video)
        self.prelude: tuple | None = None       # (meter, u, pads, grid, free): computed once per video
        self.page_beats: dict[int, float] = {}  # page index -> quarter beats of one play (bars written)
        self.bar_numbers: list[dict[int, int]] = []     # per page: index of its bar (all systems) -> printed number
        self.wide: list[tuple[int, int, float]] = []    # wide bars read as one measure: (page index, bar no, x)
        self.bar_of: dict[int, int] = {}        # id(RawBar) -> its first final bar number (first play)
        self.page_bars: dict[int, tuple[int, int]] = {}  # page index -> first and last final bar of its first play
        self.staff_raw: set[int] = set()        # id(RawBar) whose first-play bars were written from the staff (WP5c)
        self.sig_boxes: dict[int, list[tuple[float, float]]] = {}     # page index -> x ranges of time signatures read


def _resolve_rhythm(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]], scale: float,
                    text: "_Text | None" = None, once: bool = False) -> list[Bar]:
    """D2 fills, the meter vote and the spacing unit over the whole video, then every recognised bar resolved into
    model bars in play order (repeats included; a hidden-barline bar gives `span` bars) — WP5b, ADR 0004. A time
    signature read at a bar (WP6/7.2) sets its meter and holds over the following bars while their own evidence gives
    the same meter; another plain meter takes over from the first bar that gives it (lead ruling B); a
    page whose annotations change within it plays its later repeats with the late ones (ADR 0003 §10)."""
    text = text or _Text()
    if text.prelude is None:
        text.prelude = _rhythm_prelude(raw_pages, scale, text)
    meter, u, pads, grid, free = text.prelude
    bars: list[Bar] = []
    previous: dict[int, tuple[int, int]] = {}             # page index -> meter of its last spacing-estimated bar
    owners: list[int] = []
    with _held_back(rhythm.log) as records:
        _rhythm_bars(raw_pages, text, bars, previous, meter, u, pads, grid, free, scale, once, owners, records)
    if once:                                # the beats of one play per page (tempo and repeats, §4.5)
        text.page_beats = {}
        for index, bar in zip(owners, bars):
            text.page_beats[index] = text.page_beats.get(index, 0.0) + 4 * bar.time_sig[0] / bar.time_sig[1]
        return bars
    if text.meter_source == "default" and bars and bars[0].source == "spacing":
        text.meter_source = "spacing estimate"  # the first bar's meter from the spacing of a video without marks
    sources = Counter(bar.source for bar in bars)
    spacing = sources["spacing"]
    many = bool(bars) and spacing >= layout.SPACING_NOTICE_SHARE * len(bars)
    last: str | None = None
    for record in records:
        plain, last = _plain_spacing(record.getMessage(), last)
        if many and plain:
            record.levelno, record.levelname = logging.INFO, "INFO"
        rhythm.log.handle(record)
    if many:
        # a per-video condition is one notice (lead, WP7 7.4); bars that differ from it keep their WARNING
        notice = f"No rhythm marks in this video: durations of {spacing} bars are estimated from note spacing."
        log.warning("[rhythm] %s", notice)
        text.notices.append(notice)
    log.info("Rhythm: %d bars from the marks, %d from the standard staff, %d solver-corrected, %d from spacing, "
             "%d empty", sources["marks"], sources["staff"], sources["solved"], sources["spacing"], sources["empty"])
    return bars


def _rhythm_prelude(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]], scale: float, text: "_Text") -> tuple:
    """D2 fills, the meter vote and the spacing unit over the whole video (once per video)."""
    pages = {id(raw): page for page, raw_bars in raw_pages for raw in raw_bars}
    ordered = [raw for _, raw_bars in raw_pages for raw in raw_bars]
    counts = rhythm.fill_slashes(ordered, lambda raw, x: recognize.where(raw.page, pages[id(raw)].t0, x, None, scale,
                                                                         raw.system))
    log.info("D2: %d strum slashes written as the chord's frets, %d muted (dead), %d stem-only ties, %d without a "
             "chord before them (rests)", counts["slash"], counts["muted"], counts["tie"], counts["rest"])
    first = ordered[0] if ordered else None
    signed = first is not None and (raw_pages[0][0].index, first.system, _slot(raw_pages[0][0], first)) in text.meters
    voted = rhythm.voted_meter(ordered)
    if voted is None and not signed:
        rhythm.warn_no_vote(ordered)
    meter = voted or (4, 4)
    text.meter_source = "time signature" if signed else "rhythm vote" if voted else "default"
    u = rhythm.spacing_unit(ordered, meter)
    pads = rhythm.spacing_pads(ordered, u, meter)
    log.info("Spacing unit: %s", f"{u:.1f} px per 16th" if u is not None else "none (spacing not linear)")
    grid = u if u is not None else rhythm.spacing_grid(ordered)
    # a per-bar meter is estimated from spacing only for bars that overflow the meter, or in a video without marks
    free = not any(e.mark is not None and e.mark.value is not None and not e.mark.staff
                   for raw in ordered for e in raw.events)
    # durations read from a standard staff with no time signature read anywhere: a spacing bar keeps the voted (or
    # default) meter when its columns fit it, instead of estimating one per bar (I See The Light: 8 false 3/4 and 6/4
    # bars). The meter is deliberately not held as if read: a held meter is carried on from a bar that overflows it
    # (lead ruling F-72a), so one misread bar would spread its meter; unheld, it keeps that meter to itself. With a
    # time signature read, F-72a applies unchanged.
    if free and not text.meters and any(e.mark is not None and e.mark.staff for raw in ordered for e in raw.events):
        free = False
    return meter, u, pads, grid, free


def _rhythm_bars(raw_pages, text: "_Text", bars: list[Bar], previous: dict, meter: tuple[int, int],
                 u: float | None, pads, grid: float | None, free: bool, scale: float = 1.0, once: bool = False,
                 owners: list[int] | None = None, records: list[logging.LogRecord] | None = None) -> None:
    """Every recognised bar resolved in play order (see _resolve_rhythm); `once`: every page played once."""
    read: tuple[int, int] | None = None                    # the latest time signature read, in play order
    printed = False                                         # `read` comes from a printed time signature
    run: list[tuple[int, str, tuple[int, int], recognize.RawBar]] = []   # consecutive marked bars of another plain
    #                                                           meter: (index in bars, at, meter, raw)
    if not once:
        text.wide, text.bar_of, text.page_bars, text.staff_raw = [], {}, {}, set()
    for page, raw_bars in raw_pages:
        played = raw_bars
        start = len(bars) + 1
        for r in range(1 if once else page.repeat):
            source = text.late.get(page.index, raw_bars) if r else raw_bars
            if r:                           # a later play: its slashes follow the page's own last chord (D2)
                played = _replay(page, source, rhythm.last_chord(played), scale)
            for src, raw in zip(source, played):
                if not once and r:
                    text.bar_of.setdefault(id(src), len(bars) + 1)
                sy = page.systems[raw.system]
                k = sy.bars.index((raw.x0, raw.x1)) if (raw.x0, raw.x1) in sy.bars else None
                signed = text.meters.get((page.index, raw.system, k))
                read = signed or read
                printed = printed or signed is not None
                span = sy.span[k] if k is not None else 1
                at = recognize.where(page.index, page.t0, 0.0).split(", x=")[0]
                note = ("standard staff not read at x=" + ", ".join(f"{x:.0f}" for x in raw.staff_missing)
                        if raw.staff_missing else "")
                out = rhythm.to_bars(raw, read or meter, u, len(bars) + 1, at, span, sy.span_cuts.get(k), pads, grid,
                                     note=note, free_meter=free, neighbour=previous.get(page.index),
                                     held=read is not None)
                own = None
                held = read or meter
                if signed is not None or len(out) != 1:
                    run = []
                elif out[0].source == "spacing":
                    if read is not None and out[0].time_sig != read:
                        read = out[0].time_sig  # a video without marks: the overflowing bar's meter carries on (F-72a)
                    run = []
                elif (own := _own_meter(raw, held)) is None:
                    run = []
                elif printed and rhythm.bar_length(own) < rhythm.bar_length(held):
                    run = []                    # short under a printed signature: its shortfall rest, never a change
                else:
                    # lead ruling F-P24a (+ cr-p2 ruling check): one marked bar whose confident marks sum to another
                    # plain meter is an irregular bar (an excess, its own meter) or a shortfall (a rest inserted,
                    # rhythm.to_bars). METER_CHANGE_BARS such bars in a row of the same meter change the held meter
                    # from the first of them (rewritten in it without inserted rests) - for short bars only when the
                    # held meter was not printed (voted, estimated, or itself taken from such a run)
                    run = [r for r in run if r[2] == own] + [(len(bars), at, own, raw)]
                    if len(run) >= layout.METER_CHANGE_BARS:
                        first = run[0]
                        if not once:
                            log.warning("[rhythm] Bar %d (%s): meter change to %d/%d without a time signature? (%d "
                                        "bars in a row sum to it; %d/%d before)", first[0] + 1, first[1], *own,
                                        len(run), *held)
                        _rewrite(run[:-1], own, bars, u, pads, grid, free, records)
                        if out[0].time_sig != own:
                            out = _rewritten(raw, own, len(bars) + 1, at, u, pads, grid, free, records)
                        read, printed, run = own, False, []
                if out[-1].source == "spacing":
                    previous[page.index] = out[-1].time_sig
                if not once and not r and k is not None and sy.span[k] > 1 and raw.span == 1:
                    text.wide.append((page.index, len(bars) + 1, raw.x0))
                if owners is not None:
                    owners += [page.index] * len(out)
                if not once and not r:
                    text.bar_of[id(raw)] = len(bars) + 1
                    if all(bar.source == "staff" for bar in out):
                        text.staff_raw.add(id(raw))
                bars += out
            if not once and not r and len(bars) >= start:
                text.page_bars[page.index] = (start, len(bars))


def _own_meter(raw: recognize.RawBar, read: tuple[int, int]) -> tuple[int, int] | None:
    """The plain meter (rhythm.PLAIN) other than `read` that the bar's printed, confident marks sum to; None if they
    sum to `read`, to no plain meter, or a mark is missing or low-confidence."""
    length = rhythm.bar_length(read)
    if not raw.events or any(e.mark is None or e.mark.confidence < 1.0 for e in raw.events):
        return None
    lengths = [rhythm.mark_length(e.mark, length) for e in raw.events]
    if None in lengths or sum(lengths) == length:
        return None
    return rhythm.PLAIN.get(int(sum(lengths))) if sum(lengths) == int(sum(lengths)) else None


def _rewritten(raw: recognize.RawBar, meter: tuple[int, int], bar_no: int, at: str, u, pads, grid, free: bool,
               records: list[logging.LogRecord] | None) -> list[Bar]:
    """The bar resolved again in `meter` (a meter change taken from bars in a row); its earlier WARNINGs dropped."""
    if records is not None:
        records[:] = [r for r in records if not r.getMessage().startswith(f"[rhythm] Bar {bar_no} (")]
    return rhythm.to_bars(raw, meter, u, bar_no, at, 1, None, pads, grid, free_meter=free, held=True)


def _rewrite(run: list, meter: tuple[int, int], bars: list[Bar], u, pads, grid, free: bool,
             records: list[logging.LogRecord] | None) -> None:
    """The earlier bars of a meter-change run written again in the new meter (in place)."""
    for index, at, _, raw in run:
        if bars[index].time_sig != meter:
            bars[index] = _rewritten(raw, meter, index + 1, at, u, pads, grid, free, records)[0]


def _replay(page: video.Page, raw_bars: list[recognize.RawBar], last: list,
            scale: float) -> list[recognize.RawBar]:
    """A repeated page's later play: copies whose strum slashes and stem-only ties are filled again in play order,
    after the page's own last chord (D2)."""
    if not any(e.kind in ("slash", "tie") for raw in raw_bars for e in raw.events):
        return raw_bars
    copies = copy.deepcopy(raw_bars)
    rhythm.fill_slashes(copies, lambda raw, x: recognize.where(page.index, page.t0, x, None, scale, raw.system), last)
    return copies


def _page_timing(pages: list[video.Page], beats: dict[int, float], notices: list[str] | None = None) -> int | None:
    """Tempo by page timing and the pages' repeat counts (§4.5): bpm = median over interior pages of
    60 * beats / duration; an interior page lasting >= REPEAT_GAP_RATIO times its beats' time plays round(ratio)
    times (WARNING). Returns the page-timing tempo (the estimate; text and user values take precedence), None when
    no page has bars and a duration (the default tempo then applies)."""
    interior = pages[1:-1] or pages
    rates = [60 * beats[p.index] / (p.t1 - p.t0) for p in interior if beats.get(p.index) and p.t1 > p.t0]
    if not rates:
        log.warning("[page] No page with bars and a duration; tempo %d assumed", layout.DEFAULT_BPM)
        return None
    raw = round(statistics.median(rates))
    bpm = min(max(raw, layout.BPM_MIN), layout.BPM_MAX)
    log.info("Tempo by page timing: %d BPM (median over %d pages of their beats per minute)", bpm, len(rates))
    if bpm != raw:
        log.warning("[page] Tempo by page timing %d BPM is outside %d-%d; %d BPM used", raw, layout.BPM_MIN,
                    layout.BPM_MAX, bpm)
    if len(pages) <= 2 and notices is not None:     # no interior page: the first/last page may be held (Gate 3)
        notices.append(f"Tempo estimated from {len(rates)} page(s); set BPM if it is wrong.")
    for i, page in enumerate(pages):
        estimate, page.repeat = page.repeat, 1
        if not 0 < i < len(pages) - 1 or not beats.get(page.index):
            continue
        ratio = (page.t1 - page.t0) / (beats[page.index] * 60 / bpm)
        if ratio >= layout.REPEAT_GAP_RATIO:
            page.repeat = round(ratio)
            log.warning("[page] Page %d (%.2f-%.2f s) lasts %.1fx the time of its %g beats at %d BPM; it plays %d "
                        "times", page.index + 1, page.t0, page.t1, ratio, beats[page.index], bpm, page.repeat)
        elif estimate > 1:
            log.info("Page %d: %.1fx its beats' time; played once (the page-length estimate said %d)",
                     page.index + 1, ratio, estimate)
    return bpm


def _held_voice_notices(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]], text: "_Text") -> list[str]:
    """One notice for the bars with a held lower voice (lead ruling, WP5c): the video's norm, not a per-bar WARNING;
    only bars written from the staff count (a spacing fallback is not), each with a located INFO line."""
    n = 0
    for page, bars in raw_pages:
        for raw in bars:
            if raw.held_voice and id(raw) in text.staff_raw:
                n += 1
                at = recognize.where(page.index, page.t0, 0.0).split(", x=")[0]
                log.info("Bar %d (%s): a held lower voice; its notes are written up to the next onset",
                         text.bar_of.get(id(raw), 0), at)
    # a lower bound: a held note that starts between onsets or continues a tie is not seen (qa-glyph: bars 25, 61, 118)
    return [f"At least {n} bars have a held lower voice (e.g. a bass dotted half); its notes are written up to "
            f"the next onset."] if n else []


def _harmonic_notices(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]], text: "_Text") -> list[str]:
    """One notice for the parenthesised frets under diamond staff noteheads (WP5): harmonics written as ghost notes,
    with their bars (the held-voice pattern: a video's norm, not a [note] WARNING each; every one has an INFO line)."""
    bars = sorted({text.bar_of[id(raw)] for _, raws in raw_pages for raw in raws if id(raw) in text.bar_of
                   for e in raw.events if e.kind == "notes" for n in e.notes if n.head == "diamond" and n.ghost})
    return [f"Parenthesised frets under diamond noteheads (harmonics) are written as ghost notes, not ties: bar"
            f"{'s' if len(bars) > 1 else ''} {', '.join(map(str, bars))}."] if bars else []


def _clipped_uncertain(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]], text: "_Text") -> int:
    """Chord names written as uncertain because they touch the frame top: those in the recognised bars and in the
    late-frame bars still played (not those _settle_late dropped, cr-wp7)."""
    bars = [raw for page, page_bars in raw_pages for raw in page_bars + text.late.get(page.index, [])]
    return sum(1 for raw in bars for c in raw.chords if c.clipped and c.uncertain)


def _settle_late(pages: list[video.Page], text: "_Text", fps: float, scale: float) -> None:
    """Annotations that change within a page (ADR 0003 §10), decided on the page's final repeat (cr-wp7 M1): a page
    played two or more times plays them on its later repeats; a page played once keeps the middle frame's, with a
    located [text] WARNING."""
    for page in pages:
        if page.index not in text.late:
            continue
        at = recognize.where(page.index, page.t0, page.systems[0].x0 if page.systems else 0, None, scale)
        if page.repeat >= 2:
            log.info("%s: annotations change within the page; the later repeats use the late frame's", at)
            continue
        del text.late[page.index]
        log.warning("%s: [text] annotations change within page at %s without a notation change; the middle "
                    "frame's annotations are used", at, _clock((page.text_change or page.first_frame) / fps))


def _check_wide_bars(pages: list[video.Page], beats: dict[int, float], bpm: int,
                     wide: list[tuple[int, int, float]], scale: float) -> None:
    """A wide bar read as one measure (its marks sum to one meter) stays silent only when its page lasts the time of
    its beats; otherwise it may be bars hidden under one: a located [rhythm] WARNING (WP7 7.4)."""
    by_index = {p.index: p for p in pages}
    for index, bar_no, x in wide:
        page = by_index[index]
        if not beats.get(index) or page.t1 <= page.t0:
            continue
        ratio = (page.t1 - page.t0) / (page.repeat * beats[index] * 60 / bpm)
        if abs(ratio - 1) > layout.WIDE_BAR_TOL:
            at = recognize.where(index, page.t0, x, None, scale).split(", x=")[0]
            log.warning("[rhythm] Bar %d (%s): wide bar written as one measure, but its page lasts %.2fx the time of "
                        "its beats (more bars under one?)", bar_no, at, ratio)


def _check_page_times(pages: list[video.Page], beats: dict[int, float], bpm: int,
                      bars_of: dict[int, tuple[int, int]], scale: float) -> None:
    """Lead ruling on qa-glyph F-74a: a page shown for < SHORT_PAGE_RATIO x the time of its written bars at the video's
    tempo: the video may jump (a repeat's second ending, D.S. to the coda). Every printed bar stays written; the page
    gets a located [page] WARNING naming its bars (listed in 'Notes to check'). A longer page is not warned here (a
    slower passage, a held or faded page)."""
    for page in pages:
        if not beats.get(page.index) or page.index not in bars_of or page.t1 <= page.t0:
            continue
        written = page.repeat * beats[page.index] * 60 / bpm
        shown = page.t1 - page.t0
        if shown < layout.SHORT_PAGE_RATIO * written:
            a, b = bars_of[page.index]
            at = recognize.where(page.index, page.t0, 0.0, None, scale).split(", x=")[0]
            log.warning("%s: [page] page shown for %.1f s but %d bars = %.1f s are written: the video may jump "
                        "(repeat/coda) - check bars %d-%d", at, shown, b - a + 1, written, a, b)


_RHYTHM_BAR = re.compile(r"^\[rhythm\] Bar (\d+) \(([^)]*)\): (.*)$")
_NOTE_AT = re.compile(r"^((?:page|view) (\d+) @ [\d:.]+(?:, system (\d+))?(?:, string \d+)?(?:, x=(\d+))?(?: \(working px\))?): "
                      r"\[note\] (.*)$")
_NOTE_BAR = re.compile(r"^\[note\] Bar (\d+): (.*)$")
_JUMP = re.compile(r"^((?:page|view) \d+ @ [\d:.]+): \[page\] (.*check bars (\d+)-(\d+))$")


def _notes_to_check(messages: list[str], raw_pages: list[tuple[video.Page, list[recognize.RawBar]]],
                    text: "_Text") -> list[str]:
    """'Notes to check' (lead, WP7 7.5): what to look at in Guitar Pro, ordered by bar - uncertain or dropped frets
    ([note] WARNINGs), uncertain chord names not covered by the clipped-chord notice, bars with their own [rhythm]
    WARNING and pages the video may jump over; each with its bar, page time and what to check."""
    entries: list[tuple[float, int, str]] = []

    def bar_at(page_no: int, system: int, x: float) -> int | None:
        """The bar of that system at x on the page (cr-wp7 M3: the location names the system after the first)."""
        hits = [raw for page, bars in raw_pages if page.index == page_no - 1 for raw in bars
                if raw.system == system and raw.x0 <= x < raw.x1]
        return text.bar_of.get(id(hits[0])) if hits else None

    for k, message in enumerate(messages):
        m = _RHYTHM_BAR.match(message)
        if m:
            entries.append((int(m.group(1)), k, f"Bar {m.group(1)} ({m.group(2)}): rhythm: {m.group(3)}"))
            continue
        m = _NOTE_AT.match(message)
        if m:
            system = int(m.group(3)) - 1 if m.group(3) else 0
            bar = bar_at(int(m.group(2)), system, float(m.group(4))) if m.group(4) else None
            where = f"Bar {bar} ({m.group(1)})" if bar else m.group(1)
            entries.append((bar or math.inf, k, f"{where}: {m.group(5)}"))
            continue
        m = _NOTE_BAR.match(message)
        if m:
            entries.append((int(m.group(1)), k, f"Bar {m.group(1)}: {m.group(2)}"))
            continue
        m = _JUMP.match(message)
        if m:
            entries.append((int(m.group(3)), k, f"Bars {m.group(3)}-{m.group(4)} ({m.group(1)}): {m.group(2)}"))
    k = len(messages)
    for page, bars in raw_pages:
        for raw in bars + text.late.get(page.index, []):      # late-frame chords play on the later repeats
            for c in raw.chords:
                bar = text.bar_of.get(id(raw))
                if c.uncertain and not c.clipped and bar is not None:
                    at = recognize.where(page.index, page.t0, c.x, system=raw.system)
                    entries.append((bar, k, f"Bar {bar} ({at}): chord '{c.text}' read as uncertain"))
                    k += 1
    return [line for _, _, line in sorted(entries, key=lambda e: (e[0], e[1]))]


def _check_bar_numbers(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]],
                       numbers: list[dict[int, int]], scale: float) -> None:
    """D5 as a secondary check (WARNING only): two consecutive printed bar numbers read confidently must differ by
    the bars read between them (one play; a wide bar counts its span)."""
    flat = [(page, raw) for page, bars in raw_pages for raw in bars]
    at = {(k, raw.system, _slot(page, raw)): g for g, (k, page, raw) in
          enumerate((k, page, raw) for k, (page, bars) in enumerate(raw_pages) for raw in bars)}
    seen = sorted((at[(k, *key)], number) for k, page_numbers in enumerate(numbers)
                  for key, number in ((key if isinstance(key, tuple) else (0, key), n) for key, n in
                                      page_numbers.items()) if (k, *key) in at)
    for (g1, n1), (g2, n2) in zip(seen, seen[1:]):
        between = sum(raw.span or 1 for _, raw in flat[g1:g2])
        if n2 - n1 != between:
            page, raw = flat[g2]
            log.warning("%s: [page] bar number %d read, but %d + %d bars read since bar number %d = %d (a page or bar "
                        "missed or doubled?)", recognize.where(page.index, page.t0, raw.x0, None, scale), n2, n1,
                        between, n1, n1 + between)


_PLAIN_SPACING = ("no readable marks", "durations estimated from spacing", "grid step written as ",
                  "meter estimated from spacing: ")


def _plain_spacing(message: str, last: str | None) -> tuple[bool, str | None]:
    """Whether a bar's [rhythm] WARNING says only what the whole spacing-mode video says (no meter change, overflow,
    merged onsets or unread length), and the meter it estimated (`last`: the previous such bar's, unchanged if none).
    """
    if not message.startswith("[rhythm] Bar ") or "): " not in message:
        return False, last
    parts = message.split("): ", 1)[1].split("; ")
    meters = [p.split(": ", 1)[1].split(" ")[0] for p in parts if p.startswith(_PLAIN_SPACING[3])]
    plain = all(p.startswith(_PLAIN_SPACING) for p in parts) and all(last in (None, m) for m in meters)
    return plain, meters[-1] if meters else last


@contextlib.contextmanager
def _held_back(logger: logging.Logger):
    """Collect the logger's WARNING records instead of emitting them (the caller decides and re-emits)."""
    records: list[logging.LogRecord] = []

    def hold(record: logging.LogRecord) -> bool:
        if record.levelno == logging.WARNING:
            records.append(record)
            return False
        return True

    logger.addFilter(hold)
    try:
        yield records
    finally:
        logger.removeFilter(hold)


def _recognize(scan: video.VideoScan, progress: Progress, text: "_Text | None" = None,
               release: bool = False, tape: bool = False) -> list[tuple[video.Page, list[recognize.RawBar]]]:
    """Read every page's systems, run the per-video glyph consensus, then build the RawBars (architecture §4.3) with
    their rhythm marks (§4.4) and annotations (§4.5: chord names, pick strokes, time signatures into `text`)."""
    pages = scan.pages
    scale = scan.profile.work_scale if scan.profile else 1.0
    first: list[tuple[video.Page, list[recognize.SystemRead]]] = []
    skipped = 0
    for k, page in enumerate(pages):
        progress(0.60 + 0.25 * k / len(pages), f"Reading page {k + 1}/{len(pages)}")
        if not page.systems:
            skipped += 1
            log.warning("[page] Page %d (frames %d-%d): no TAB staff found; page skipped",
                        page.index + 1, page.first_frame, page.last_frame)
            continue
        reads = [recognize.read_system(page.ink, sy, page.index, i, page.t0, scale) for i, sy in enumerate(page.systems)]
        for read in reads:
            read.tape = tape                    # edge segments of a tape view are partial bars (P2-3)
        first.append((page, reads))
    if skipped > MAX_SKIPPED_PAGES * len(pages):
        raise ConversionError(f"No TAB staff found on {skipped} of {len(pages)} pages. "
                              "This video does not match the supported TAB layout.")
    progress(0.86, "Reading frets")
    recognize.consensus([r for _, reads in first for r in reads])
    finals = [(page, reads, [recognize.finalize(r, defer_marks=True) for r in reads]) for page, reads in first]
    set_spans([(r.system, bars, r) for _, reads, per in finals for r, bars in zip(reads, per)])
    progress(0.88, "Reading rhythm marks")
    text = text if text is not None else _Text()
    polarity = scan.profile.polarity if scan.profile else "light"
    for page, _, _ in finals:
        for k, sy in enumerate(page.systems):
            for slot, meter in annotations.read_time_signatures(page, sy, polarity, scale=scale,
                                                                boxes=text.sig_boxes.setdefault(page.index, [])).items():
                text.meters[(page.index, k, slot)] = meter     # kept as read (lead ruling on cr-wp7 M4)
                log.info("Page %d system %d bar %d: time signature %d/%d read", page.index + 1, k + 1, slot + 1, *meter)
    _rhythm_marks(finals, text)
    if release:
        _release(scan, "ink")
    progress(0.89, "Reading chord names and strokes")
    text.arcs = sum(r.arcs for _, reads, _ in finals for r in reads)
    text.dropped = sum(r.dropped for _, reads, _ in finals for r in reads)
    try:
        _annotate(scan, finals, scale, text)
    finally:
        annotations.clear_caches()          # the caches hold page images
    for _, reads, per in finals:            # after the H/P arcs: a confirmed grace fret is no unexplained mark
        for read, bars in zip(reads, per):
            recognize.warn_marks(read, bars)
    if release:
        _release(scan, "text")
    return [(page, [b for system_bars in per for b in system_bars]) for page, _, per in finals]


def _settle_graces(finals: list[tuple[video.Page, list[recognize.SystemRead], list[list[recognize.RawBar]]]]) -> None:
    """ADR 0008: a grace fret candidate (stems.read_graces, its mark left in `unexplained`) that an H/P arc confirmed
    (RawNote.hopo_dest set by annotations.read_hopos) is explained: one occurrence of its x leaves `unexplained`. Any
    other is no grace: the event is as read before. Run per page right after annotate_page, before _late_bars copies
    the bars (the late copies must not keep an unconfirmed grace)."""
    for _, _, per in finals:
        for bars in per:
            for bar in bars:
                for e in bar.events:
                    if e.grace is None:
                        continue
                    if e.grace.hopo_dest:
                        bar.unexplained.remove(e.grace_x)
                        continue
                    log.debug("x=%.0f: grace fret %d not confirmed by an H/P arc; left unexplained", e.grace_x,
                              e.grace.fret)
                    e.grace = e.grace_x = None


def _recognize_tape(scan: video.VideoScan, progress: Progress, text: "_Text",
                    release: bool = False) -> list[tuple[video.Page, list[recognize.RawBar]]]:
    """Tape mode (ADR 0007): every view recognised as a page, then tape.merge's bars, grouped by view in tape order.
    Recognition WARNINGs are held back while the views are read: a located one is reported only if the bar written
    at its tape position comes from its view (otherwise it is about a reading not written: an edge segment or the
    other view's copy of a bar, INFO); unlocated ones are reported as they are."""
    scale = scan.profile.work_scale if scan.profile else 1.0
    loggers = [logging.getLogger(f"gp8tab.{name}") for name in ("recognize", "stems", "annotations", "glyphs")]
    marks = _Collect("(reject label)")
    level = annotations.log.level
    annotations.log.addHandler(marks)
    if not annotations.log.isEnabledFor(logging.INFO):
        annotations.log.setLevel(logging.INFO)     # the reject-label lines are INFO; the notice counts them
    try:
        with contextlib.ExitStack() as stack:
            held = [stack.enter_context(_held_back(lg)) for lg in loggers]
            raw_pages = _recognize(scan, progress, text, release, tape=True)
    finally:
        annotations.log.removeHandler(marks)
        annotations.log.setLevel(level)
    meter = text.meters[min(text.meters)] if text.meters else (4, 4)    # the first time signature read
    placed = tape.merge(raw_pages, scale, meter)
    _release_held(sorted((r for records in held for r in records), key=lambda r: r.created), raw_pages, placed,
                  text.sig_boxes)
    text.notices += _unconverted_marks(marks.records, {page.index: page for page, _ in raw_pages})
    out: list[tuple[video.Page, list[recognize.RawBar]]] = []
    for p in placed:
        if out and out[-1][0] is p.page:
            out[-1][1].append(p.bar)
        else:
            out.append((p.page, [p.bar]))
    notice = (f"The TAB scrolls sideways (tape mode): {len(scan.pages)} views were joined into {len(placed)} bars by "
              f"their positions on the tape.")
    log.info(notice)
    text.notices.append(notice)
    return out


_LOCATED = re.compile(r"(?:page|view) (\d+) @ [\d:.]+(?:, system (\d+))?(?:, string \d+)?, x=(-?\d+)")


def _release_held(records: list[logging.LogRecord], raw_pages: list, placed: list[tape.Placed],
                  sig_boxes: dict[int, list[tuple[float, float]]] | None = None) -> None:
    """Re-emit held recognition WARNINGs of a tape video (see _recognize_tape). A located [note] one stays a WARNING
    only if the written bar nearest to its tape position comes from its view (else it concerns a reading not
    written). A located [technique]/[text] one concerns the place, not the reading: it stays once per place, whichever
    view saw it and however it was read (lead, cr-p2 minor b). An unlocated one is reported once per conversion.
    INFO instead, as no fret is lost (lead ruling 3, qa-glyph bar 73): a 'taller than a digit' mark within a strum
    slash's head or a rest the stems reader took (their own x extent +- MARK_EVENT_PAD_S), a parenthesis message
    (unread parenthesis, mark read as '(' or ')') within PAREN_TIE_DX_S of a written note on its string whose tie was
    read anyway - never a plain unread fret (cr-p2) - and a fret-shaped mark inside a time signature
    that was read (a digit chopped by line removal, qa-glyph bar 1)."""
    pages = {page.index: page for page, _ in raw_pages}
    taken = _taken_marks(raw_pages)
    ties = {}
    for p in placed:
        ties.setdefault(p.page.index, []).extend((e.x, 6 - n.string) for e in p.bar.events for n in e.notes
                                                 if n.tie_dest)
    demoted = tops = read_ties = 0
    kept: set[tuple] = set()
    for record in records:
        message = record.getMessage()
        m = _LOCATED.search(message)
        page = pages.get(int(m.group(1)) - 1) if m else None
        if page is None or not placed:
            if message in kept:
                continue                        # the same unlocated WARNING from another view
            kept.add(message)
            logging.getLogger(record.name).handle(record)
            continue
        s = page.systems[0].s
        mx = float(m.group(3))
        x = page.offset + mx
        string = re.search(r", string (\d+),", message)
        if "taller than a digit" in message and any(a - layout.MARK_EVENT_PAD_S * s <= mx <= b + layout.MARK_EVENT_PAD_S
                                                    * s for a, b in taken.get(page.index, [])):
            note, tops = "(a strum slash or rest read by the stems reader)", tops + 1
        elif "fret-shaped mark" in message and any(a - layout.MARK_EVENT_PAD_S * s <= mx <= b + layout.MARK_EVENT_PAD_S
                                                   * s for a, b in (sig_boxes or {}).get(page.index, [])):
            note, tops = "(a piece of the time signature read there)", tops + 1
        elif any(t in message for t in ("parenthesis beside fret", "read '('", "read ')'")) and string and any(
                abs(mx - ex) <= layout.PAREN_TIE_DX_S * s and k == int(string.group(1))
                for ex, k in ties.get(page.index, [])):
            note, read_ties = "(the tie at this note was read)", read_ties + 1
        elif "[technique]" in message or "[text]" in message:
            key = ("[technique]" in message, round(x / (layout.TAPE_DUP_S * s)))
            note = None if key not in kept else "(the same mark, seen in another view)"
            kept.add(key)
            demoted += note is not None
        elif min(placed, key=lambda p: max(p.x0 - x, x - p.x1, 0.0)).page is not page:
            note, demoted = "(not written: a reading of a bar written from another view)", demoted + 1
        else:
            note = None
        if note is not None:
            record.levelno, record.levelname = logging.INFO, "INFO"
            record.msg, record.args = note + " %s", (message,)
        logging.getLogger(record.name).handle(record)
    log.info("Tape: recognition WARNINGs logged as INFO: %d strum-slash tops or rests, %d parentheses of ties that were "
             "read, %d about readings not written or seen twice", tops, read_ties, demoted)


def _taken_marks(raw_pages: list) -> dict[int, list[tuple[float, float]]]:
    """Per view, the x extent of every strum slash (its head runs SLASH_LEN_S up-right of its stem; a hollow one has
    its own extent) and every rest the stems reader read."""
    out: dict[int, list[tuple[float, float]]] = {}
    for page, bars in raw_pages:
        s = page.systems[0].s if page.systems else 0.0
        for bar in bars:
            for e in bar.events:
                if e.kind == "slash":
                    out.setdefault(page.index, []).append(e.extent or (e.x, e.x + layout.SLASH_LEN_S * s))
                elif e.kind == "rest":
                    out.setdefault(page.index, []).append((e.x, e.x))
    return out


class _Collect(logging.Handler):
    """Records whose message contains `needle` (any level)."""
    def __init__(self, needle: str) -> None:
        super().__init__(logging.DEBUG)
        self.needle = needle
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        if self.needle in record.getMessage():
            self.records.append(record)


def _unconverted_marks(records: list[logging.LogRecord], pages: dict) -> list[str]:
    """Tape mode: words above the staff read as reject labels (technique letters such as H/P next to the notes;
    accents, arrows and other marks further up) are the video's norm (marlboro), so they are one notice and one
    WARNING per category, not one per word; each place counts once on the tape (views overlap). Their INFO lines in
    the log locate them."""
    places: dict[str, set[int]] = {}
    for record in records:
        message = record.getMessage()
        m = _LOCATED.search(message)
        tag = "[technique]" if "[technique]" in message else "[text]"
        page = pages.get(int(m.group(1)) - 1) if m else None
        if page is None or not page.systems:
            continue
        x = page.offset + float(m.group(3))
        places.setdefault(tag, set()).add(round(x / (layout.TAPE_DUP_S * page.systems[0].s)))
    out = []
    for tag, what in (("[technique]", "technique letters next to the notes (such as H/P)"),
                      ("[text]", "other marks above the staff (such as accents or arrows)")):
        if tag in places:
            notice = (f"{len(places[tag])} {what} are not converted; the log lists them as 'is not a chord name'.")
            if tag == "[technique]":
                log.warning("[technique] %s", notice)
            else:
                log.warning("[text] %s", notice)
            out.append(notice)
    return out


def _cursor_bpm(scan: video.VideoScan, meter: tuple[int, int], text: "_Text") -> int | None:
    """Tape mode, no tempo typed or printed (ADR 0007 §6): cursor speed / bar pitch x beats per bar x 60, clamped to
    BPM_MIN-BPM_MAX; WARNING and notice. The bar pitch is the median distance between consecutive barline groups of
    one view."""
    steps = [(c + d - a - b) / 2 for page in scan.pages for sy in page.systems
             for (a, b), (c, d) in zip(sy.barlines, sy.barlines[1:])]
    if scan.cursor_speed is None or not steps:
        return None
    pitch = float(statistics.median(steps))
    raw = round(scan.cursor_speed / pitch * 4 * meter[0] / meter[1] * 60)
    bpm = min(max(raw, layout.BPM_MIN), layout.BPM_MAX)
    notice = (f"Tempo estimated from the playback cursor: {bpm} BPM (no tempo text read); set BPM if it is wrong.")
    log.warning("[page] %s (cursor %.0f px/s, bar pitch %.0f px, %d/%d%s)", notice, scan.cursor_speed, pitch, *meter,
                f"; {raw} BPM clamped" if raw != bpm else "")
    text.notices.append(notice)
    return bpm


def _distinct(pages: list) -> list:
    """Pages in order, each once (tape mode lists a view again when a bar of another view lies between)."""
    seen: set[int] = set()
    return [p for p in pages if not (id(p) in seen or seen.add(id(p)))]


def _annotate(scan: video.VideoScan, finals: list[tuple[video.Page, list[recognize.SystemRead],
                                                        list[list[recognize.RawBar]]]], scale: float,
              text: _Text) -> None:
    """Chord names into their bars, pick strokes onto the events (with the video's stroke style), clipped chords
    settled over the video, bar numbers (§4.5, ADR 0005; WP7 7.2); time signatures are read before the rhythm marks
    (_keep_time_signatures)."""
    with _once(annotations.log, log):       # a late frame re-reads unchanged text: no report twice (cr-wp7 M2)
        _annotate_pages(scan, finals, scale, text)


def _annotate_pages(scan: video.VideoScan, finals: list, scale: float, text: _Text) -> None:
    polarity = scan.profile.polarity if scan.profile else "light"
    # the chord lines are read (and reported) here, once: annotate_page reuses the cached chord pass (WP7 7.5)
    marks = [[m for sy in page.systems for m in annotations.stroke_marks(page, sy, polarity, scale=scale)]
             for page, _, _ in finals]
    style = annotations.stroke_style(marks)
    log.info("Pick strokes: %s", f"style {style}" if style else "none drawn in this video")
    sure = sum(m.confident and not m.lone for page_marks in marks for m in page_marks)
    if style is None and sure >= layout.STROKE_STYLE_MIN:
        # F-P24b: marks shaped like pick strokes that never formed a style are not dropped silently
        notice = (f"{sure} marks shaped like pick strokes were found, but not at one position over the pages; no pick "
                  f"stroke is written.")
        log.warning("[technique] %s", notice)
        text.notices.append(notice)
    chords: list[annotations.Chord] = []
    numbers: list[dict] = []
    for page, _, per in finals:
        got = annotations.annotate_page(page, [[e for b in system_bars for e in b.events] for system_bars in per],
                                        polarity, scan.fps, scale, style)
        _settle_graces([(page, None, per)])     # before _late_bars copies the bars
        _attach_chords(page, per, got.chords, scale)
        chords += [c for system_chords in got.chords for c in system_chords]
        text.cut += [(page.index, x, n) for x, n in got.cut]
        if got.late is not None:
            text.late[page.index] = _late_bars(page, per, got.late, scale)
            chords += [c for system_chords in got.late.chords for c in system_chords]     # settled like the others
        numbers.append({(k, slot): b for k, sy in enumerate(page.systems)
                        for slot, b in annotations.read_bar_numbers(page, sy, polarity, scale=scale).items()})
    text.bar_numbers = annotations.consistent_bar_numbers(numbers) if numbers else []
    log.info("Bar numbers read: %d on %d pages", sum(len(n) for n in text.bar_numbers),
             sum(1 for n in text.bar_numbers if n))
    spacings = [sy.s for page, _, _ in finals for sy in page.systems]
    if chords and spacings:
        restored = annotations.settle_clipped(chords, float(np.median(spacings)))
        text.clipped_uncertain = sum(1 for c in chords if c.clipped and c.uncertain)
        log.info("Chord names: %d read, %d uncertain, %d clipped by the frame top made confident", len(chords),
                 sum(c.uncertain for c in chords), restored)


@contextlib.contextmanager
def _once(*loggers: logging.Logger):
    """Drop a WARNING whose text (category, location and message) these loggers already gave in this stage."""
    seen: set[str] = set()

    def first(record: logging.LogRecord) -> bool:
        if record.levelno < logging.WARNING:
            return True
        message = record.getMessage()
        if message in seen:
            return False
        seen.add(message)
        return True

    for logger in loggers:
        logger.addFilter(first)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(first)


@contextlib.contextmanager
def _silenced(logger: logging.Logger):
    """Drop the logger's records below ERROR for a pass whose reports are made again by a later pass."""
    def drop(record: logging.LogRecord) -> bool:
        return record.levelno >= logging.ERROR

    logger.addFilter(drop)
    try:
        yield
    finally:
        logger.removeFilter(drop)


def _attach_chords(page: video.Page, per: list[list[recognize.RawBar]], chords: list[list[recognize.RawChord]],
                   scale: float = 1.0) -> None:
    """Each chord name into the bar of its system under it (by x), on the nearest event at or after it (lead, WP7 7.2;
    up to CHORD_LEAD_S left of it); one outside every bar, or a second chord on one event, is WARNed and dropped."""
    for sy, system_bars, system_chords in zip(page.systems, per, chords):
        taken: dict[float, recognize.RawChord] = {}
        for c in sorted(system_chords, key=lambda c: c.x):
            at = recognize.where(page.index, page.t0, c.x, None, scale)
            bar = next((b for b in system_bars if b.x0 <= c.x < b.x1), None)
            if bar is None:
                log.warning("%s: [text] chord %s is outside every bar; ignored", at, c.text)
                continue
            xs = sorted(e.x for e in bar.events)
            if xs:
                # from its x, or its left edge when read over a 5-line staff (annotations: left-aligned names)
                edge = c.x if c.left is None else c.left
                c.at = next((x for x in xs if x >= edge - layout.CHORD_LEAD_S * sy.s), xs[-1])
                first = taken.get(c.at)
                if first is not None and first.text != c.text:
                    log.warning("%s: [text] two chords on one beat (%s at x=%.0f, %s at x=%.0f); keeping %s, %s not "
                                "written", at, first.text, first.x, c.text, c.x, first.text, c.text)
                    continue
                if first is not None:
                    continue                        # the same name read twice over one event
                taken[c.at] = c
            bar.chords.append(c)


def _late_bars(page: video.Page, per: list[list[recognize.RawBar]],
               late: annotations.PageAnnotations, scale: float = 1.0) -> list[recognize.RawBar]:
    """Copies of the page's RawBars carrying the late frame's chord names and strokes (ADR 0003 §10)."""
    out = []
    for system_bars, strokes, chords in zip(per, late.strokes, late.chords):
        copies = [copy.deepcopy(b) for b in system_bars]
        for b in copies:
            b.chords = []
        for e, stroke in zip([e for b in copies for e in b.events], strokes):
            e.stroke = stroke
        _attach_chords(page, [copies], [chords], scale)
        out += copies
    return out


def _read_meta(scan: video.VideoScan) -> annotations.MetaText:
    """Capo / tempo / tuning text (ADR 0005 §4): the screens and the first META_TEXT_PAGES TAB pages one by one, and
    the static overlay of META_RUN_FRAMES frames spread over each screen and over the first META_RUN_PAGES pages."""
    if scan.profile is None:
        return annotations.MetaText(None, None, False, [])
    tab = [p for p in scan.pages if p.systems]
    pages = tab[:layout.META_TEXT_PAGES]
    images = [s.image for s in scan.screens] + [p.image for p in pages]
    spans = [(sc.first_frame, sc.last_frame) for sc in scan.screens]
    if tab:
        spans.append((tab[0].first_frame, tab[min(len(tab), layout.META_RUN_PAGES) - 1].last_frame))
    runs: list[list[np.ndarray]] = []
    if scan.path is not None:
        cap = cv2.VideoCapture(str(scan.path))
        try:
            for a, b in spans:
                run = []
                for f in np.linspace(a, b, layout.META_RUN_FRAMES).astype(int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
                    ok, img = cap.read()
                    if ok:
                        run.append(video._work(img, scan.profile.work_scale))
                runs.append(run)
        finally:
            cap.release()

    def clock(frame: int) -> str:
        return _clock(frame / scan.fps)

    where = ([f"screen @ {clock(sc.first_frame)}" for sc in scan.screens]
             + [f"page {p.index + 1} @ {clock(p.first_frame)}" for p in pages]
             + [f"screen @ {clock(a)}-{clock(b)} (stable overlay)" for a, b in spans[:len(scan.screens)]]
             + [f"pages @ {clock(a)}-{clock(b)} (stable overlay)" for a, b in spans[len(scan.screens):]])
    meta = annotations.read_meta(images, scan.profile, [[] for _ in scan.screens] + [p.systems for p in pages],
                                 runs or None, where=where[:len(images) + len(runs)])
    log.info("Text: capo %s, tempo %s, tuning text %s", meta.capo, meta.tempo, meta.tuning_text)
    return meta


def _slot(page, raw: recognize.RawBar) -> int | None:
    """The RawBar's index in its system's bars (what read_time_signatures and read_bar_numbers key by); None for a
    restored narrow segment, which is not one of them (cr-wp7)."""
    bars = page.systems[raw.system].bars
    return bars.index((raw.x0, raw.x1)) if (raw.x0, raw.x1) in bars else None


def _release(scan, stage: str) -> None:
    """Drop page arrays no later step reads (Gate 3 M3): after the rhythm marks ("ink") every page's ink; after the
    annotations ("text") the late images and the images of pages read_meta does not read; after read_meta ("meta")
    the rest, screens included."""
    meta = {id(p) for p in [p for p in scan.pages if p.systems][:layout.META_TEXT_PAGES]}
    for page in scan.pages:
        if stage == "ink":
            page.ink = None
        elif stage == "text":
            page.late_image = None
            if id(page) not in meta:
                page.image = None
        else:
            page.image = page.ink = page.late_image = None
    if stage == "meta":
        for screen in scan.screens:
            screen.image = None


def _bar_lengths(finals: list, text: _Text) -> list[list[list[float]]]:
    """Per page, per system read, per bar: its length in 16ths for the ring rules - the time signature read at or
    before it in play order, else layout.TIME_SIG (the meter vote needs the marks; architect, WP7)."""
    held = None
    out = []
    for page, _, per in finals:
        page_lengths = []
        for bars in per:
            row = []
            for raw in bars:
                held = text.meters.get((page.index, raw.system, _slot(page, raw)), held)
                num, den = held or layout.TIME_SIG
                row.append(16 * num / den)
            page_lengths.append(row)
        out.append(page_lengths)
    return out


def _rhythm_marks(finals: list[tuple[video.Page, list[recognize.SystemRead], list[list[recognize.RawBar]]]],
                  text: _Text | None = None) -> None:
    """Stems, slashes, stem-only ties and rests of every system into its bars, a RhythmMark on every event (WP5a).

    The stem style is per video (architecture §4.4): a first read of every system without a style gives it, then
    every system is read with it.
    """
    first = [[stems.read_marks(page.ink, r.system) for r in reads] for page, reads, _ in finals]
    style = stems.estimate_style([m for row in first for m in row])
    if style is None:
        log.info("Rhythm marks: no TAB-style stems in this video")
    else:
        log.info("Rhythm marks: stems %s the staff, tips %.2f s from it, %s", style.side, style.tip_s,
                 "starting under their notes" if style.under_note else "starting away from the notes")
    rings = any(e.ringed for _, _, per in finals for bars in per for bar in bars for e in bar.events)
    lengths = _bar_lengths(finals, text or _Text())
    for (page, reads, per), row, page_lengths in zip(finals, first, lengths):
        for read, bars, marks, bar_lens in zip(reads, per, row, page_lengths):
            if style is not None:
                marks = stems.read_marks(page.ink, read.system, style)
            stems.mark_bars(read, bars, marks, bar_lens, rings)
            heads = None
            if style is None and read.system.notation is not None:      # WP5c: durations from the standard staff
                heads = stems.read_notation(page.ink, read.system)
                stems.mark_from_notation(bars, heads, read.system.notation[2])
            if read.system.notation is not None and any(n.tie_dest for bar in bars for e in bar.events
                                                        for n in e.notes):   # WP5: diamond heads over "(n)"
                heads = heads if heads is not None else stems.read_notation(page.ink, read.system)
                stems.mark_heads(bars, heads, read.system.notation[2], page.ink)
            stems.strum_arrows(read, bars, page.ink)
            stems.read_hairpins(read, bars, page.ink)
            stems.read_slides(read, bars, page.ink)
            stems.read_graces(read, bars, page.ink)     # candidates; confirmed by read_hopos or settled back
    events = [e for _, _, per in finals for bars in per for bar in bars for e in bar.events]
    kinds = Counter(e.kind for e in events)
    log.info("Rhythm marks: %d events, %d with a value; %d rests, %d slashes (%d muted), %d stem-only ties",
             len(events), sum(e.mark is not None and e.mark.value is not None for e in events), kinds["rest"],
             kinds["slash"], sum(e.muted for e in events), kinds["tie"])


def set_spans(items: list[tuple[staff.System, list[recognize.RawBar], recognize.SystemRead | None]]) -> None:
    """Hidden barline (architecture §4.2): a bar stands for m bars (m = 2, 3) only if (1) it is m x the median width
    of the other bars of its system (+-SPAN_TOL; the video's modal bar width when the system has no other bar) and
    (2) at every inner boundary x0 + j * width / m a fret column with notes on >= SPAN_COLUMN_STRINGS strings is
    centred within SPAN_COLUMN_TOL * width / m (the column drawn over the barline hides it, mishiranu).

    Args:
        items: (system, its finalized RawBars, its SystemRead for locations) for every system of the video.
    """
    widths = [b - a for sy, _, _ in items for a, b in sy.bars if b > a]
    if not widths:
        return
    bins = Counter(round(math.log(w) / math.log(layout.SPAN_BIN)) for w in widths)
    top = bins.most_common(1)[0][0]
    modal = statistics.median(w for w in widths if round(math.log(w) / math.log(layout.SPAN_BIN)) == top)
    for sy, bars, read in items:
        for k, (a, b) in enumerate(sy.bars):
            sy.span[k] = 1
            sy.span_cuts.pop(k, None)
            others = [r - q for j, (q, r) in enumerate(sy.bars) if j != k]
            unit = statistics.median(others) if others else modal
            m = next((m for m in (2, 3) if abs((b - a) / unit - m) <= layout.SPAN_TOL * m), 1)
            if m == 1:
                continue
            events = [e for bar in bars if bar.x0 == a and bar.x1 == b for e in bar.events if e.kind == "notes"]
            part = (b - a) / m
            hidden = [[e.x for e in events if len(e.notes) >= layout.SPAN_COLUMN_STRINGS
                       and abs(e.x - (a + j * part)) <= layout.SPAN_COLUMN_TOL * part] for j in range(1, m)]
            where = read.at((a + b) / 2) if read is not None else f"x={(a + b) / 2:.0f}"
            if all(hidden):
                sy.span[k] = m
                sy.span_cuts[k] = [min(xs, key=lambda x: abs(x - (a + j * part))) for j, xs in enumerate(hidden, 1)]
                log.info("%s: bar %.2f x the bar width %.0f px with a fret column at the hidden barline; stands for "
                         "%d bars", where, (b - a) / unit, unit, m)
            else:
                log.info("%s: bar %.2f x the bar width %.0f px but no fret column at the expected barline; one bar",
                         where, (b - a) / unit, unit)


def check_ties(raw_pages: list[tuple[video.Page, list[recognize.RawBar]]], scale: float, tape: bool = False) -> None:
    """Architecture §4.6 on the recognised notes, in play order (repeats included): a parenthesised note is a tie
    destination only if the latest earlier note on its string, on this or the directly preceding page, has the same
    fret; otherwise it becomes a ghost note (GP8 prints it "(n)") with a located WARNING (a tie never links across a
    skipped page). One under a diamond staff notehead (RawNote.head, stems.mark_heads) is a harmonic and always a
    ghost note (INFO + one notice); an unsure head is warned and the rule above decides. `tape`: the bars are
    tape.merge's, contiguous on the tape whatever view they were read in (a gap there is warned)."""
    last: dict[int, recognize.RawNote] = {}
    previous = None
    for page, bars in raw_pages:
        if not tape and previous is not None and page.index != previous + 1:
            last.clear()                    # a page without a staff lies between: nothing to tie to
        previous = page.index
        # TODO(WP7): a repeated page re-runs the check, so its first notes may tie to the previous repetition
        for play in range(page.repeat):
            for bar in bars:
                for e in bar.events:
                    for n in e.notes:
                        if n.tie_dest:
                            origin = last.get(n.string)
                            where = recognize.where(page.index, page.t0, e.x, 5 - n.string, scale, bar.system)
                            if n.head == "unsure" and play == 0:     # a kept tie is checked again on a repeat
                                log.warning("%s: [note] staff notehead over parenthesised fret %s is neither clearly "
                                            "a diamond (harmonic) nor an oval; the tie rule decides", where,
                                            "X" if n.dead else n.fret)
                            if n.head == "diamond":     # a harmonic: listed in one notice (_harmonic_notices)
                                log.info("%s: parenthesised fret %s under a diamond notehead (harmonic); written as "
                                         "a ghost note", where, "X" if n.dead else n.fret)
                                n.tie_dest, n.ghost = False, True
                            elif origin is None:
                                log.warning("%s: [note] parenthesised fret %s has no earlier note on its string "
                                            "(or a page between was skipped); written as a ghost note", where,
                                            "X" if n.dead else n.fret)
                                n.tie_dest, n.ghost = False, True
                            elif (origin.fret, origin.dead) != (n.fret, n.dead):
                                log.warning("%s: [note] parenthesised fret %s is not a tie (earlier note %s; "
                                            "harmonic/ghost "
                                            "note?); written as a ghost note", where, "X" if n.dead else n.fret,
                                            "X" if origin.dead else origin.fret)
                                n.tie_dest, n.ghost = False, True
                        last[n.string] = n


def resolve_hopos(bars: list[Bar]) -> None:
    """cr-final m4: a hammer-on / pull-off is written only as an intact pair - HopoOrigin on a note and
    HopoDestination on the next note on its string, struck (not a tied part). When the rhythm merged one of the two
    into another onset (one note per string) or split the origin into tied parts, neither flag is written, with one
    [note] WARNING for the pair."""
    last: dict[int, tuple[Note, int]] = {}
    broken: set[int] = set()        # strings whose origin was just dropped: its destination needs no second WARNING
    for bar_no, bar in enumerate(bars, 1):
        for beat in bar.beats:
            for note in beat.notes:
                origin, origin_bar = last.get(note.string, (None, 0))
                paired = origin is not None and origin.hopo_origin and note.hopo_dest and not note.tie_dest
                if origin is not None and origin.hopo_origin and not paired:
                    log.warning("[note] Bar %d: hammer-on / pull-off from fret %s on string %d has no struck next "
                                "note (merged or tied over by the rhythm); not converted", origin_bar, origin.fret,
                                6 - note.string)
                    origin.hopo_origin = False
                    broken.add(note.string)
                if note.hopo_dest and not paired:
                    if note.string not in broken:
                        log.warning("[note] Bar %d: hammer-on / pull-off to fret %s on string %d has no note it "
                                    "starts from (merged by the rhythm); not converted", bar_no, note.fret,
                                    6 - note.string)
                    note.hopo_dest = False
                if not note.tie_dest:
                    broken.discard(note.string)
                last[note.string] = note, bar_no
    for string, (origin, origin_bar) in last.items():
        if origin.hopo_origin:
            log.warning("[note] Bar %d: hammer-on / pull-off from fret %s on string %d has no struck next note "
                        "(merged or tied over by the rhythm); not converted", origin_bar, origin.fret, 6 - string)
            origin.hopo_origin = False


def resolve_ties(bars: list[Bar]) -> None:
    """Mark the origin of every tie: the most recent earlier note on the same string. Recognised ties were checked by
    `check_ties`; a tie destination still without a same-fret origin here (an origin note dropped by rhythm) is
    written as a ghost note with a WARNING, and so is one whose origin is two or more bars back (a tie crosses at most
    one barline; interstellar's harmonics "(n)" matched a fret 6 bars earlier)."""
    last: dict[int, tuple[Note, int]] = {}
    for bar_no, bar in enumerate(bars, 1):
        for beat in bar.beats:
            for note in beat.notes:
                if note.tie_dest:
                    origin, origin_bar = last.get(note.string, (None, 0))
                    if origin is None:
                        log.warning("[note] Bar %d: tied note on string %d has no earlier note; tie removed, written "
                                    "as a ghost note", bar_no, 6 - note.string)
                        note.tie_dest, note.ghost = False, True
                    elif (origin.fret, origin.dead) != (note.fret, note.dead):
                        log.warning("[note] Bar %d: parenthesised fret %s on string %d is not a tie (earlier note %s; "
                                    "harmonic/ghost note?); written as a ghost note", bar_no,
                                    "X" if note.dead else note.fret, 6 - note.string,
                                    "X" if origin.dead else origin.fret)
                        note.tie_dest, note.ghost = False, True
                    elif origin_bar < bar_no - 1:
                        log.warning("[note] Bar %d: parenthesised fret %s on string %d is not a tie (same fret last "
                                    "played in bar %d; harmonic/ghost note?); written as a ghost note", bar_no,
                                    "X" if note.dead else note.fret, 6 - note.string, origin_bar)
                        note.tie_dest, note.ghost = False, True
                    else:
                        origin.tie_origin = True
                last[note.string] = note, bar_no
