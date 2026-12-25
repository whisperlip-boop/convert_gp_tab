"""Video -> profile and pages (ADR 0003): probe, relative hard-cut detection on the staff-region ink, confirmation by
page masks, screens, repeat count; sliding "tape" videos: views with measured tape offsets (ADR 0007).

Tempo and the final repeat counts come from the bars written per page (pipeline, architecture §4.5); the scan's
repeat is a page-length estimate (annotations use it for in-page text changes).
"""
import collections
import dataclasses
import logging
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import ink, layout, staff

log = logging.getLogger(__name__)

NO_STAFF = "No TAB staff found in this video."


class VideoError(Exception):
    """The video cannot be read or is not a page-turn TAB video (message is user-facing)."""


@dataclass
class VideoProfile:
    width: int
    height: int
    fps: float
    frames: int
    polarity: str                # "light" (light ink on dark) | "dark"
    s: float                     # median TAB line spacing over the probe frames, px
    region: tuple[int, int]      # staff-region rows [top, bottom) used for page-change detection
    glyph_area: float            # median ink px of a fret digit in the scan masks (unit of change thresholds)
    scale: int                   # scan masks are the staff region shrunk by this integer factor
    tab_share: float             # probe frames showing a TAB system
    work_scale: float = 1.0      # k: frames are rescaled by k right after decoding (ADR 0006); sizes above: working px
    notices: list[str] = field(default_factory=list)   # end-of-run notices for the user (ConversionResult, WP7)


@dataclass
class Page:
    index: int                   # TAB pages only, 0-based, in time order
    first_frame: int
    last_frame: int              # inclusive
    t0: float                    # boundary times, s
    t1: float
    repeat: int                  # times this page plays (>= 1)
    image: np.ndarray | None     # BGR, representative frame (None once the conversion no longer needs it)
    ink: np.ndarray | None       # bool, AND of the ink masks of up to 3 frames of the page (None once released)
    systems: list[staff.System] = field(default_factory=list)
    text_change: int | None = None          # frame from which the text bands differ (chords/strokes changed in-page)
    late_image: np.ndarray | None = None    # a frame at/after text_change
    shift: float = 0.0           # tape mode: measured slide from the previous view, working px (0 for the first)
    offset: float = 0.0          # tape mode: tape x of this view's left edge, working px (sum of the shifts)
    cursor: tuple[tuple[float, float], tuple[float, float]] | None = None   # first/last cursor sighting: (s, working x)


@dataclass
class Screen:
    """A segment without a TAB system (title, intro, outro): only its text is read."""
    first_frame: int
    last_frame: int
    image: np.ndarray


@dataclass
class VideoScan:
    pages: list[Page]
    fps: float
    median_page_frames: float    # median length of interior TAB pages
    profile: VideoProfile | None = None
    cuts: list[int] = field(default_factory=list)       # first frame of every segment after the first
    screens: list[Screen] = field(default_factory=list)
    slides: int = 0              # consecutive page pairs that are horizontal shifts of each other
    moving_line: bool = False    # a full-height line moved inside a page (playback cursor)
    decode_seconds: float = 0.0
    frames_decoded: int = 0      # < profile.frames when the decode stopped early (WARNING; shown in the summary, WP7)
    notices: list[str] = field(default_factory=list)   # end-of-run notices (small notation, ADR 0006 §4; WP7)
    path: Path | None = None     # the video read (capo/tempo text from frame runs, WP7)
    tape: bool = False           # >= TAPE_SLIDES slides: the pages are overlapping views of a tape (ADR 0007)
    cursor_speed: float | None = None   # median speed of the moving cursor, working px/s (None: no cursor)


def _open(path: Path) -> tuple[cv2.VideoCapture, int, int, float, int]:
    if not Path(path).is_file():
        log.error("Video file not found: %s", path)
        raise VideoError(f"Video file not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", path)
        raise VideoError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps > 0:                     # 0, negative or NaN
        cap.release()
        raise VideoError(f"Video has no frame rate: {path}")
    log.info("Video %s: %dx%d, %.3f fps, %d frames", path, w, h, fps, total)
    return cap, w, h, fps, total


def region_mask(frame: np.ndarray, profile: VideoProfile) -> np.ndarray:
    """Ink mask of the staff region at the scan scale (ADR 0003 step 2)."""
    return _region(frame, profile)[0]


def _region(frame: np.ndarray, profile: VideoProfile) -> tuple[np.ndarray, np.ndarray]:
    """Scan-scale ink mask of the staff region and its polarity-normalised grey (int16)."""
    r0, r1 = profile.region
    q = profile.scale
    crop = frame[r0:r0 + (r1 - r0) // q * q, :frame.shape[1] // q * q]
    if q > 1:
        crop = cv2.resize(crop, (crop.shape[1] // q, crop.shape[0] // q), interpolation=cv2.INTER_AREA)
    return _scan_mask(crop, profile)


def _scan_mask(crop: np.ndarray, profile: VideoProfile) -> tuple[np.ndarray, np.ndarray]:
    gray = ink.normalise(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), profile.polarity).astype(np.int16)
    return ink.ink_mask(crop, profile.polarity, profile.s / profile.scale), gray


def _scan_region(frame: np.ndarray, profile: VideoProfile) -> tuple[np.ndarray, np.ndarray]:
    """_region of a frame as decoded. With k != 1 the staff strip is cut from the decoded frame and resized once to
    the scan size instead of rescaling the whole frame to working size first (marlboro, k 1.875: 5.3 + 5.1 ms per
    frame -> one small resize); k = 1 (every Phase 1 video) is _region itself."""
    k = profile.work_scale
    if k == 1.0:
        return _region(frame, profile)
    r0, r1 = profile.region
    q = profile.scale
    h = (r1 - r0) // q * q
    w = int(round(frame.shape[1] * k)) // q * q
    a, b = int(r0 / k), min(frame.shape[0], int(np.ceil((r0 + h) / k)))
    crop = cv2.resize(frame[a:b, :min(frame.shape[1], int(np.ceil(w / k)))], (w // q, h // q),
                      interpolation=cv2.INTER_AREA)
    return _scan_mask(crop, profile)


def _change(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray],
            s: float) -> tuple[np.ndarray, int | None]:
    """Ink pixels that changed between two scan frames *and* whose grey changed by >= INK_MIN, without the columns of
    a moving playback cursor; and the cursor's column in `a` (None if none). Re-encoding at keyframes flips mask
    pixels near the ink threshold by a few grey levels (chauchau: 11-20 digit areas, all removed by this gate); a page
    turn changes real strokes (smallest summer turn: 7 digit areas after the gate). marlboro's faint 1-px cursor
    changes a few pixels per column (<= 24 of 75 rows), enough for a false cut every ~30 frames if kept. `s`: scan px."""
    out = (a[0] ^ b[0]) & (np.abs(a[1] - b[1]) >= layout.INK_MIN)
    cols, x = _moving_line(a[1] - b[1], s)
    if cols is not None:
        out[:, cols] = False
    return out, x


def _moving_line(d: np.ndarray, s: float) -> tuple[np.ndarray | None, int | None]:
    """Columns (widened by 1) of a thin full-height line that moved between two scan frames, from their grey
    difference `d` (a - b, ink bright) minus its local mean over CURSOR_BG_S s of columns (marlboro's glowing
    background brightens or darkens whole stretches of columns at once): columns where >= CURSOR_PART of the rows
    change by >= CURSOR_GREY one way, at least one of them over >= CURSOR_HEIGHT of the rows, in at most CURSOR_MAX_W_S
    s of columns (its old and new position; a page turn changes far more). Over a barline or a fret column the line
    changes only the rest of its column (marlboro 1208: 53 of 75 rows), hence the partial columns. Also the column the
    line moved to (brighter in `a`), None if only its old position was seen."""
    h = d.shape[0]
    f = d.astype(np.float32)
    ridge = f - cv2.blur(f, (ink.odd(layout.CURSOR_BG_S * s), 1))
    up_n = np.count_nonzero(ridge >= layout.CURSOR_GREY, axis=0)
    down_n = np.count_nonzero(ridge <= -layout.CURSOR_GREY, axis=0)
    up = up_n >= layout.CURSOR_PART * h
    cols = up | (down_n >= layout.CURSOR_PART * h)
    n = int(np.count_nonzero(cols))
    if not n or n > layout.CURSOR_MAX_W_S * s or max(up_n.max(), down_n.max()) < layout.CURSOR_HEIGHT * h:
        return None, None
    wide = cols.copy()
    wide[1:] |= cols[:-1]                       # the line's partly covered neighbour columns
    wide[:-1] |= cols[1:]
    x = int(round(float(np.mean(np.nonzero(up)[0])))) if up.any() else None
    return wide, x


def probe(path: Path) -> VideoProfile:
    """Sample PROBE_FRAMES evenly spaced frames: polarity, s, staff region, digit area (ADR 0003 step 1).

    Args:
        path: Video file.

    Returns:
        The video profile.

    Raises:
        VideoError: The video cannot be read, or fewer than PROBE_MIN_TAB of the probe frames show a TAB system.
    """
    started = time.perf_counter()
    cap, w, h, fps, total = _open(path)
    try:
        measured = _measure(cap, total) if total > 0 else []
        if len(measured) < layout.PROBE_FRAMES:   # count missing or wrong (MKV/WebM/VFR): count by reading
            counted = _count(cap)
            log.warning("[page] Video reports %d frames but %d of %d probe seeks decoded; counted %d frames",
                        total, len(measured), layout.PROBE_FRAMES, counted)
            total = counted
            measured = _measure(cap, total)
        if not measured:
            raise VideoError(f"No frames could be decoded from {path}")
        votes = collections.Counter(m[1] for m in measured if m[1])
        if not votes:
            log.warning("[page] Probe: no TAB system in %d frames", len(measured))
            raise VideoError(NO_STAFF)
        polarity = votes.most_common(1)[0][0]
        tab = [m for m in measured if m[1] == polarity and m[2]]
        k = 1.0
        if tab:
            native_s = float(statistics.median(s for m in tab for s in m[2]))
            if native_s > layout.WORK_S_MAX:        # large notation: work at s ~ WORK_S_TARGET (ADR 0006)
                k = max(layout.WORK_SCALE_MIN, layout.WORK_S_TARGET / native_s)
                log.info("Probe: native s %.2f px > %d; frames are downscaled by %.3f", native_s, layout.WORK_S_MAX, k)
            elif native_s < layout.WORK_S_MIN:      # small notation: upscale to s ~ WORK_S_TARGET (ADR 0006 §5) ...
                k = max(1.0, min(layout.WORK_S_TARGET / native_s, (layout.WORK_MAX_PIXELS / (w * h)) ** 0.5))
                log.info("Probe: native s %.2f px < %g; frames are upscaled by %.3f (at most %d px)", native_s,
                         layout.WORK_S_MIN, k, layout.WORK_MAX_PIXELS)   # ... within WORK_MAX_PIXELS
        # A probe frame counts as TAB when find_systems succeeds with the majority polarity (also on a frame whose own
        # polarity vote differed). A frame with no 6-line group under either polarity (own vote None) cannot, and a
        # majority-polarity frame was measured already; only the others are read again.
        # (index, frame or None, systems): only frames that are alive anyway (native = working, k = 1) are kept; an
        # upscaled or downscaled copy is dropped after find_systems (cr-frets WP2.2: 24 x 25 MB at k = 2)
        found: list[tuple[int, np.ndarray | None, list[staff.System]]] = []
        failed = 0
        size: tuple[int, int] | None = None     # working (h, w), from the first worked frame (cr-frets)
        for idx, own, spacings, kept in measured:
            if own is None or (own == polarity and not spacings):
                continue
            raw = kept if kept is not None and k == 1.0 else _read_at(cap, idx)
            if raw is None:                     # the re-seek failed: the frame counts as not decoded (cr-frets)
                failed += 1
                continue
            frame = _work(raw, k)
            size = size or frame.shape[:2]
            if systems := staff.find_systems(frame, polarity):
                found.append((idx, frame if frame is kept else None, systems))
        if size is not None:
            h, w = size
    finally:
        cap.release()
    if failed:
        log.warning("[page] Probe: %d frames could not be read again; counted as not decoded", failed)
    if failed == len(measured):
        raise VideoError(f"The frames of {path} could not be read again while checking the video.")
    share = len(found) / (len(measured) - failed)
    log.info("Probe: TAB system on %d of %d frames (%.0f %%), polarity %s", len(found), len(measured), 100 * share,
             polarity)
    if share < layout.PROBE_MIN_TAB:
        raise VideoError(NO_STAFF)
    s = float(statistics.median(sy.s for _, _, systems in found for sy in systems))
    top = min(sy.string_y[0] for _, _, systems in found for sy in systems) - layout.REGION_S * s
    bottom = max(sy.string_y[-1] for _, _, systems in found for sy in systems) + layout.REGION_S * s
    region = (max(0, int(top)), min(h, int(np.ceil(bottom)) + 1))
    scale = max(1, int(s // layout.SCAN_S_PX))
    profile = VideoProfile(w, h, fps, total, polarity, s, region, 0.0, scale, share, k)
    native_s = s / k
    if native_s < layout.WORK_S_MIN:              # ADR 0006 §4: warned once and repeated at the end of the run
        notice = (f"Notation is small (line spacing {native_s:.1f} px, below {layout.WORK_S_MIN:g}); some fret numbers "
                  "may be misread without a warning. Use a higher-resolution video if possible.")
        log.warning("[page] %s", notice)
        profile.notices.append(notice)
    areas = _probe_digit_areas(path, found, profile)
    if areas:
        profile.glyph_area = float(statistics.median(areas))
    else:
        profile.glyph_area = layout.GLYPH_FALLBACK_S2 * (s / scale) ** 2
        log.warning("[page] Probe: no fret digit measured; digit area set to %.0f px", profile.glyph_area)
    log.info("Profile: polarity %s, s %.2f px, region rows %d-%d, scan scale 1/%d, digit area %.0f px (%d digits), "
             "working scale k %.3f (%dx%d), probe %.1f s", polarity, s, *region, scale, profile.glyph_area, len(areas),
             k, w, h, time.perf_counter() - started)
    return profile


def _probe_digit_areas(path: Path, found: list[tuple[int, np.ndarray | None, list[staff.System]]],
                       profile: VideoProfile) -> list[int]:
    """Digit ink areas of the TAB probe frames, one working frame alive at a time (frames not kept are read again)."""
    areas: list[int] = []
    cap = None
    try:
        for idx, frame, systems in found:
            if frame is None:
                cap = cap or cv2.VideoCapture(str(path))
                raw = _read_at(cap, idx)
                if raw is None:
                    log.warning("[page] Probe: frame %d could not be read again for the digit size; skipped", idx)
                    continue
                frame = _work(raw, profile.work_scale)
            areas += _digit_areas(region_mask(frame, profile), systems, profile)
    finally:
        if cap is not None:
            cap.release()
    return areas


def _work(frame: np.ndarray, k: float) -> np.ndarray:
    """Frame at working scale (ADR 0006): INTER_AREA downscale for k < 1, INTER_CUBIC upscale for k > 1 (§5);
    k = 1 returns the frame itself."""
    if k == 1.0:
        return frame
    h, w = frame.shape[:2]
    method = cv2.INTER_AREA if k < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(frame, (int(round(w * k)), int(round(h * k))), interpolation=method)


def _working(frame: np.ndarray, profile: VideoProfile) -> np.ndarray:
    """A buffered frame at working scale: buffered frames are kept at working size when the video is downscaled and
    as decoded when it is upscaled (cr-p2 M3: whichever is smaller), so only the latter is rescaled here."""
    return _work(frame, profile.work_scale) if profile.work_scale > 1.0 else frame


def _read_at(cap: cv2.VideoCapture, index: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def _measure(cap: cv2.VideoCapture, total: int) -> list[tuple[int, str | None, list[float], np.ndarray | None]]:
    """PROBE_FRAMES evenly spaced frames, one at a time at native size: (index, polarity, TAB line spacings, frame).
    The frame is kept only if all its spacings are within WORK_S_MIN..WORK_S_MAX (it is then already a working
    frame); other notation is re-read and rescaled once k is known, so no list of native 4K frames exists."""
    out = []
    for k in range(layout.PROBE_FRAMES):
        index = int((k + 0.5) * total / layout.PROBE_FRAMES)
        frame = _read_at(cap, index)
        if frame is None:
            continue
        polarity = staff.detect_polarity(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        spacings = [sy.s for sy in staff.find_systems(frame, polarity)] if polarity else []
        keep = frame if spacings and layout.WORK_S_MIN <= min(spacings) and max(spacings) <= layout.WORK_S_MAX else None
        out.append((index, polarity, spacings, keep))
    return out


def _count(cap: cv2.VideoCapture) -> int:
    """Frames of the video, counted by reading it (only when the container's count is missing or wrong)."""
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    n = 0
    while cap.grab():
        n += 1
    return n


def _digit_areas(mask: np.ndarray, systems: list[staff.System], profile: VideoProfile) -> list[int]:
    """Ink areas of digit-sized components on the string lines of one scan mask (architecture §4.3 sizes)."""
    s = profile.s / profile.scale
    m = mask.astype(np.uint8)
    lines = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, ink.odd(0.8 * s)), np.uint8))
    stems = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ink.odd(1.2 * s), 1), np.uint8))
    marks = (m > 0) & (lines == 0) & (stems == 0)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    ys = [(y - profile.region[0]) / profile.scale for sy in systems for y in sy.string_y]
    out = []
    for k in range(1, n):
        _, _, cw, ch, area = stats[k]
        if 0.45 * s <= ch <= 1.05 * s and cw <= 1.0 * s and min(abs(centroids[k][1] - y) for y in ys) <= 0.55 * s:
            out.append(int(area))
    return out


def scan(path: Path, progress: Callable[[float, str], None], profile: VideoProfile | None = None) -> VideoScan:
    """Decode the whole video once and split it into TAB pages and screens at hard cuts (ADR 0003).

    Args:
        path: Video file.
        progress: Called with (fraction 0..1 of the scan, message) every 48 frames.
        profile: From `probe`; probed here when None.

    Returns:
        The TAB pages in order with times and repeat estimates, plus screens and cut frames; for a tape video
        (>= TAPE_SLIDES slides, ADR 0007) the pages are its views with their measured shifts and tape offsets.

    Raises:
        VideoError: The video cannot be read or holds no TAB page.
    """
    if profile is None:
        profile = probe(path)
    started = time.perf_counter()
    cap, _, _, fps, _ = _open(path)
    try:
        segments, cuts, moving, slides, decoded, shifts = _segments(cap, profile.frames, profile, progress)
    finally:
        cap.release()
    decode = time.perf_counter() - started
    if not segments:
        raise VideoError(f"No frames could be decoded from {path}")
    log.debug("Cut candidates after merging (%d): %s", len(cuts), " ".join(map(str, cuts)))
    log.info("Decode: %d frames in %.1f s (%.1f ms/frame)", segments[-1].last + 1, decode,
             1000 * decode / max(1, segments[-1].last + 1))

    speeds = [seg.cursor_speed for seg in segments if seg.cursor_speed is not None]
    pages, screens = _classify(segments, profile)
    del segments
    cuts = sorted(p.first_frame for p in pages + screens)[1:]
    log.info("Cuts after transitions (%d): %s", len(cuts), " ".join(map(str, cuts)))
    if not pages:
        raise VideoError(NO_STAFF)
    lengths = [p.last_frame - p.first_frame + 1 for p in pages]
    interior = lengths[1:-1] or lengths
    median = float(statistics.median(interior))
    tape = slides >= layout.TAPE_SLIDES
    for i, page in enumerate(pages):
        n = lengths[i]
        if tape:                                # views of a tape play once; their lengths say nothing (ADR 0007 §6)
            pass
        elif 0 < i < len(pages) - 1 and n / median >= layout.REPEAT_GAP_RATIO:
            page.repeat = round(n / median)     # an estimate; the pipeline decides from the page's beats
            log.info("Page %d (frames %d-%d) is %.1fx the median page length (repeat estimate %d)",
                     i + 1, page.first_frame, page.last_frame, n / median, page.repeat)
        elif i in (0, len(pages) - 1) and n > layout.HELD_PAGE_RATIO * median:
            log.warning("[page] Page %d (frames %d-%d, %.2f s) is held %.1fx the median page length; emitted once",
                        i + 1, page.first_frame, page.last_frame, n / fps, n / median)
        log.info("Page %d: frames %d-%d (%.2f-%.2f s), repeat %d, systems %d, bars %s", i + 1, page.first_frame,
                 page.last_frame, page.t0, page.t1, page.repeat, len(page.systems),
                 [len(sy.bars) for sy in page.systems])
    for sc in screens:
        log.info("Screen: frames %d-%d (%.2f-%.2f s)", sc.first_frame, sc.last_frame, sc.first_frame / fps,
                 (sc.last_frame + 1) / fps)
    speed = float(statistics.median(speeds)) if speeds else None
    if speed is not None:
        log.info("Moving cursor: %.1f working px/s (median of %d pages)", speed, len(speeds))
    if tape:
        slides = _tape_offsets(pages, shifts, profile, speed)
    log.info("Video scan: %d %s, %d screens in %.1f s", len(pages), "tape views" if tape else "pages", len(screens),
             time.perf_counter() - started)
    return VideoScan(pages, fps, median, profile, cuts, screens, slides, moving, decode, decoded,
                     list(profile.notices), Path(path), tape=tape, cursor_speed=speed)


def _tape_offsets(pages: list[Page], shifts: list[float], profile: VideoProfile,
                  speed: float | None = None) -> int:
    """Tape mode (ADR 0007 §2): each view's shift from the previous one, measured on the page ink masks (staff lines
    removed) within +- TAPE_SHIFT_TOL of the modal slide shift, and its tape offset O_k = sum of the shifts. A pair that
    does not match there is searched at every shift (marlboro's last slide moves 56 native px: the tape's end reaches
    the right edge). The shift is confirmed, not only maximised (cr-p2 M1): of the IoU maxima that tie with the best,
    only those whose bar lines coincide in the overlap remain, and a remaining tie (content repeating every bar) is
    broken by the cursor's continuity across the slide, else WARNed. A view that matches nowhere (IoU < SLIDE_IOU) is
    placed right after the previous one on the tape, with a WARNING.

    Returns:
        The number of views that continue the previous view by a slide (VideoScan.slides in tape mode).
    """
    modal = float(statistics.median(shifts))
    lo, hi = int(modal * (1 - layout.TAPE_SHIFT_TOL)), int(np.ceil(modal * (1 + layout.TAPE_SHIFT_TOL)))
    log.info("Tape mode: %d slides seen, modal shift %.0f working px (%.0f native); shifts measured in %d-%d",
             len(shifts), modal, modal / profile.work_scale, lo, hi)
    r0, r1 = profile.region                     # working rows
    slides = 0
    marks = _notation(pages[0].ink[r0:r1], profile.s)
    for prev, page in zip(pages, pages[1:]):
        before, marks = marks, _notation(page.ink[r0:r1], profile.s)
        w = marks.shape[1]
        cands = _shift_candidates(before, marks, lo, hi, profile.s)
        where = "the modal range"
        if not cands or cands[0][1] < layout.SLIDE_IOU:
            cands = _shift_candidates(before, marks, 0, int((1 - layout.SLIDE_MIN_SHIFT_W) * w), profile.s)
            where = "a search over all shifts"
        if cands and cands[0][1] >= layout.SLIDE_IOU:
            confirmed = [c for c in cands if _barlines_agree(prev, page, c[0], profile.s)] or cands
            shift = _choose_shift(confirmed, prev, page, speed, profile.s)
            iou = dict(cands)[shift]
            slides += 1
            page.shift = float(shift)
            log.info("View %d (frames %d-%d): shift %d working px (%.1f native), IoU %.2f, from %s", page.index + 1,
                     page.first_frame, page.last_frame, shift, shift / profile.work_scale, iou, where)
        else:
            shift, iou = cands[0] if cands else (0, 0.0)
            page.shift = float(w)
            log.warning("[page] View %d (frames %d-%d, %.2f s) does not continue view %d by a slide (best IoU %.2f at "
                        "%d px); placed after it on the tape", page.index + 1, page.first_frame, page.last_frame,
                        page.t0, page.index, iou, shift)
        page.offset = prev.offset + page.shift
    return slides


def _shift_candidates(a: np.ndarray, b: np.ndarray, lo: int, hi: int, s: float) -> list[tuple[int, float]]:
    """(shift, IoU) of the local IoU maxima in lo..hi that tie with the best (within TAPE_SHIFT_TIE), at least 1 s
    apart, best first: one entry unless the content repeats (cr-p2 M1: a riff every bar ties at every bar pitch)."""
    w = a.shape[1]
    ds = list(range(max(0, lo), min(hi, w - 1) + 1))
    if not ds:
        return []
    curve = []
    for d in ds:
        union = np.count_nonzero(a[:, d:] | b[:, :w - d])
        curve.append(np.count_nonzero(a[:, d:] & b[:, :w - d]) / union if union else 0.0)
    best = max(curve)
    peaks = [(ds[i], curve[i]) for i in range(len(ds)) if curve[i] >= best - layout.TAPE_SHIFT_TIE
             and (i == 0 or curve[i] >= curve[i - 1]) and (i + 1 == len(ds) or curve[i] >= curve[i + 1])]
    out: list[tuple[int, float]] = []
    for d, v in sorted(peaks, key=lambda c: (-c[1], c[0])):
        if all(abs(d - e) >= s for e, _ in out):
            out.append((d, float(v)))
    return out


def _barlines_agree(prev: Page, page: Page, d: int, s: float) -> bool:
    """The bar lines of `prev` inside the overlap fall on bar lines of `page` when shifted by d (within TAPE_DUP_S);
    true when the overlap holds none."""
    if not prev.systems or not page.systems:
        return True
    mine = [(a + b) / 2 - d for a, b in prev.systems[0].barlines if (a + b) / 2 >= d]
    theirs = [(a + b) / 2 for a, b in page.systems[0].barlines]
    return all(any(abs(x - y) <= layout.TAPE_DUP_S * s for y in theirs) for x in mine)


def _choose_shift(cands: list[tuple[int, float]], prev, page, speed: float | None, s: float) -> int:
    """The shift among tied candidates: the one that keeps the cursor continuous across the slide (its tape x at the
    start of `page` = at the end of `prev` + speed x the time between), within half the candidates' spacing; else the
    best IoU with a [page] WARNING naming the candidates (lead: never guess silently)."""
    if len(cands) == 1:
        return cands[0][0]
    if speed is not None and prev.cursor is not None and page.cursor is not None:
        (t_last, x_last), (t_first, x_first) = prev.cursor[1], page.cursor[0]
        want = x_last + speed * (t_first - t_last) - x_first
        ranked = sorted(cands, key=lambda c: abs(c[0] - want))
        spacing = min(abs(a[0] - b[0]) for a in cands for b in cands if a is not b)
        if abs(ranked[0][0] - want) <= spacing / 2:
            log.info("View %d: shift %d px chosen of %s by the cursor's continuity (expected %.0f)", page.index + 1,
                     ranked[0][0], [d for d, _ in cands], want)
            return ranked[0][0]
    log.warning("[page] View %d (frames %d-%d, %.2f s): slide %d: shift ambiguous by about one bar (%s px tie); %d "
                "px used", page.index + 1, page.first_frame, page.last_frame, page.t0, page.index,
                " or ".join(str(d) for d, _ in cands), cands[0][0])
    return cands[0][0]


def _notation(mask: np.ndarray, s: float) -> np.ndarray:
    """Ink without staff lines (they match at every shift): horizontal runs >= 0.8 s are removed."""
    u = mask.astype(np.uint8)
    return (u > 0) & (cv2.morphologyEx(u, cv2.MORPH_OPEN, np.ones((1, ink.odd(0.8 * s)), np.uint8)) == 0)


@dataclass
class _Segment:
    first: int
    last: int
    image: np.ndarray            # representative frame (middle of the segment)
    region: np.ndarray           # AND of scan masks at PAGE_SAMPLE_POS
    systems: list[staff.System]  # TAB systems of the image; empty for screens and transitions
    ink: np.ndarray | None       # full-size ink AND at PAGE_SAMPLE_POS (TAB segments only)
    cursor_steps: int
    text_change: int | None = None
    late_image: np.ndarray | None = None
    animated: bool = False       # cut-size changes in the frames just before this segment's cut (slide motion)
    tab_seen: bool = False       # some part of the segment showed a TAB system (WARNING if it ends as a screen)
    cursor_speed: float | None = None   # working px/s of a moving cursor (_PageBuffer.speed)
    cursor: tuple[tuple[float, float], tuple[float, float]] | None = None   # _PageBuffer.sightings


class _PageBuffer:
    """Frames of the segment being decoded: packed masks of all, images of every few (at the smaller of decoded and
    working size: as decoded for an upscaled video - marlboro's x1.88 frames are 3.5x larger -, at working size for a
    downscaled one), cursor track."""
    IMAGE_STEP = 8
    MAX_IMAGES = 16              # long pages keep every 16th, 32nd, ... frame instead (memory)

    def __init__(self, first: int, animated: bool = False) -> None:
        self.first = first
        self.animated = animated
        self.n = 0
        self.region: list[np.ndarray] = []
        self.images: dict[int, np.ndarray] = {}
        self.step = self.IMAGE_STEP
        self.cursor_x: int | None = None
        self.cursor_steps = 0
        self.track: list[tuple[int, int]] = []   # (frame offset, x) of the first and the latest cursor sighting
        self.counts: list[int] = []               # staff-region ink pixels per frame (fade test of cursor pages)

    def add(self, frame: np.ndarray, region: np.ndarray, cursor_x: int | None) -> None:
        if self.n % self.step == 0:
            self.images[self.n] = frame
            if len(self.images) > self.MAX_IMAGES:
                self.step *= 2
                self.images = {k: v for k, v in self.images.items() if k % self.step == 0}
        self.region.append(np.packbits(region))
        self.counts.append(int(np.count_nonzero(region)))
        if cursor_x is not None:
            if self.cursor_x is not None and cursor_x > self.cursor_x:
                self.cursor_steps += 1
            self.cursor_x = cursor_x
            self.track = self.track[:1] + [(self.n, cursor_x)]
        self.n += 1

    def _span(self) -> tuple[int, int]:
        """Frame offsets [lo, hi) the page is sampled from: all frames; on a page with a moving cursor only the first to
        the last frame whose staff-region ink is >= CURSOR_FADE_KEEP of the page's 90th percentile (marlboro's last
        view fades to black over its second half; its spread samples lost 99 % of the staff)."""
        if self.cursor_steps < layout.CURSOR_STEPS:
            return 0, self.n
        counts = np.asarray(self.counts)
        kept = np.flatnonzero(counts >= layout.CURSOR_FADE_KEEP * np.percentile(counts, 90))
        return int(kept[0]), int(kept[-1]) + 1

    def _picks(self, profile: VideoProfile, lo: int, hi: int) -> list[int]:
        """Frame offsets in [lo, hi) whose masks are ANDed: PAGE_SAMPLE_POS; on a page with a moving cursor they are
        spread to max(CURSOR_SAMPLE_GAP of the page, CURSOR_SAMPLE_S) apart, so the cursor is elsewhere in each (ADR
        0007 §5)."""
        n = hi - lo
        if self.cursor_steps < layout.CURSOR_STEPS:
            return sorted({lo + min(n - 1, int(f * n)) for f in layout.PAGE_SAMPLE_POS})
        gap = max(layout.CURSOR_SAMPLE_GAP * n, layout.CURSOR_SAMPLE_S * profile.fps)
        mid = lo + layout.PAGE_SAMPLE_POS[len(layout.PAGE_SAMPLE_POS) // 2] * n
        return sorted({min(hi - 1, max(lo, int(round(mid + j * gap)))) for j in (-1, 0, 1)})

    def sightings(self, profile: VideoProfile) -> tuple[tuple[float, float], tuple[float, float]] | None:
        """First and latest cursor sighting as (time s, working x), None without a moving cursor."""
        if self.speed(profile) is None:
            return None
        (n0, x0), (n1, x1) = self.track
        return (((self.first + n0) / profile.fps, x0 * profile.scale),
                ((self.first + n1) / profile.fps, x1 * profile.scale))

    def speed(self, profile: VideoProfile) -> float | None:
        """The cursor's speed in working px/s (first to latest sighting), None without a moving cursor."""
        if self.cursor_steps < layout.CURSOR_STEPS or len(self.track) < 2 or self.track[1][0] <= self.track[0][0]:
            return None
        (n0, x0), (n1, x1) = self.track
        return (x1 - x0) * profile.scale / (n1 - n0) * profile.fps

    def close(self, region_shape: tuple[int, int], profile: VideoProfile) -> _Segment:
        lo, hi = self._span()
        picks = self._picks(profile, lo, hi)
        region = np.ones(region_shape, bool)
        for k in picks:
            region &= _unpack(self.region[k], region_shape)
        mid = lo + min(hi - lo - 1, int(layout.PAGE_SAMPLE_POS[len(layout.PAGE_SAMPLE_POS) // 2] * (hi - lo)))
        mid_key = min(self.images, key=lambda k: abs(k - mid))
        image = _working(self.images[mid_key], profile)
        keys = sorted({min(self.images, key=lambda k, p=p: abs(k - p)) for p in picks})
        frames = None
        if self.cursor_steps >= layout.CURSOR_STEPS and len(keys) > 1:
            # a page with a moving cursor: its image (read for staff and text) is the per-pixel median of the AND
            # samples (>= 1 s apart: the cursor is elsewhere in each) - the static notation stays at its brightness,
            # the cursor crossing a mark goes (qa-glyph F-P24g: marlboro bar 62's open box merged with the cursor on
            # the middle frame; a minimum thinned marlboro's 4/4 below the reader's confidence)
            frames = [_working(self.images[k], profile) for k in keys]
            if len(frames) == 3:                # median of three in uint8 (np.median holds float64 copies)
                a, b, c = frames
                image = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
        # Everything later stages read is computed now, so a closed segment keeps one frame and two full-size masks
        # instead of its sample frames (summer 65 pages peaked at 884 MiB, qa-staff).
        systems = staff.find_systems(image, profile.polarity)
        # TAB evidence also from the staff region: >= 5 rows of line-length ink (no system measured on the image)
        lines = int(np.count_nonzero(region.mean(axis=1) >= layout.LINE_MIN_W))
        tab_seen = bool(systems) or lines >= 5
        if self.n / profile.fps < layout.MIN_PAGE_SECONDS:
            systems = []                        # a transition, unless it merges into a page (finish)
        ink_and = None
        if systems:
            samples = frames or [image if k == mid_key else _working(self.images[k], profile) for k in keys]
            ink_and = _page_ink(samples, systems, self.first, self.first + self.n - 1, profile)
        change = _text_change(self.images, self.n, profile)
        return _Segment(self.first, self.first + self.n - 1, image, region, systems, ink_and,
                        self.cursor_steps, None if change is None else self.first + change,
                        None if change is None else _working(self.images[change], profile), self.animated,
                        tab_seen, self.speed(profile), self.sightings(profile))


def _bands(frame: np.ndarray, profile: VideoProfile) -> tuple[np.ndarray, np.ndarray]:
    """Scan-scale ink mask and grey of the text bands: TEXT_BAND_S above and below the cut region (chord names,
    strokes, lyrics), stacked."""
    r0, r1 = profile.region
    band = int(round(layout.TEXT_BAND_S * profile.s))
    parts = [frame[max(0, r0 - band):r0], frame[r1:min(frame.shape[0], r1 + band)]]
    out = [_region(p, dataclasses.replace(profile, region=(0, p.shape[0])))
           for p in parts if p.shape[0] >= profile.scale]
    if not out:
        return np.zeros((0, 1), bool), np.zeros((0, 1), np.int16)
    return np.vstack([m for m, _ in out]), np.vstack([g for _, g in out])


def _text_change(images: dict[int, np.ndarray], n: int, profile: VideoProfile) -> int | None:
    """Offset (a stored frame) from which the text bands differ from the page's first third by >= TEXT_CHANGE_GLYPHS
    digit areas (grey-gated) and keep differing; None if the last third does not differ (ADR 0003 §10).
    Resolution: the stored-frame step (8 frames on pages up to 128 frames). `images` as buffered (see _working)."""
    keys = sorted(images)
    first = [k for k in keys if k < n / 3]
    last = [k for k in keys if k >= 2 * n / 3]
    if not first or not last:
        return None
    bands = {k: _bands(_working(images[k], profile), profile) for k in keys}
    base = np.logical_and.reduce([bands[k][0] for k in first])
    grey = bands[first[len(first) // 2]][1]
    limit = layout.TEXT_CHANGE_GLYPHS * profile.glyph_area

    def differs(mask: np.ndarray, g: np.ndarray) -> bool:
        return int(np.count_nonzero((base ^ mask) & (np.abs(g - grey) >= layout.INK_MIN))) >= limit

    late_and = np.logical_and.reduce([bands[k][0] for k in last])
    if not differs(late_and, bands[last[len(last) // 2]][1]):
        return None
    onset = None
    for k in keys:
        if k <= first[-1]:
            continue
        if differs(*bands[k]):
            onset = k if onset is None else onset
        else:
            onset = None
    return onset


def _unpack(packed: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.unpackbits(packed, count=shape[0] * shape[1]).reshape(shape).astype(bool)


def _segments(cap: cv2.VideoCapture, total: int, profile: VideoProfile, progress: Callable[[float, str], None]
              ) -> tuple[list[_Segment], list[int], bool, int, int, list[float]]:
    """Single decoding pass: cut candidates (change >= CUT_GLYPHS digit areas that persists PERSIST_S; a moving
    cursor's columns do not count), merge of near-identical neighbours, slides.

    Returns:
        Segments in time order, cut frames, whether a moving line was seen, slides seen, frames decoded, and the
        coarse shift of each slide (working px).
    """
    k = max(3, int(round(layout.PERSIST_S * profile.fps)))
    cut_min = layout.CUT_GLYPHS * profile.glyph_area
    merge_max = layout.MERGE_GLYPHS * profile.glyph_area
    recent: deque[tuple[int, np.ndarray, tuple[np.ndarray, np.ndarray], int, int | None]] = deque()
    before: deque[int] = deque(maxlen=k)        # changes of the frames settled just before (slide motion test)
    segments: list[_Segment] = []
    cuts: list[int] = []
    page = _PageBuffer(0)
    shape: tuple[int, int] | None = None   # scan mask shape
    prev = None
    slides = 0
    shifts: list[float] = []
    s_scan = profile.s / profile.scale
    idx = 0

    def finish(seg: _Segment) -> None:
        nonlocal slides
        if segments:
            last = segments[-1]
            diff = int(np.count_nonzero(last.region ^ seg.region))
            if diff < merge_max:
                log.info("Frames %d-%d merged into the previous segment (page masks differ by %d px < %.0f)",
                         seg.first, seg.last, diff, merge_max)
                cuts.remove(seg.first)
                keep = seg if seg.last - seg.first > last.last - last.first else last
                systems, ink_and = keep.systems, keep.ink
                if not systems and (seg.last - last.first + 1) / profile.fps >= layout.MIN_PAGE_SECONDS:
                    # both parts were too short to be measured when they closed; their samples are gone, so the
                    # page is measured on its one kept image
                    systems = staff.find_systems(keep.image, profile.polarity)
                    if systems:
                        log.warning("[page] Frames %d-%d: page measured on a single frame (two short parts merged)",
                                    last.first, seg.last)
                        ink_and = _page_ink([keep.image], systems, last.first, seg.last, profile)
                segments[-1] = _Segment(last.first, seg.last, keep.image, keep.region, systems,
                                        ink_and, max(last.cursor_steps, seg.cursor_steps), keep.text_change,
                                        keep.late_image, last.animated, last.tab_seen or seg.tab_seen,
                                        keep.cursor_speed, keep.cursor)
                return
            shift = _slide_shift(last.region, seg.region, s_scan)
            if shift is not None and not seg.animated and _bar_aligned(shift * profile.scale, last.systems, profile):
                log.debug("Frames %d-%d repeat bars of the previous page shifted by a barline distance: not a slide",
                          seg.first, seg.last)
            elif shift is not None:
                slides += 1
                shifts.append(shift * profile.scale)
                log.info("Frames %d-%d: slide of the previous page by ~%d working px (%d so far)", seg.first, seg.last,
                         shift * profile.scale, slides)
        if seg.cursor_steps >= layout.CURSOR_STEPS:
            log.info("Frames %d-%d: a full-height line moves %d times (playback cursor)", seg.first, seg.last,
                     seg.cursor_steps)
        segments.append(seg)

    def settle(item: tuple[int, np.ndarray, tuple[np.ndarray, np.ndarray], int, int | None],
               later: tuple[np.ndarray, np.ndarray] | None) -> None:
        nonlocal page
        i, frame, region, diff, cursor_x = item
        if diff >= cut_min and later is not None:
            drift = int(np.count_nonzero(_change(region, later, s_scan)[0]))
            if drift < layout.CUT_STABLE_RATIO * diff:
                cuts.append(i)
                finish(page.close(shape, profile))
                page = _PageBuffer(i, any(d >= cut_min for d in before))
                before.clear()
                cursor_x = None
            else:
                log.debug("Frame %d: change %d rejected (drift %d after %d frames)", i, diff, drift, k)
        before.append(diff)
        page.add(frame, region[0], cursor_x)   # a cut frame starts a new buffer: its track restarts

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if profile.work_scale < 1.0:            # buffered at the smaller of decoded and working size (cr-p2 M3)
            frame = _work(frame, profile.work_scale)
            region = _region(frame, profile)
        else:
            region = _scan_region(frame, profile)
        shape = region[0].shape
        diff, cursor_x = 0, None
        if prev is not None:
            xor, cursor_x = _change(region, prev, s_scan)
            diff = int(np.count_nonzero(xor))
        prev = region
        recent.append((idx, frame, region, diff, cursor_x))
        if len(recent) > k:
            settle(recent.popleft(), region)
        idx += 1
        if idx % 48 == 0:
            progress(min(idx / max(total, 1), 1.0), f"Reading video frame {idx}/{total}")
    while recent:
        settle(recent.popleft(), None)
    if idx and page.n:
        finish(page.close(shape, profile))
    if total and idx < total - 1:
        log.warning("[page] Decoded %d of %d reported frames", idx, total)
    return segments, cuts, any(s.cursor_steps >= layout.CURSOR_STEPS for s in segments), slides, idx, shifts


def _bar_aligned(shift: float, systems: list[staff.System], profile: VideoProfile) -> bool:
    """The shift equals the distance between two adjacent barlines of one system (within 0.5 s): repeated bars on a
    page-turn video (chauchau 4437/4687, one bar width), not a tape slide (marlboro: 1224 px = 3.16 bar pitches).
    Only used for hard cuts; an animated move is a slide whatever its shift."""
    for sy in systems:
        xs = [(a + b) / 2 for a, b in sy.barlines]
        if any(abs(x2 - x1 - shift) <= 0.5 * profile.s for x1, x2 in zip(xs, xs[1:])):
            return True
    return False


def _slide_shift(a: np.ndarray, b: np.ndarray, s: float) -> int | None:
    """Shift (scan px) at which b shows the right part of a at its left, if >= SLIDE_MIN_SHIFT_W with IoU >= SLIDE_IOU
    (ADR 0003 step 8); None otherwise. Staff lines are removed first: they match at every shift."""
    def marks(m: np.ndarray) -> np.ndarray:
        u = m.astype(np.uint8)
        return (u > 0) & (cv2.morphologyEx(u, cv2.MORPH_OPEN, np.ones((1, ink.odd(0.8 * s)), np.uint8)) == 0)
    a, b = marks(a), marks(b)
    w = a.shape[1]
    pa, pb = a.sum(axis=0).astype(float), b.sum(axis=0).astype(float)
    best, shift = -1.0, 0
    for d in range(int(layout.SLIDE_MIN_SHIFT_W * w), w - int(layout.SLIDE_MIN_SHIFT_W * w)):
        num = np.minimum(pa[d:], pb[:w - d]).sum()
        den = np.maximum(pa[d:], pb[:w - d]).sum()
        if den and num / den > best:
            best, shift = num / den, d
    if best <= 0:
        return None
    inter = np.count_nonzero(a[:, shift:] & b[:, :w - shift])
    union = np.count_nonzero(a[:, shift:] | b[:, :w - shift])
    iou = inter / union if union else 0.0
    log.debug("Slide test: best shift %d of %d columns, IoU %.2f", shift, w, iou)
    return shift if iou >= layout.SLIDE_IOU else None


def _classify(segments: list[_Segment], profile: VideoProfile) -> tuple[list[Page], list[Screen]]:
    """Segments (systems and ink measured when they closed) -> TAB pages and screens.

    A segment shorter than MIN_PAGE_SECONDS is a transition (fade steps, an image settling after a cut): it is not a
    page or screen; its frames join the following segment and the boundary time is its midpoint (ADR 0003 step 7).
    """
    fps = profile.fps
    kept: list[_Segment] = []
    starts: dict[int, float] = {}               # first frame -> start time when a transition preceded it
    pending: tuple[int, int] | None = None      # frames of consecutive short segments
    for seg in segments:
        if (seg.last - seg.first + 1) / fps < layout.MIN_PAGE_SECONDS:
            log.debug("Frames %d-%d (%.2f s): transition, shorter than %.1f s", seg.first, seg.last,
                      (seg.last - seg.first + 1) / fps, layout.MIN_PAGE_SECONDS)
            pending = (seg.first if pending is None else pending[0], seg.last)
            continue
        if pending is not None:
            seg = dataclasses.replace(seg, first=pending[0])
            starts[seg.first] = (pending[0] + pending[1] + 1) / 2 / fps
            pending = None
        kept.append(seg)
    if pending is not None and kept:            # transition at the very end (fade-out): part of the last segment
        kept[-1] = dataclasses.replace(kept[-1], last=pending[1])
    pages, screens = [], []
    for n, seg in enumerate(kept):
        if not seg.systems:
            if seg.tab_seen:
                log.warning("[page] Frames %d-%d (%.2f-%.2f s): TAB seen (a staff in part of the segment, or "
                            "staff-line ink) "
                            "but no system measured; treated as a screen, its bars are not read", seg.first, seg.last,
                            seg.first / fps, (seg.last + 1) / fps)
            screens.append(Screen(seg.first, seg.last, seg.image))
            continue
        t0 = starts.get(seg.first, seg.first / fps)
        t1 = starts.get(kept[n + 1].first, (seg.last + 1) / fps) if n + 1 < len(kept) else (seg.last + 1) / fps
        pages.append(Page(len(pages), seg.first, seg.last, t0, t1, 1, seg.image, seg.ink, seg.systems,
                          seg.text_change, seg.late_image, cursor=seg.cursor))
        if seg.text_change is not None:
            log.info("Page %d: text above/below the staff changes from frame %d (%.2f s)", len(pages),
                     seg.text_change, seg.text_change / fps)
    return pages, screens


def _page_ink(samples: list[np.ndarray], systems: list[staff.System], first: int, last: int,
              profile: VideoProfile) -> np.ndarray:
    """AND of the full-size ink masks of the sampled frames; WARNING if it lost > 1 - AND_LINE_KEEP of the
    staff-line ink of the middle sample (unstable ink, ADR 0003 step 9)."""
    masks = [ink.ink_mask(img, profile.polarity, profile.s) for img in samples]
    out = np.logical_and.reduce(masks)
    rows = sorted({int(round(y)) + d for sy in systems for y in sy.string_y for d in (-1, 0, 1)})
    rows = [r for r in rows if 0 <= r < out.shape[0]]
    middle = masks[len(masks) // 2]
    x0, x1 = min(sy.x0 for sy in systems), max(sy.x1 for sy in systems) + 1
    before = int(np.count_nonzero(middle[rows, x0:x1]))
    after = int(np.count_nonzero(out[rows, x0:x1]))
    if before and after < layout.AND_LINE_KEEP * before:
        log.warning("[page] Frames %d-%d: ink unstable (page mask keeps %d of %d staff-line pixels)",
                    first, last, after, before)
    return out
