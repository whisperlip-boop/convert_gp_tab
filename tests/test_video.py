"""Page segmentation: the Summer cut list, repeat counts and tempo, plus the generic probe/segmenter (WP2, ADR 0003)
on synthetic videos."""
import logging
import random
import tracemalloc
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gp8tab import layout, pipeline, video

EXPECTED_CUTS = [int(c) for c in """225 312 399 486 573 660 747 840 918 1008 1095 1182 1269 1353 1446 1530 1623 1707
1794 1875 1974 2052 2142 2226 2316 2406 2490 2586 2664 2754 2841 2928 3015 3102 3189 3276 3363 3453 3537 3624
3714 3798 3885 3972 4062 4149 4239 4326 4410 4497 4590 4671 4761 4848 4935 5022 5112 5196 5286 5370 5460 5547
5640 5769""".split()]


def test_pages_and_tempo(scan_result) -> None:
    scan, records = scan_result
    cuts = [p.first_frame for p in scan.pages[1:]]
    assert len(cuts) == 64
    assert all(abs(a - b) <= 1 for a, b in zip(cuts, EXPECTED_CUTS)), list(zip(cuts, EXPECTED_CUTS))
    assert len(scan.pages) == 65
    assert all(p.repeat == 1 for p in scan.pages)
    assert not hasattr(scan, "tempo_bpm")   # tempo from the bars written (pipeline, WP7 7.4); golden: 132
    assert any(r.levelno == logging.WARNING and "Page 1 " in r.getMessage() and "held" in r.getMessage()
               for r in records)
    assert any("Video scan:" in r.getMessage() for r in records)   # runtime logged


# --- WP2: probe and relative page segmentation on synthetic videos (ADR 0003) ------------------------------------

W, H, S = 960, 300, 22                  # S >= WORK_S_MIN 20.5: synthetic pages are worked at k = 1 (WP2.2)


def _tab_page(seed: int, shift: int = 0) -> np.ndarray:
    """Light-on-dark TAB page: 6 lines, 3 barlines, ~24 random digits knocked out of the lines."""
    rnd = random.Random(seed)
    img = np.full((H, W, 3), 25, np.uint8)
    ys = [100 + S * k for k in range(6)]
    for y in ys:
        cv2.line(img, (60, y), (900, y), (230,) * 3, 1)
    for x in (60, 480, 900):
        cv2.line(img, (x, ys[0]), (x, ys[-1]), (230,) * 3, 1)
    for _ in range(24):
        x, y = rnd.randrange(80, 860), rnd.choice(ys)
        cv2.rectangle(img, (x - 2, y - 9), (x + 12, y + 9), (25,) * 3, -1)
        cv2.putText(img, str(rnd.randrange(10)), (x, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,) * 3, 2)
    if shift:
        img = np.roll(img, -shift, axis=1)
    return img


def _digits(img: np.ndarray) -> np.ndarray:
    """Copy of a page with ~30 extra digits written over the staff (a change of ~30 digit areas)."""
    out = img.copy()
    for k, y in enumerate((112, 152, 192)):
        cv2.putText(out, "8 3 5 0 9 6 2 4 7 1", (120 + 10 * k, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,) * 3, 2)
    return out


def _write(path, frames: list[np.ndarray], fps: float) -> None:
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    assert out.isOpened()
    for f in frames:
        out.write(f)
    out.release()


@pytest.mark.parametrize("fps", [24.0, 29.97, 30.0, 60.0])
def test_cuts_at_any_frame_rate(tmp_path, fps: float) -> None:
    """3 pages of 1.5 s; a 1-frame flicker (digit blob) inside page 1 never cuts; cut frames exact."""
    n = int(round(1.5 * fps))
    pages = [_tab_page(k) for k in range(3)]
    frames = [pages[k // n].copy() for k in range(3 * n)]
    frames[n + n // 2] = _digits(frames[n + n // 2])                  # single-frame flash of ~30 digit areas
    _write(tmp_path / "v.avi", frames, fps)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.cuts == [n, 2 * n]
    assert [(p.first_frame, p.last_frame) for p in sc.pages] == [(0, n - 1), (n, 2 * n - 1), (2 * n, 3 * n - 1)]
    assert sc.screens == [] and all(len(p.systems) == 1 for p in sc.pages)
    assert abs(sc.pages[1].t0 - n / fps) < 1e-6


def test_title_screen_and_settling_transition(tmp_path) -> None:
    """A title screen without a staff is a screen. A hard cut followed by a short persistent re-change (summer 747 ->
    751) is a transition: its frames join the following page, which starts at the first cut."""
    fps = 24.0
    title = np.full((H, W, 3), 25, np.uint8)
    cv2.putText(title, "Title", (300, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (230,) * 3, 3)
    a, b = _tab_page(1), _tab_page(2)
    settling = _digits(b)                                             # ~30 digit areas, gone after 4 frames
    frames = [title] * 30 + [a] * 40 + [settling] * 4 + [b] * 40
    _write(tmp_path / "v.avi", frames, fps)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert [(x.first_frame, x.last_frame) for x in sc.screens] == [(0, 29)]
    assert [(p.first_frame, p.last_frame) for p in sc.pages] == [(30, 69), (70, len(frames) - 1)]
    assert sc.cuts == [30, 70]
    assert abs(sc.pages[1].t0 - 72 / fps) < 1e-6 and sc.pages[0].t1 == sc.pages[1].t0   # midpoint of the transition


def test_no_staff_is_refused(tmp_path) -> None:
    frames = [np.full((H, W, 3), 25, np.uint8)] * 60
    _write(tmp_path / "v.avi", frames, 24.0)
    with pytest.raises(video.VideoError, match="No TAB staff found in this video."):
        video.probe(tmp_path / "v.avi")


def _cursor(img: np.ndarray, x: int, grey: int) -> np.ndarray:
    """Copy of a frame with a full-height 1-px playback cursor at x (marlboro: faint, contrast ~28)."""
    out = img.copy()
    if 0 <= x < out.shape[1]:
        out[:, x] = np.maximum(out[:, x], grey)
    return out


def _tape_video(path, step: int = int(0.4 * W), views: int = 8, hold: int = 48, cursor: int | None = 53,
                last: int | None = None, speed: int = 3) -> int:
    """A tape (six pages side by side, a barline every 420 px from x 0) shown in `views` static views that slide left
    by `step` px (hard jumps; the last slide by `last` px if given), each held `hold` frames at 24 fps, with a faint
    cursor moving `speed` px per frame across each view. Returns the tape width."""
    tape = np.concatenate([_tab_page(k)[:, 60:900] for k in range(6)], axis=1)
    frames = []
    for k in range(views):
        x = k * step if last is None or k < views - 1 else (k - 1) * step + last
        view = np.ascontiguousarray(tape[:, x:x + W])
        frames += [view if cursor is None else _cursor(view, 100 + speed * j, cursor) for j in range(hold)]
    _write(path, frames, 24.0)
    return tape.shape[1]


def _full_height_columns(page: video.Page) -> int:
    """Columns of the page's ink AND that hold ink over the whole staff and 1 s above and below it (a cursor that
    survived the AND; barlines stop at the outer lines)."""
    sy = page.systems[0]
    top, bottom = int(sy.string_y[0] - sy.s), int(sy.string_y[-1] + sy.s)
    return int(np.count_nonzero(page.ink[top:bottom + 1].mean(axis=0) >= 0.95))


def test_sliding_tape_is_scanned_in_tape_mode(tmp_path) -> None:
    """ADR 0007: >= 3 slides -> tape mode, not a refusal. Every static view is a page; each slide's shift is measured
    (384 px here, +-2 px) and every view gets its tape offset (sum of the shifts); the faint cursor makes no cut and
    does not survive the 3-frame AND."""
    step = int(0.4 * W)
    _tape_video(tmp_path / "v.avi", step)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.tape and sc.slides == 7
    assert [(p.first_frame, p.last_frame) for p in sc.pages] == [(48 * k, 48 * k + 47) for k in range(8)]
    assert sc.pages[0].shift == 0.0 and sc.pages[0].offset == 0.0
    assert all(abs(p.shift - step) <= 2 for p in sc.pages[1:]), [p.shift for p in sc.pages]
    assert all(abs(p.offset - sum(q.shift for q in sc.pages[:p.index + 1])) < 1e-6 for p in sc.pages)
    assert all(_full_height_columns(p) == 0 for p in sc.pages)


def test_short_last_slide_at_the_tape_end(tmp_path) -> None:
    """marlboro's last slide moves only 56 native px (the tape's end reaches the right edge): outside the +-5 % window
    of the modal shift, it is found by a search over all shifts and the last view keeps its true offset."""
    step = int(0.4 * W)
    _tape_video(tmp_path / "v.avi", step, last=96)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.tape and len(sc.pages) == 8 and sc.slides == 7
    assert all(abs(p.shift - step) <= 2 for p in sc.pages[1:-1]) and abs(sc.pages[-1].shift - 96) <= 2
    assert abs(sc.pages[-1].offset - (6 * step + 96)) <= 14


def test_cursor_speed_is_measured(tmp_path) -> None:
    """The cursor's speed (working px/s; tempo of last resort in tape mode, ADR 0007 §6): 3 px/frame at 24 fps."""
    _tape_video(tmp_path / "v.avi")
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.moving_line and sc.cursor_speed is not None and abs(sc.cursor_speed - 72) <= 0.05 * 72


def _clean_tape(bars: int = 10, pitch: int = 420) -> np.ndarray:
    """A tape with a barline every `pitch` px from x 30 and four digits per bar well away from the barlines."""
    rnd = random.Random(21)
    tape = np.full((H, 60 + bars * pitch, 3), 25, np.uint8)
    ys = [100 + S * k for k in range(6)]
    for y in ys:
        cv2.line(tape, (0, y), (tape.shape[1] - 1, y), (230,) * 3, 1)
    for b in range(bars + 1):
        cv2.line(tape, (30 + b * pitch, ys[0]), (30 + b * pitch, ys[-1]), (230,) * 3, 1)
    for b in range(bars):
        for k in range(4):
            x, y = 30 + b * pitch + 70 + 80 * k, rnd.choice(ys)
            cv2.rectangle(tape, (x - 2, y - 9), (x + 12, y + 9), (25,) * 3, -1)
            cv2.putText(tape, str(rnd.randrange(10)), (x, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,) * 3, 2)
    return tape


def test_tape_video_converts_in_tape_mode(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """P2-4: a tape video converts. Views 960 px wide sliding 384 px over a 420-px bar pitch (8 views: tape x 0-3648)
    hold the complete tape bars 30-450 ... 2970-3390: 8 bars, each written once in tape order; no page repeats; tempo
    from the cursor (7 px/frame at 24 fps over the 420-px pitch) with a WARNING, as no tempo is printed; the result
    says tape mode was used."""
    tape = _clean_tape()
    frames = []
    for k in range(8):
        view = np.ascontiguousarray(tape[:, 384 * k:384 * k + W])
        frames += [_cursor(view, 100 + 7 * j, 53) for j in range(40)]
    _write(tmp_path / "v.avi", frames, 24.0)
    with caplog.at_level(logging.INFO):
        score, result = pipeline.build_score(tmp_path / "v.avi", lambda f, m: None)
    messages = [r.getMessage() for r in caplog.records]
    assert result.scan.tape and len(score.bars) == 8, len(score.bars)
    assert all(p.repeat == 1 for p in result.scan.pages)
    beats = 4 * score.bars[0].time_sig[0] / score.bars[0].time_sig[1]
    assert result.tempo.source == "cursor estimate" and abs(result.tempo.value - 168 / 420 * beats * 60) <= 2
    assert any(r.levelno == logging.WARNING and "playback cursor" in r.getMessage() for r in caplog.records)
    assert any("tape mode" in n for n in result.notices), result.notices
    assert not any("bar missing between views" in m for m in messages)


def test_two_slides_are_not_tape_mode(tmp_path) -> None:
    """Fewer than TAPE_SLIDES slides leave a page-turn video as it was (no tape offsets)."""
    _tape_video(tmp_path / "v.avi", views=3, cursor=None)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.slides == 2 and not sc.tape and len(sc.pages) == 3
    assert all(p.shift == 0.0 and p.offset == 0.0 for p in sc.pages)


MARLBORO = Path(__file__).resolve().parents[1] / "sample_data" / "tuki. - マルボロ.mp4"


@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
def test_marlboro_is_scanned_as_a_tape() -> None:
    """P2-2 gate (ADR 0007): 24 views, 23 slides. The slides are 1223-1227 native px (measured on native frames too:
    views 3->4, 13->14, 21->22 at 1224, 17->18 at 1227, i.e. 2301 working px), except the last one, which stops where
    the tape ends (56 native px); every view continues the previous one."""
    sc = video.scan(MARLBORO, lambda f, m: None)
    k = sc.profile.work_scale
    native = [round(p.shift / k, 1) for p in sc.pages]
    assert sc.tape and sc.slides == 23 and len(sc.pages) == 24, (sc.slides, len(sc.pages))
    assert all(1223 * k - 2 <= p.shift <= 1227 * k + 2 for p in sc.pages[1:-1]), native
    assert abs(sc.pages[18].shift - 1227 * k) <= 2 and abs(sc.pages[4].shift - 1224 * k) <= 2, native
    assert abs(sc.pages[-1].shift - 56 * k) <= 3, native
    assert [p.first_frame for p in sc.pages[1:]] == [753, 1327, 1890, 2455, 3016, 3586, 4154, 4723, 5294, 5862, 6421,
                                                     6985, 7559, 8125, 8696, 9260, 9832, 10388, 10966, 11535, 12105,
                                                     12673, 13228]


@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
def test_marlboro_cursor_over_a_barline_changes_nothing() -> None:
    """marlboro's false cuts at 1208, 1380, 1490, 3516, 5252, 8526, 10738, 10768, 12267: the faint cursor crossing a barline
    or fret column changes only part of its column, and the glowing background brightens or darkens whole stretches
    of columns at the same time; no frame-to-frame change of cut size remains."""
    profile = video.probe(MARLBORO)
    cap = cv2.VideoCapture(str(MARLBORO))
    worst = 0
    try:
        for first, last in ((1203, 1214), (1375, 1384), (1486, 1494), (3512, 3530), (5248, 5258), (8522, 8540),
                            (10734, 10772), (12262, 12272)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
            prev = None
            for _ in range(first, last + 1):
                ok, frame = cap.read()
                assert ok
                region = video._scan_region(frame, profile)
                if prev is not None:
                    change, _ = video._change(region, prev, profile.s / profile.scale)
                    worst = max(worst, int(np.count_nonzero(change)))
                prev = region
    finally:
        cap.release()
    assert worst < layout.CUT_GLYPHS * profile.glyph_area, worst


def test_pipeline_reports_no_staff(tmp_path) -> None:
    """The probe's refusal reaches the user as the D7 ConversionError, before any page is read."""
    _write(tmp_path / "v.avi", [np.full((H, W, 3), 25, np.uint8)] * 60, 24.0)
    with pytest.raises(pipeline.ConversionError, match=r"^No TAB staff found in this video\.$"):
        pipeline.build_score(tmp_path / "v.avi", lambda f, m: None)


def test_repeated_bars_are_not_slides(tmp_path) -> None:
    """chauchau 4437/4687: a page whose bar 2 is the next page's bar 1 matches at a shift of one bar width. In a
    page-turn video such a shift equals a barline distance, so it is not counted as a slide (3 would refuse the
    video)."""
    def page(bars: list[int]) -> np.ndarray:
        img = np.full((H, W, 3), 25, np.uint8)
        ys = [100 + S * k for k in range(6)]
        for y in ys:
            cv2.line(img, (60, y), (900, y), (230,) * 3, 1)
        for x in (60, 340, 620, 900):
            cv2.line(img, (x, ys[0]), (x, ys[-1]), (230,) * 3, 1)
        for slot, seed in enumerate(bars):                            # bar content depends only on its seed
            rnd = random.Random(seed)
            for _ in range(8):
                x, y = 60 + 280 * slot + rnd.randrange(20, 250), rnd.choice(ys)
                cv2.rectangle(img, (x - 2, y - 9), (x + 12, y + 9), (25,) * 3, -1)
                cv2.putText(img, str(rnd.randrange(10)), (x, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,) * 3, 2)
        return img
    pages = [page([k, k + 1, k + 2]) for k in range(5)]               # each page starts with the previous page's bar 2
    frames = [p for p in pages for _ in range(24)]
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert len(sc.pages) == 5 and sc.slides == 0 and not sc.tape


def test_moving_cursor_is_not_a_cut(tmp_path) -> None:
    """ADR 0007 §7: a static page with a full-height 1-px line moving 3 px per frame (playback cursor) is a page-turn
    page: the cursor makes no cut, is not a slide and is removed by the 3-frame AND, whose samples are >= 1 s apart."""
    page = _tab_page(3)
    frames = [_cursor(page, 100 + 3 * k, 200) for k in range(72)]
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.cuts == [] and len(sc.pages) == 1 and sc.slides == 0 and not sc.tape
    assert sc.moving_line
    assert _full_height_columns(sc.pages[0]) == 0


def test_cursor_page_fading_out_keeps_its_ink(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """marlboro's last view fades to black over its second half; the cursor page's samples (spread >= 1 s) must come
    from the frames before the fade, not lose the staff ("ink unstable")."""
    page = _tab_page(15)
    frames = []
    for k in range(200):
        f = _cursor(page, 50 + 2 * k, 200)
        if k >= 90:
            f = (f.astype(np.float32) * max(0.0, 1 - (k - 90) / 36)).astype(np.uint8)
        frames.append(f)
    _write(tmp_path / "v.avi", frames, 24.0)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.pages and sc.pages[0].systems, (sc.cuts, sc.screens)
    assert not any("ink unstable" in r.getMessage() for r in caplog.records)
    assert _full_height_columns(sc.pages[0]) == 0


@pytest.mark.parametrize("grey", [53, 70, 90, 200])
def test_cursor_crossing_barlines_and_digits_is_not_a_cut(tmp_path, grey: int) -> None:
    """marlboro 1208/1380: where the cursor runs over a barline or a fret column only part of its column changes;
    those frames must not cut either (faint and solid cursor, crossing the barline at x = 480 and digits)."""
    page = _tab_page(3)
    frames = [_cursor(page, 380 + 2 * k, grey) for k in range(120)]
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.cuts == [] and len(sc.pages) == 1


def test_cursor_page_image_has_no_cursor(tmp_path) -> None:
    """qa-glyph F-P24g (marlboro bar 62): the page image of a page with a moving cursor is read for text (pick strokes,
    chords, tempo); a single frame carries the cursor across a mark. It is the per-pixel median of the AND samples
    (>= 1 s apart), so the cursor is gone and the notation kept at its brightness."""
    page = _tab_page(3)
    frames = [_cursor(page, 100 + 3 * k, 200) for k in range(72)]
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    img = sc.pages[0].image.astype(int)
    rows = slice(0, 60)                                      # above the staff: background only, cursor full height
    assert int(img[rows].max(axis=0).max()) < 80, int(img[rows].max())
    assert abs(img[100:212, 60:900].mean() - page[100:212, 60:900].astype(int).mean()) < 8


def test_page_buffer_keeps_native_frames(tmp_path, monkeypatch) -> None:
    """Memory (marlboro refusal: 744 MB): an upscaled video's open segment keeps its stored frames at native size; they
    are rescaled only when the segment closes."""
    frames = [_scaled(p, 15 / S) for k in range(2) for p in [_tab_page(k)] * 24]
    _write_any(tmp_path / "v.avi", frames, 24.0)
    h, w = _decoded_size(tmp_path / "v.avi")
    shapes = set()
    real = video._PageBuffer.close

    def spy(self, *args):
        shapes.update(img.shape[:2] for img in self.images.values())
        return real(self, *args)

    monkeypatch.setattr(video._PageBuffer, "close", spy)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.profile.work_scale > 2 and shapes == {(h, w)}
    assert sc.pages[0].image.shape[:2] == (sc.profile.height, sc.profile.width)


def test_page_buffer_keeps_working_frames_when_downscaled(tmp_path, monkeypatch) -> None:
    """cr-p2 M3: a downscaled video (s 50, k 0.64) buffers its frames at working size, never at decoded size (a 4K
    page-turn video would otherwise hold 16 + k frames of 25 MB)."""
    frames = [_scaled(p, 50 / S) for k in range(2) for p in [_tab_page(k)] * 24]
    _write_any(tmp_path / "v.avi", frames, 24.0)
    shapes = set()
    real = video._PageBuffer.close

    def spy(self, *args):
        shapes.update(img.shape[:2] for img in self.images.values())
        return real(self, *args)

    monkeypatch.setattr(video._PageBuffer, "close", spy)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.profile.work_scale < 1 and shapes == {(sc.profile.height, sc.profile.width)}


def test_text_change_inside_a_page(tmp_path) -> None:
    """A chord name above the staff changes in the middle of a page (ADR 0003 §10): the page is not split, but
    text_change gives the frame (to within the stored-frame step) and late_image shows the new text."""
    page = _tab_page(4)
    early, late = page.copy(), page.copy()
    cv2.putText(early, "Am7", (200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230,) * 3, 2)
    cv2.putText(late, "G/B", (200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230,) * 3, 2)
    frames = [early] * 40 + [late] * 40 + [_tab_page(5)] * 40
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert [(p.first_frame, p.last_frame) for p in sc.pages] == [(0, 79), (80, 119)]
    assert sc.pages[0].text_change is not None and 40 <= sc.pages[0].text_change <= 48
    img = sc.pages[0].late_image
    assert img is not None
    box = (slice(10, 50), slice(190, 300))
    to_late = np.abs(img[box].astype(int) - late[box]).mean()
    to_early = np.abs(img[box].astype(int) - early[box]).mean()
    assert to_late < to_early
    assert sc.pages[1].text_change is None and sc.pages[1].late_image is None


@pytest.mark.parametrize("factor", [0, 2])
def test_probe_with_wrong_frame_count(tmp_path, monkeypatch, factor: int) -> None:
    """cr-pages M1: some containers report 0 frames or too many. A video that opens on a title screen for its first
    ~30 % must still be probed over its real length (not 24 x frame 0, nor half the seeks past the end)."""
    title = np.full((H, W, 3), 25, np.uint8)
    cv2.putText(title, "Title", (300, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (230,) * 3, 3)
    frames = [title] * 30 + [p for k in range(3) for p in [_tab_page(k)] * 24]
    _write(tmp_path / "v.avi", frames, 24.0)

    real = cv2.VideoCapture

    class WrongCount:                                   # subclassing the native class crashes; delegate instead
        def __init__(self, *args) -> None:
            self.cap = real(*args)

        def get(self, prop: int) -> float:
            value = self.cap.get(prop)
            return value * factor if prop == cv2.CAP_PROP_FRAME_COUNT else value

        def __getattr__(self, name: str):
            return getattr(self.cap, name)

    monkeypatch.setattr(video.cv2, "VideoCapture", WrongCount)
    profile = video.probe(tmp_path / "v.avi")
    assert profile.frames == len(frames)
    assert profile.tab_share >= 0.6


def test_page_buffer_memory_does_not_grow_with_full_frames() -> None:
    """cr-pages M2: a long page (4K60 title or held page) must not keep a full-frame mask per decoded frame."""
    frame = np.zeros((1080, 1920, 3), np.uint8)
    region = np.zeros((40, 640), bool)
    def stored(n: int) -> int:
        buf = video._PageBuffer(0)
        for _ in range(n):
            buf.add(frame, region, None)
        arrays = list(buf.images.values()) + buf.region
        return sum(a.nbytes for a in arrays)
    per_frame = (stored(400) - stored(200)) / 200
    assert per_frame < 1080 * 1920 / 8 / 10            # well below one packed full-frame mask


def test_animated_one_bar_slide_is_a_slide(tmp_path) -> None:
    """Lead WP2 minor 1: a tape that slides by exactly one bar width (an adjacent-barline distance) in 4 animated
    frames is a slide; only hard cuts may use the barline-distance exemption (chauchau repeated bars). Five slides:
    tape mode (ADR 0007), every shift one bar width."""
    bar = 280
    tape = np.full((H, 60 + bar * 12, 3), 25, np.uint8)
    ys = [100 + S * k for k in range(6)]
    for y in ys:
        cv2.line(tape, (0, y), (tape.shape[1] - 1, y), (230,) * 3, 1)
    rnd = random.Random(7)
    for b in range(12):
        x0 = 60 + bar * b
        cv2.line(tape, (x0, ys[0]), (x0, ys[-1]), (230,) * 3, 1)
        for _ in range(8):
            x, y = x0 + rnd.randrange(20, 250), rnd.choice(ys)
            cv2.rectangle(tape, (x - 2, y - 9), (x + 12, y + 9), (25,) * 3, -1)
            cv2.putText(tape, str(rnd.randrange(10)), (x, y + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,) * 3, 2)
    frames = []
    for k in range(6):
        for step in (0.25, 0.5, 0.75) if k else ():
            off = int(bar * (k - 1 + step))
            frames.append(np.ascontiguousarray(tape[:, off:off + W]))
        frames += [np.ascontiguousarray(tape[:, bar * k:bar * k + W])] * 24
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.tape and sc.slides == 5 and len(sc.pages) == 6
    assert all(abs(p.shift - bar) <= 2 for p in sc.pages[1:]), [p.shift for p in sc.pages]


def test_dark_ink_pages_and_transition_midpoint(tmp_path) -> None:
    """Lead WP2 minor 3: dark ink on white; a 5-frame segment after a cut (< MIN_PAGE_SECONDS) joins the next page,
    and the boundary time is the midpoint of that transition."""
    fps = 24.0
    a, b = 255 - _tab_page(6), 255 - _tab_page(7)
    settling = 255 - _digits(_tab_page(7))
    frames = [a] * 30 + [settling] * 5 + [b] * 30
    _write(tmp_path / "v.avi", frames, fps)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.profile.polarity == "dark"
    assert [(p.first_frame, p.last_frame) for p in sc.pages] == [(0, 29), (30, 64)]
    assert abs(sc.pages[1].t0 - (30 + 35) / 2 / fps) < 1e-6 and sc.pages[0].t1 == sc.pages[1].t0


def test_truncated_decode_is_recorded(tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture) -> None:
    """Lead WP2 minor 4: a decode that stops before the reported end keeps its WARNING and is recorded on the scan
    (frames decoded vs expected) for the end-of-run summary; it does not raise."""
    frames = [p for k in range(3) for p in [_tab_page(k)] * 24]
    _write(tmp_path / "v.avi", frames, 24.0)
    profile = video.probe(tmp_path / "v.avi")
    real = cv2.VideoCapture

    class StopsEarly:
        def __init__(self, *args) -> None:
            self.cap, self.n = real(*args), 0

        def read(self):
            self.n += 1
            return self.cap.read() if self.n <= 50 else (False, None)

        def __getattr__(self, name: str):
            return getattr(self.cap, name)

    monkeypatch.setattr(video.cv2, "VideoCapture", StopsEarly)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        sc = video.scan(tmp_path / "v.avi", lambda f, m: None, profile)
    assert (sc.frames_decoded, sc.profile.frames) == (50, 72)
    assert any("Decoded 50 of 72" in r.getMessage() for r in caplog.records)


def _retained(obj) -> int:
    """Bytes of the numpy arrays an object keeps (fields, lists of arrays, systems excluded: they are small)."""
    total = 0
    for value in vars(obj).values():
        if isinstance(value, np.ndarray):
            total += value.nbytes
        elif isinstance(value, list) and value and isinstance(value[0], np.ndarray):
            total += sum(a.nbytes for a in value)
    return total


@pytest.mark.parametrize("n_pages", [4, 12])
def test_closed_pages_keep_bounded_memory(tmp_path, monkeypatch, n_pages: int) -> None:
    """Lead/qa WP2 memory: a closed segment keeps one image and the page masks, not its sample frames, so memory does
    not grow by several full frames per page (summer 65 pages: 884 MiB peak)."""
    frames = [p for k in range(n_pages) for p in [_tab_page(k)] * 24]
    _write(tmp_path / "v.avi", frames, 24.0)
    profile = video.probe(tmp_path / "v.avi")
    kept: list = []
    real = video._segments

    def spy(*args):
        out = real(*args)
        kept.extend(out[0])
        return out

    monkeypatch.setattr(video, "_segments", spy)
    video.scan(tmp_path / "v.avi", lambda f, m: None, profile)
    image = H * W * 3
    assert len(kept) == n_pages
    for seg in kept:
        assert _retained(seg) <= image + 2 * H * W + 64 * 1024, _retained(seg)


def test_near_identical_segments_merge(tmp_path, monkeypatch) -> None:
    """cr-pages: two segments split by a cut whose 3-frame AND masks differ by less than MERGE_GLYPHS digit areas are
    one page, and the cut is removed from scan.cuts. The split here is real (a persistent extra digit row); raising
    MERGE_GLYPHS makes it count as a false cut."""
    a = _tab_page(8)
    frames = [a] * 30 + [_digits(a)] * 30
    _write(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.cuts == [30] and len(sc.pages) == 2                    # precondition: a cut at 30
    monkeypatch.setattr(video.layout, "MERGE_GLYPHS", 1000.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.cuts == [] and [(p.first_frame, p.last_frame) for p in sc.pages] == [(0, 59)]


def test_two_short_parts_merge_into_a_measured_page(tmp_path, monkeypatch) -> None:
    """cr-pages minor: a false cut splitting a page into two parts of 0.3 s each (< MIN_PAGE_SECONDS alone, >= together)
    must still give a TAB page after the merge, not a screen."""
    a = _tab_page(9)
    marked = a.copy()
    cv2.putText(marked, "8 3 5 0 9", (120, 152), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230,) * 3, 2)   # ~5 digit areas
    frames = [a] * 7 + [marked] * 7 + [_tab_page(10)] * 30
    _write(tmp_path / "v.avi", frames, 24.0)
    monkeypatch.setattr(video.layout, "MERGE_GLYPHS", 15.0)          # the 5-digit split is "false", a page turn is not
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    assert sc.screens == []
    assert [(p.first_frame, p.last_frame) for p in sc.pages] == [(0, 13), (14, 43)]
    assert sc.pages[0].systems and sc.pages[0].ink is not None


def test_tab_part_ending_as_screen_warns(tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture) -> None:
    """Lead: a segment that showed TAB in one of its parts but ends as a screen (its kept image has no staff) logs a
    located WARNING instead of dropping the bars silently."""
    blank = np.full((H, W, 3), 25, np.uint8)
    title = blank.copy()
    cv2.putText(title, "Title", (300, 160), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (230,) * 3, 3)
    _write(tmp_path / "probe.avi", [_tab_page(12)] * 40, 24.0)
    profile = video.probe(tmp_path / "probe.avi")
    _write(tmp_path / "v.avi", [_tab_page(11)] * 8 + [blank] * 9 + [title] * 30, 24.0)
    monkeypatch.setattr(video.layout, "MERGE_GLYPHS", 10000.0)      # the three parts merge into one segment
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        with pytest.raises(video.VideoError, match="No TAB staff"):
            video.scan(tmp_path / "v.avi", lambda f, m: None, profile)
    assert any(r.levelno == logging.WARNING and "Frames 0-46" in r.getMessage() and "TAB" in r.getMessage()
               for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_staff_lines_without_system_warn(tmp_path, caplog: pytest.LogCaptureFixture) -> None:
    """cr-pages (b): a long segment whose image yields no system although its staff region holds line ink (here six
    unevenly spaced lines) ends as a screen with a located WARNING."""
    _write(tmp_path / "probe.avi", [_tab_page(13)] * 40, 24.0)
    profile = video.probe(tmp_path / "probe.avi")
    odd = np.full((H, W, 3), 25, np.uint8)
    for y in (100, 112, 140, 151, 180, 200):                          # not equally spaced: no 6-line group
        cv2.line(odd, (60, y), (900, y), (230,) * 3, 1)
    _write(tmp_path / "v.avi", [odd] * 30 + [_tab_page(14)] * 30, 24.0)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        sc = video.scan(tmp_path / "v.avi", lambda f, m: None, profile)
    assert [(x.first_frame, x.last_frame) for x in sc.screens] == [(0, 29)]
    assert any(r.levelno == logging.WARNING and "Frames 0-29" in r.getMessage() for r in caplog.records)


# --- WP2.1: working resolution (ADR 0006) ----------------------------------------------------------------------------
def _scaled(img: np.ndarray, f: float) -> np.ndarray:
    return cv2.resize(img, (int(round(img.shape[1] * f)), int(round(img.shape[0] * f))), interpolation=cv2.INTER_CUBIC)


def test_large_notation_is_worked_at_s_32(tmp_path) -> None:
    """Native s = 50 (> WORK_S_MAX 36): frames are downscaled by k = 32 / 50 right after decoding; the profile, pages
    and systems are at working scale."""
    frames = [_scaled(p, 50 / S) for k in range(3) for p in [_tab_page(k)] * 24]          # s 50
    _write_any(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    pr = sc.profile
    assert abs(pr.work_scale - 32 / 50) < 0.01
    assert abs(pr.s - 32) <= 0.6
    h, w = _decoded_size(tmp_path / "v.avi")
    assert (pr.width, pr.height) == (round(w * pr.work_scale), round(h * pr.work_scale))
    assert len(sc.pages) == 3 and sc.cuts == [24, 48]
    assert sc.pages[0].image.shape[:2] == (pr.height, pr.width)
    assert abs(sc.pages[0].systems[0].s - 32) <= 0.6


def test_normal_notation_is_not_rescaled(tmp_path) -> None:
    frames = [p for k in range(2) for p in [_tab_page(k)] * 24]                         # s 22
    _write(tmp_path / "v.avi", frames, 24.0)
    pr = video.probe(tmp_path / "v.avi")
    assert pr.work_scale == 1.0 and (pr.width, pr.height) == (W, H)


@pytest.mark.parametrize("factor, small", [(15 / S, True), (20 / S, True), (21 / S, False)])
def test_small_notation_warns_once(tmp_path, caplog: pytest.LogCaptureFixture, factor: float, small: bool) -> None:
    """Native s < WORK_S_MIN 20.5 (ADR 0006 §4/§5): one WARNING and an end-of-run notice with the agreed text, which
    states the native spacing; no refusal; such notation is upscaled (WP2.2). s 15 and 20 are small, s 21 is not
    (chauchau 20.75 gets no notice)."""
    frames = [_scaled(p, factor) for k in range(2) for p in [_tab_page(k)] * 24]
    _write_any(tmp_path / "v.avi", frames, 24.0)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        pr = video.probe(tmp_path / "v.avi")
    assert (pr.work_scale > 1.0) == small and (pr.work_scale == 1.0) != small
    warned = [r for r in caplog.records if r.getMessage().startswith("[page] Notation is small")]
    assert len(warned) == (1 if small else 0)
    assert len(pr.notices) == (1 if small else 0)
    if small:
        native = pr.s / pr.work_scale
        assert abs(native - S * factor) < 0.6
        assert pr.notices[0] == (f"Notation is small (line spacing {native:.1f} px, below 20.5); some fret numbers may "
                                 "be misread without a warning. Use a higher-resolution video if possible.")
        assert video.scan(tmp_path / "v.avi", lambda f, m: None, pr).notices == pr.notices   # for the run summary


def _write_any(path, frames: list[np.ndarray], fps: float) -> None:
    h, w = frames[0].shape[:2]
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    assert out.isOpened()
    for f in frames:
        out.write(f)
    out.release()


def test_2x_video_matches_1x_after_normalisation(tmp_path, monkeypatch) -> None:
    """Lead WP2.1: the same synthetic video at 1x (s 35, k = 1) and rendered at 2x (s 70, k = 32/70) gives the same
    page list and, scaled back, the same System geometry; per-page memory at 2x stays within 1.25x of the 1x figure."""
    base = [_scaled(_tab_page(k), 35 / S) for k in range(3)]                           # s 35 (k = 1)
    one = [p for p in base for _ in range(24)]
    two = [_scaled(p, 2.0) for p in one]                                              # s 70 (k = 32/70)
    _write_any(tmp_path / "x1.avi", one, 24.0)
    _write_any(tmp_path / "x2.avi", two, 24.0)
    kept: dict[str, list] = {"x1": [], "x2": []}
    real = video._segments

    def spy(*args):
        out = real(*args)
        kept[current].extend(out[0])
        return out

    monkeypatch.setattr(video, "_segments", spy)
    current = "x1"
    s1 = video.scan(tmp_path / "x1.avi", lambda f, m: None)
    current = "x2"
    s2 = video.scan(tmp_path / "x2.avi", lambda f, m: None)
    assert s1.profile.work_scale == 1.0 and abs(s2.profile.work_scale - 32 / 70) < 0.01
    assert [(p.first_frame, p.last_frame) for p in s1.pages] == [(p.first_frame, p.last_frame) for p in s2.pages]
    f = 2 * s2.profile.work_scale                                                    # 2x frame -> working frame
    for p1, p2 in zip(s1.pages, s2.pages):
        a, b = p1.systems[0], p2.systems[0]
        assert abs(b.s / f - a.s) <= 0.5
        assert max(abs(y2 / f - y1) for y1, y2 in zip(a.string_y, b.string_y)) <= 1.0
        assert len(a.bars) == len(b.bars)
        assert max(abs(x2 / f - x1) for bar1, bar2 in zip(a.bars, b.bars) for x1, x2 in zip(bar1, bar2)) <= 0.25 * a.s
    per_page = [sum(_retained(s) for s in kept[key]) / len(kept[key]) for key in ("x1", "x2")]
    assert per_page[1] <= 1.25 * per_page[0], per_page                               # not 4x the 1x figure


def test_probe_memory_does_not_hold_native_frames(tmp_path) -> None:
    """qa-staff WP2.1 AC4: the probe of a 2x video (s 70, k 0.457) must not keep its sampled frames at native size;
    its traced peak stays within 1.3 x the 1x probe (s 35, k 1), whose working frames are about as large."""
    base = [_scaled(_tab_page(k), 35 / S) for k in range(3)]
    one = [p for p in base for _ in range(24)]
    _write_any(tmp_path / "x1.avi", one, 24.0)
    _write_any(tmp_path / "x2.avi", [_scaled(p, 2.0) for p in one], 24.0)
    peaks = []
    for name in ("x1.avi", "x2.avi"):
        tracemalloc.start()
        profile = video.probe(tmp_path / name)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        assert profile.tab_share == 1.0
    assert peaks[1] <= 1.3 * peaks[0], [p / 1e6 for p in peaks]


def test_probe_survives_a_failed_re_read(tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets WP2.1: when k < 1 the TAB probe frames are read a second time; a seek that fails then counts that
    frame as not decoded (share = found / decoded) instead of crashing."""
    frames = [_scaled(p, 70 / S) for k in range(2) for p in [_tab_page(k)] * 24]                # s 70 -> k 0.457
    _write_any(tmp_path / "v.avi", frames, 24.0)
    real, seen = video._read_at, set()

    def flaky(cap, index):
        if index in seen and len(seen) > 3 and index == max(seen):
            return None                                                # the last frame fails on its re-read
        seen.add(index)
        return real(cap, index)

    monkeypatch.setattr(video, "_read_at", flaky)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        profile = video.probe(tmp_path / "v.avi")
    assert profile.work_scale < 1.0
    assert profile.tab_share == 1.0                                    # 23 found of 23 decoded
    assert any("could not be read again" in r.getMessage() for r in caplog.records)


def test_probe_refuses_when_no_re_read_succeeds(tmp_path, monkeypatch) -> None:
    """cr-frets: if every re-read fails there is nothing to divide by; the user gets a VideoError, not a crash."""
    frames = [_scaled(p, 70 / S) for k in range(2) for p in [_tab_page(k)] * 24]
    _write_any(tmp_path / "v.avi", frames, 24.0)
    real, seen = video._read_at, set()

    def first_only(cap, index):
        if index in seen:
            return None
        seen.add(index)
        return real(cap, index)

    monkeypatch.setattr(video, "_read_at", first_only)
    with pytest.raises(video.VideoError, match="could not be read"):
        video.probe(tmp_path / "v.avi")


# --- WP2.2: upscaling small notation (ADR 0006 §5) -------------------------------------------------------------------
@pytest.mark.parametrize("factor", [21 / S, 35 / S])
def test_middle_band_is_not_rescaled(tmp_path, factor: float) -> None:
    """20.5 <= s <= 36: k = 1 (summer at s 21.1 regressed when upscaled)."""
    _write_any(tmp_path / "v.avi", [_scaled(p, factor) for k in range(2) for p in [_tab_page(k)] * 24], 24.0)
    assert video.probe(tmp_path / "v.avi").work_scale == 1.0


def test_small_notation_is_upscaled_to_s_32(tmp_path) -> None:
    """s 15 < 20.5: frames are upscaled (INTER_CUBIC) by k = 32 / 15; profile and pages at working scale."""
    frames = [_scaled(p, 15 / S) for k in range(3) for p in [_tab_page(k)] * 24]
    _write_any(tmp_path / "v.avi", frames, 24.0)
    sc = video.scan(tmp_path / "v.avi", lambda f, m: None)
    pr = sc.profile
    assert abs(pr.work_scale - 32 / 15) < 0.05
    assert abs(pr.s - 32) <= 0.8
    h, w = _decoded_size(tmp_path / "v.avi")                          # MJPG may round the size the writer got
    assert (pr.width, pr.height) == (round(w * pr.work_scale), round(h * pr.work_scale))
    assert sc.cuts == [24, 48] and sc.pages[0].image.shape[:2] == (pr.height, pr.width)


def test_upscale_is_capped_by_pixels(tmp_path, monkeypatch) -> None:
    """k <= sqrt(WORK_MAX_PIXELS / (W * H)): with the cap set to 2x the frame's pixels, k = sqrt(2) < 32 / 15."""
    frames = [_scaled(p, 15 / S) for k in range(2) for p in [_tab_page(k)] * 24]
    _write_any(tmp_path / "v.avi", frames, 24.0)
    h, w = _decoded_size(tmp_path / "v.avi")
    monkeypatch.setattr(video.layout, "WORK_MAX_PIXELS", 2 * w * h)
    assert abs(video.probe(tmp_path / "v.avi").work_scale - 2 ** 0.5) < 1e-6


def _decoded_size(path) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    assert ok
    return frame.shape[:2]


def test_probe_memory_does_not_hold_upscaled_frames(tmp_path) -> None:
    """cr-frets WP2.2: with k > 1 the probe must not keep its upscaled probe frames (24 x a 2.9x frame); its traced
    peak stays within 1.3 x the probe of the same content at k = 1 (s 22), which keeps its native frames."""
    pages = [_tab_page(k) for k in range(3)]
    _write_any(tmp_path / "k1.avi", [p for p in pages for _ in range(24)], 24.0)
    _write_any(tmp_path / "up.avi", [_scaled(p, 11 / S) for p in pages for _ in range(24)], 24.0)
    peaks, scales = [], []
    for name in ("k1.avi", "up.avi"):
        tracemalloc.start()
        profile = video.probe(tmp_path / name)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        scales.append(profile.work_scale)
    assert scales[0] == 1.0 and scales[1] > 2.5
    assert peaks[1] <= 1.3 * peaks[0], [p / 1e6 for p in peaks]


def test_failed_digit_size_re_read_is_logged(tmp_path, monkeypatch, caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets WP2.2 minor: with k != 1 the probe reads its TAB frames a third time for the digit size; a frame that
    fails then is logged (and the digit-size fallback warns if none is left)."""
    frames = [_scaled(p, 70 / S) for k in range(2) for p in [_tab_page(k)] * 24]                # k 0.457
    _write_any(tmp_path / "v.avi", frames, 24.0)
    real, reads = video._read_at, {}

    def third_fails(cap, index):
        reads[index] = reads.get(index, 0) + 1
        return None if reads[index] >= 3 else real(cap, index)

    monkeypatch.setattr(video, "_read_at", third_fails)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        profile = video.probe(tmp_path / "v.avi")
    assert profile.work_scale < 1.0
    assert any("digit size" in r.getMessage() for r in caplog.records)


def test_missing_video_file_is_named_as_missing(tmp_path) -> None:
    """WP9: a path that does not exist gets its own clear message (not the decoder's 'cannot open')."""
    with pytest.raises(video.VideoError, match=r"^Video file not found: .*no_such\.mp4$"):
        video.probe(tmp_path / "no_such.mp4")


def test_nan_frame_rate_is_refused(tmp_path, monkeypatch) -> None:
    """Gate 3 (c): a NaN frame rate is not a frame rate."""
    path = tmp_path / "v.mp4"
    path.write_bytes(b"x")

    class Cap:
        def isOpened(self):
            return True

        def get(self, prop):
            return float("nan") if prop == video.cv2.CAP_PROP_FPS else 100.0

        def release(self):
            pass

    monkeypatch.setattr(video.cv2, "VideoCapture", lambda p: Cap())
    with pytest.raises(video.VideoError, match="^Video has no frame rate: "):
        video.probe(path)


# --- cr-p2 M1: a slide's shift is confirmed, not only maximised -----------------------------------------------------
def _periodic(width: int = 1400, pitch: int = 100, h: int = 40) -> np.ndarray:
    """A notation mask repeating every `pitch` px (a riff repeated bar after bar)."""
    rnd = random.Random(5)
    tile = np.zeros((h, pitch), bool)
    for _ in range(12):
        y, x = rnd.randrange(h - 4), rnd.randrange(pitch - 4)
        tile[y:y + 4, x:x + 4] = True
    return np.tile(tile, (1, width // pitch + 4))


def test_periodic_content_gives_several_shift_candidates() -> None:
    """cr-p2's probe: on content repeating every bar pitch the IoU ties at every multiple of the pitch."""
    tape = _periodic()
    a, b = tape[:, :1000], tape[:, 300:1300]
    cands = video._shift_candidates(a, b, 0, 800, 10.0)
    assert {d for d, _ in cands} >= {200, 300, 400}


def _cursor_view(index: int, offset: float, first: tuple[float, float], last: tuple[float, float]) -> SimpleNamespace:
    """A view with its cursor's first and last sighting: (time s, working x)."""
    return SimpleNamespace(index=index, offset=offset, first_frame=100 * index, last_frame=100 * index + 99,
                           t0=float(index), cursor=(first, last))


def test_cursor_continuity_breaks_a_shift_tie(caplog: pytest.LogCaptureFixture) -> None:
    """Tied candidates 200/300/400: the cursor seen at x 900 at 1.0 s in view 1 and at x 600 at 1.1 s in view 2,
    moving 100 px/s, puts view 2 at +310 px: 300 is chosen, without a WARNING."""
    prev = _cursor_view(0, 0.0, (0.0, 800.0), (1.0, 900.0))
    page = _cursor_view(1, 0.0, (1.1, 600.0), (2.0, 690.0))
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        d = video._choose_shift([(200, 1.0), (300, 1.0), (400, 1.0)], prev, page, 100.0, 1.0)
    assert d == 300 and not caplog.records


def test_ambiguous_shift_is_warned(caplog: pytest.LogCaptureFixture) -> None:
    """Without a cursor the tie stays: the best IoU is kept with a located [page] WARNING naming both shifts."""
    prev = SimpleNamespace(index=0, offset=0.0, first_frame=0, last_frame=99, t0=0.0, cursor=None)
    page = SimpleNamespace(index=1, offset=0.0, first_frame=100, last_frame=199, t0=1.0, cursor=None)
    with caplog.at_level(logging.WARNING, logger="gp8tab.video"):
        d = video._choose_shift([(300, 1.0), (200, 0.995)], prev, page, None, 1.0)
    assert d == 300
    assert any("[page]" in r.getMessage() and "ambiguous" in r.getMessage() and "200" in r.getMessage()
               for r in caplog.records)
