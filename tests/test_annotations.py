"""WP6: chord names, stroke marks, time signatures, capo/tempo/tuning text (ADR 0005).

Decoder tests are pure; reader tests use synthetic pages (Arial text over a drawn TAB staff) and the fixture pages
(frames decoded from the videos; a test is skipped if its video is not present).
"""
import functools
import json
import logging
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from gp8tab import annotations, ink, recognize, staff

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import render_glyphs  # noqa: E402
from fixture_cmp_text import UNREAD, chords_agree  # noqa: E402


def _word(*chars: list[tuple[str, float]]) -> tuple[list, list]:
    """One segmentation per character; a character is confident when its best label scores >= 0.9."""
    return [[[list(c)]] for c in chars], [[[c[0][1] >= 0.9]] for c in chars]


@pytest.mark.parametrize("text", ["C", "Am", "F#m7", "Bbmaj7", "Gsus4", "Fadd9", "DM7", "E7", "C/E", "G/B",
                                  "Am7b5", "Bdim", "Caug", "C(9)", "A7(#9)", "D-7", "C°", "D7sus4", "B7sus4"])
def test_grammar_accepts_chords(text: str) -> None:
    assert annotations.is_chord(text)


@pytest.mark.parametrize("text", ["Distortion", "Clean", "TAB", "12", "Inter", "Am7x", "H", "c", "Capo.3", "/E", "A/", "Am1", "C8"])
def test_grammar_rejects_other_text(text: str) -> None:
    assert not annotations.is_chord(text)


def test_normal_form() -> None:
    assert annotations.normalise("F♯ m7") == "F#m7" and annotations.normalise("B♭") == "Bb"


def test_decode_takes_a_lower_label_to_fit_the_grammar_and_marks_it_uncertain() -> None:
    chars, sure = _word([("A", 0.95), ("4", 0.5)], [("n", 0.7), ("m", 0.69)], [("1", 0.75), ("7", 0.74)])
    got = annotations.decode(chars, sure)
    assert got is not None and got.text == "Am7" and got.uncertain == [1, 2]


def test_decode_tries_a_wide_character_as_a_touching_pair() -> None:
    chars = [[[[("D", 0.95)]]], [[[("W", 0.6)]], [[("M", 0.9)], [("7", 0.92)]]]]
    sure = [[[True]], [[False], [True, True]]]
    got = annotations.decode(chars, sure)
    assert got is not None and got.text == "DM7" and got.uncertain == []


def test_decode_gives_none_when_nothing_fits() -> None:
    chars, sure = _word([("4", 0.9)], [("1", 0.9)])
    assert annotations.decode(chars, sure) is None


def test_decode_never_coerces_the_root() -> None:
    """A word whose first character is best read 'm' is not turned into 'E...' through a lower-ranked label."""
    chars, sure = _word([("m", 0.9), ("E", 0.6)], [("7", 0.9)])
    assert annotations.decode(chars, sure) is None


def test_decode_skips_segmentations_longer_than_a_chord_name() -> None:
    chars, sure = _word(*[[("A", 0.9)]] + [[("7", 0.9)]] * 8)
    assert annotations.decode(chars, sure) is None


def test_decode_never_uses_an_unreadable_label() -> None:
    """A piece whose label scores under MATCH_FLOOR is not read (a boxed rehearsal letter 'C' scoring 0.46 as 'D')."""
    chars, sure = _word([("D", 0.46)])
    assert annotations.decode(chars, sure) is None


# --- Readers on synthetic pages and on the fixture pages (ADR 0005; architecture §8 WP6) ----------------------------

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "tests" / "fixtures"


def _page(image: np.ndarray, polarity: str, index: int = 0, t0: float = 0.0, **extra) -> SimpleNamespace:
    systems = staff.find_systems(image, polarity)
    assert systems, "no TAB system on the page"
    fields = {"late_image": None, "repeat": 1, "text_change": None, "first_frame": 0, **extra}
    return SimpleNamespace(image=image, systems=systems, index=index, t0=t0, **fields)


def _staff_page(s: float = 30.0, light: bool = False, text: str = "", text_x: int = 300) -> np.ndarray:
    """A 6-line TAB staff (2 bars, a '0' in each) with `text` drawn in Arial 0.9 s high, 2 s above the top line."""
    ink_, paper = ((235,) * 3, (30,) * 3) if light else ((30,) * 3, (235,) * 3)
    top, width = int(6 * s), int(24 * s)
    img = np.full((int(top + 9 * s), width, 3), paper, np.uint8)
    lines = [top + round(k * s) for k in range(6)]
    x0, t = int(1.5 * s), max(1, round(0.05 * s))
    for y in lines:
        img[y:y + t, x0:width - x0] = ink_
    for x in (x0, width // 2, width - x0 - t):
        img[lines[0]:lines[-1] + t, x:x + t] = ink_
    for x in (width // 4, 3 * width // 4):
        digit = render_glyphs.tight(render_glyphs.render("0", _arial(0.85 * s)) >= 128).astype(bool)
        y0 = lines[2] - digit.shape[0] // 2
        img[lines[2]:lines[2] + t, x - 4:x + digit.shape[1] + 4] = paper
        img[y0:y0 + digit.shape[0], x:x + digit.shape[1]][digit] = ink_
    if text:
        glyph = render_glyphs.render(text, _arial(0.9 * s)) >= 128
        y0 = lines[0] - int(2 * s) - glyph.shape[0]
        img[y0:y0 + glyph.shape[0], text_x:text_x + glyph.shape[1]][glyph] = ink_
    return img


def _arial(cap: float):
    return render_glyphs._font("arial.ttf", render_glyphs._size_for_cap("arial.ttf", round(cap)))


@pytest.mark.parametrize("name", ["Am7", "F#m7", "Gsus4", "C/E", "Bbmaj7", "D7"])
@pytest.mark.parametrize("light", [True, False])
def test_read_chords_on_a_synthetic_page(name: str, light: bool) -> None:
    img = _staff_page(light=light, text=name)
    page = _page(img, "light" if light else "dark")
    assert [c.text for c in annotations.read_chords(page, page.systems[0])] == [name]


@pytest.mark.parametrize("text", ["Distortion", "Clean tone", "TAB", "12", "Intro"])
def test_other_text_is_never_a_chord(text: str) -> None:
    page = _page(_staff_page(text=text), "dark")
    assert annotations.read_chords(page, page.systems[0]) == []


def test_late_frame_with_the_same_text_changes_nothing(caplog: pytest.LogCaptureFixture) -> None:
    img = _staff_page(text="Am")
    page = _page(img, "dark", late_image=img.copy())
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        got = annotations.annotate_page(page, [[]], "dark", fps=24.0)
    assert [c.text for c in got.chords[0]] == ["Am"] and got.late is None
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


@pytest.mark.parametrize("repeat", [1, 2])
def test_late_frame_with_other_chords(repeat: int, caplog: pytest.LogCaptureFixture) -> None:
    """ADR 0003 §10: a different reading of page.late_image is returned whatever the page's repeat estimate (cr-wp7
    M1: the pipeline decides once the final repeat is known); the page's own reading stays the middle frame's."""
    page = _page(_staff_page(text="Am"), "dark", late_image=_staff_page(text="G7"))
    page.repeat, page.text_change = repeat, 48
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        got = annotations.annotate_page(page, [[]], "dark", fps=24.0)
    assert [c.text for c in got.chords[0]] == ["Am"]
    warned = [r.getMessage() for r in caplog.records if "annotations change within page" in r.getMessage()]
    assert [c.text for c in got.late.chords[0]] == ["G7"] and not warned


def _fixture_pages(key: str) -> list[tuple[dict, np.ndarray]]:
    fx = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    video = ROOT / fx["video"]
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    out = []
    try:
        for p in fx["pages"]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
            ok, img = cap.read()
            assert ok, (key, p["frame"])
            out.append((p, img))
    finally:
        cap.release()
    return out


@pytest.mark.parametrize("key", ["summer", "mishiranu", "dream", "chauchau", "interstellar"])
def test_fixture_chord_names(key: str, caplog: pytest.LogCaptureFixture) -> None:
    """Architecture §8 WP6: the chord names of every fixture page, in x order (see chords_agree); chauchau and
    interstellar have none ('Distortion', 'Clean tone', 'P', notation ink, bar numbers and lyrics are never
    chords), and no WARNING comes from notation ink on interstellar."""
    bad = []
    for k, (p, img) in enumerate(_fixture_pages(key)):
        polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        page = _page(img, polarity, k, p["t"])
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gp8tab"):
            chords = [c for sy in page.systems for c in annotations.read_chords(page, sy, polarity)]
        warned = [r.getMessage() for r in caplog.records if "[text]" in r.getMessage()]
        unsure = {m.group(1) for w in warned if (m := re.search(r"x=(\d+).*chord '.*' (read with uncertain|uncertain:)",
                                                                  w))}
        got = [(c.text, f"{c.x:.0f}" in unsure) for c in chords]
        want = [c[0] for b in p["bars"] for c in sorted(b.get("chords", []), key=lambda c: c[1])]
        if not chords_agree(got, want, sum(any(u in w for u in UNREAD) for w in warned)):
            bad.append((p["t"], got, want))
        if key == "interstellar" and warned:
            bad.append((p["t"], "notation ink warned", warned))
    assert not bad


def _style(key: str) -> annotations.StrokeStyle | None:
    """The stroke style from the video's fixture pages (the pipeline takes it from all pages)."""
    marks = []
    for k, (p, img) in enumerate(_fixture_pages(key)):
        polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        page = _page(img, polarity, k, p["t"])
        marks.append([m for sy in page.systems for m in annotations.stroke_marks(page, sy, polarity)])
    return annotations.stroke_style(marks)


@pytest.mark.parametrize("key, above", [("summer", False), ("mishiranu", True), ("chauchau", None), ("dream", None),
                                        ("interstellar", None)])
def test_stroke_style_per_video(key: str, above: bool | None) -> None:
    """qa-glyph B2 / lead: stroke marks are a per-video style; chauchau, dream and interstellar draw none (so
    'Distortion', a fermata or 'P' never become strokes), summer below the TAB, mishiranu above."""
    style = _style(key)
    assert (None if style is None else style.above) == above


@pytest.mark.parametrize("key", ["summer", "chauchau", "dream", "interstellar"])
def test_fixture_strokes(key: str) -> None:
    """Pick strokes of every fixture page, in x order (mishiranu's strokes sit over strum slashes, which become
    events in WP5a; checked there)."""
    bad = []
    style = _style(key)
    for k, (p, img) in enumerate(_fixture_pages(key)):
        polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        page = _page(img, polarity, k, p["t"])
        mask = ink.ink_mask(img, polarity, page.systems[0].s)
        reads = [recognize.read_system(mask, sy, k, j, p["t"]) for j, sy in enumerate(page.systems)]
        recognize.consensus(reads)
        got = []
        for read, sy in zip(reads, page.systems):
            events = sorted([e for b in recognize.finalize(read) for e in b.events], key=lambda e: e.x)
            annotations.annotate(page, sy, events, polarity, style=style)
            got += [e.stroke for e in events if e.stroke]
        want = [e["stroke"] for b in p["bars"] for e in b["events"] if e.get("stroke")]
        if got != want:
            bad.append((p["t"], got, want))
    assert not bad


@pytest.mark.parametrize("key, frame_t, run_t, capo, tempo", [
    ("dream", 3.0, [1, 2, 3, 4, 5, 6], 6, 71.0),                    # title screen 0-6.8 s
    ("chauchau", 1.0, [0.4, 0.8, 1.2, 1.6], None, 115.0),           # title screen 0.2-1.9 s
    ("mishiranu", 3.0, [3, 20, 40, 59, 73, 100, 146], 3, None)])    # "Capo.3" on every page, over live video
def test_meta_text(key: str, frame_t: float, run_t: list[float], capo: int | None, tempo: float | None) -> None:
    """Architecture §8 WP6: mishiranu capo 3 (read on the stable overlay of frames spread over its pages: lead), dream
    tempo 71 and capo 6, chauchau tempo 115. chauchau's tuning notice is a known limitation (its touching serif "un"
    reads as a confident 'm'; lead, WP6): not asserted here."""
    fx = json.loads((FIXTURES / f"{key}.json").read_text(encoding="utf-8"))
    video = ROOT / fx["video"]
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    frames = []
    for t in [frame_t, *run_t]:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        assert ok
        frames.append(img)
    cap.release()
    profile = SimpleNamespace(polarity="dark" if key == "dream" else "light",
                              s={"dream": 28.9, "chauchau": 20.75, "mishiranu": 34.4}[key])
    got = annotations.read_meta([frames[0]], profile, [staff.find_systems(frames[0], profile.polarity)], [frames[1:]])
    assert (got.capo, got.tempo) == (capo, tempo)


@pytest.mark.parametrize("key, t, meter", [("chauchau", 3.0, (4, 4)), ("interstellar", 5.0, (3, 4)),
                                           ("interstellar", 148.0, (12, 8))])
def test_time_signature_on_fixture_pages(key: str, t: float, meter: tuple[int, int]) -> None:
    """Architecture §8 WP6 (lead: read confidently where they occur): chauchau 4/4 in the TAB, interstellar 3/4 and
    the later 12/8 in the 5-line staff (after its treble clef), on the first bar of the page; no other fixture page
    prints one, and none is read there."""
    p, img = next((p, img) for p, img in _fixture_pages(key) if p["t"] == t)
    polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    page = _page(img, polarity, 0, p["t"])
    assert annotations.read_time_signatures(page, page.systems[0], polarity) == {0: meter}


def test_chords_agree_rules() -> None:
    assert annotations is not None
    assert chords_agree([("Am", False)], ["Am"], 0)
    assert not chords_agree([("A", False)], ["Am"], 0)              # confident wrong
    assert chords_agree([("A", True)], ["Am"], 0)                   # uncertain, warned
    assert chords_agree([("C", False)], ["Dm", "C"], 1)             # one missing, covered by a WARNING
    assert not chords_agree([("C", False)], ["Dm", "C"], 0)         # missing silently
    assert not chords_agree([("C", False), ("G", False)], ["C"], 5)  # a confident extra chord


@pytest.mark.parametrize("key", ["summer", "interstellar", "mishiranu", "dream", "chauchau"])
def test_fixture_bar_numbers(key: str) -> None:
    """Decision D5: every bar number kept (consistent_bar_numbers over the video's fixture pages in time order)
    equals the fixture's bar_no of that bar: none is invented."""
    pages = sorted(_fixture_pages(key), key=lambda pi: pi[0]["t"])
    candidates = []
    for k, (p, img) in enumerate(pages):
        polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        page = _page(img, polarity, k, p["t"])
        candidates.append(annotations.read_bar_numbers(page, page.systems[0], polarity))
    found, wrong = 0, []
    for (p, _), got in zip(pages, annotations.consistent_bar_numbers(candidates)):
        want = [b.get("bar_no") for b in p["bars"]]
        found += len(got)
        wrong += [(p["t"], slot, n) for slot, n in got.items() if slot >= len(want) or want[slot] != n]
    assert not wrong
    # recall is not chased (lead, WP6: D5 is a secondary check); the videos with enough printed numbers yield some
    assert found > 0 or key in ("summer", "mishiranu", "dream")


@pytest.mark.parametrize("key", ["summer", "interstellar", "mishiranu", "dream", "chauchau"])
def test_no_time_signature_where_none_is_printed(key: str) -> None:
    for k, (p, img) in enumerate(_fixture_pages(key)):
        if isinstance(p["text"].get("time_sig"), list):
            continue
        polarity = staff.detect_polarity(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        page = _page(img, polarity, k, p["t"])
        assert annotations.read_time_signatures(page, page.systems[0], polarity) == {}, p["t"]


def test_framed_rehearsal_letter_is_not_a_chord() -> None:
    """A section letter in a box (summer page 41: a boxed 'A' above 'Em') is never a chord name."""
    img = _staff_page(text="Am", text_x=500)
    glyph = render_glyphs.render("A", _arial(27.0)) >= 128
    y0, x0 = 30, 200
    img[y0 - 6:y0 + glyph.shape[0] + 6, x0 - 6:x0 + glyph.shape[1] + 6] = (30, 30, 30)
    img[y0 - 4:y0 + glyph.shape[0] + 4, x0 - 4:x0 + glyph.shape[1] + 4] = (235, 235, 235)
    img[y0:y0 + glyph.shape[0], x0:x0 + glyph.shape[1]][glyph] = (30, 30, 30)
    page = _page(img, "dark")
    assert [c.text for c in annotations.read_chords(page, page.systems[0])] == ["Am"]


# --- The architect's decoder rules (ADR 0005 §2-3, WP6), one test each -------------------------------------------

def test_lone_suffix_word_is_not_a_chord() -> None:
    """Q1: the root is the first character's best label; a lone 'm7' is not a chord."""
    page = _page(_staff_page(text="m7"), "dark")
    assert annotations.read_chords(page, page.systems[0]) == []


@pytest.mark.parametrize("digit", ["1", "8"])
def test_odd_extension_digit_is_uncertain(digit: str) -> None:
    """Q3: 'E1' / 'G8' fit only the loose grammar; decoded there, the digit is uncertain."""
    chars, sure = _word([("E", 0.95)], [(digit, 0.95)])
    assert annotations.decode(chars, sure) is None
    got = annotations.decode(chars, sure, annotations.CHORD_LOOSE_RE)
    assert got is not None and got.text == "E" + digit and got.uncertain == [1]


@pytest.mark.parametrize("text, want", [("F♯ m7", ["F#m7"]), ("Am to", ["Am"])])
def test_follower_joins_only_when_the_join_parses(text: str, want: list[str]) -> None:
    """Q4: a non-root word right after a chord joins it only if the joined word parses ('F♯ m7' -> F#m7); text
    that does not ('to' after 'Am') is ignored."""
    page = _page(_staff_page(text=text), "dark")
    assert [c.text for c in annotations.read_chords(page, page.systems[0])] == want


# --- cr-frets WP6 round 1 -----------------------------------------------------------------------------------------

def _frets_at_bar_start(s: float, cap: float, spec: str, pair: tuple) -> np.ndarray:
    """cr-frets tsig_probe: two fret digits on adjacent strings 0.8 s after a barline (white page)."""
    width, top = int(40 * s), int(4 * s)
    img = np.full((int(top + 11 * s), width, 3), 255, np.uint8)
    lines = [top + round(k * s) for k in range(6)]
    for y in lines:
        img[y:y + max(1, round(0.05 * s)), int(s):width - int(s)] = 0
    for x in (int(s), int(14 * s), int(27 * s), width - int(s)):
        img[lines[0]:lines[-1] + 1, x:x + 2] = 0
    font = render_glyphs._font(spec, render_glyphs._size_for_cap(spec, round(cap * s)))
    for line, ch in pair:
        d = render_glyphs.tight(render_glyphs.render(ch, font) >= 128).astype(bool)
        x, y0 = int(14 * s) + int(0.8 * s), lines[line] - d.shape[0] // 2
        img[lines[line] - 1:lines[line] + 3, x - 3:x + d.shape[1] + 3] = 255
        img[y0:y0 + d.shape[0], x:x + d.shape[1]][d] = 0
    return img


@pytest.mark.parametrize("s", [20.0, 30.0])
@pytest.mark.parametrize("cap", [0.85, 0.94, 1.0])
@pytest.mark.parametrize("spec", ["arial.ttf", "arialbd.ttf", "times.ttf"])
@pytest.mark.parametrize("pair", [((2, "3"), (3, "4")), ((3, "6"), (4, "8")), ((1, "2"), (2, "4"))])
def test_frets_on_adjacent_strings_are_not_a_time_signature(s: float, cap: float, spec: str, pair: tuple) -> None:
    """cr-frets A1: fret digits stacked on adjacent strings at a bar start are frets, never a time signature."""
    img = _frets_at_bar_start(s, cap, spec, pair)
    page = _page(img, "dark")
    assert annotations.read_time_signatures(page, page.systems[0], "dark") == {}


CHORD_WORDS = {"A": ["A"], "B": ["B"], "Dm": ["Dm"], "Bm7b5": ["Bm7b5"], "Bb": ["Bb"], "Ebm": ["Ebm"],
               "Cadd9": ["Cadd9"], "Dmaj": ["Dmaj"], "Esus": ["Esus"], "Ab": ["Ab"], "Em7 Am": ["Em7", "Am"],
               "Am to": ["Am"]}
OTHER_WORDS = ["E A D G B E", "D.S.", "to Coda", "x2", "12", "Capo", "Distortion", "Fine", "Ad lib.", "Intro", "Verse",
               "Chorus", "Bridge", "Gt.", "E-Gt", "Coda", "D.C.", "8va", "rit.", "Fade out", "Bass", "Gtr", "Aug", "AH",
               "Add"]


def _probe_chords(text: str, s: float, spec: str, caplog: pytest.LogCaptureFixture) -> tuple[list[str], list[str]]:
    """cr-frets chord_probe: `text` 2.5 s above a white synthetic TAB; (confident chords, uncertain chords)."""
    width, top = int(40 * s), int(8 * s)
    img = np.full((int(top + 11 * s), width, 3), 255, np.uint8)
    lines = [top + round(k * s) for k in range(6)]
    for y in lines:
        img[y:y + max(1, round(0.05 * s)), int(s):width - int(s)] = 0
    for x in (int(s), int(14 * s), int(27 * s), width - int(s)):
        img[lines[0]:lines[-1] + 1, x:x + 2] = 0
    font = render_glyphs._font(spec, render_glyphs._size_for_cap(spec, round(s)))
    word = render_glyphs.tight(render_glyphs.render(text, font) >= 128).astype(bool)
    y0, x0 = int(lines[0] - 2.5 * s - word.shape[0]), int(5 * s)
    img[y0:y0 + word.shape[0], x0:x0 + word.shape[1]][word] = 0
    page = _page(img, "dark")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        chords = annotations.read_chords(page, page.systems[0], "dark")
    return [c.text for c in chords if not c.uncertain], [c.text for c in chords if c.uncertain]


@pytest.mark.parametrize("s", [20.0, 30.0])
@pytest.mark.parametrize("spec", ["arial.ttf", "times.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf", "timesi.ttf"])
def test_probe_words(s: float, spec: str, caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets A2 / lead: chord words read exactly (an uncertain reading is allowed but must be the right name);
    tuning lines, navigation and other text never give a confident chord."""
    bad = []
    for text, want in CHORD_WORDS.items():
        sure, unsure = _probe_chords(text, s, spec, caplog)
        if sure + unsure != want and not (set(sure) <= set(want) and not [u for u in unsure if u not in want]):
            bad.append((text, sure, unsure))
    for text in OTHER_WORDS:
        sure, _ = _probe_chords(text, s, spec, caplog)
        if sure:
            bad.append((text, sure))
    assert not bad


def test_number_needs_confident_digits() -> None:
    """cr-frets A3: a number with an unconfident digit ('1' read '7' of '♩=71') is no value."""
    sure, unsure = [("7", 0.95), ("1", 0.6)], [("7", 0.72), ("1", 0.70)]
    assert annotations._number([[("=", 0.9)], sure, [("1", 0.95), ("7", 0.5)]], 0, 3) == 71
    assert annotations._number([[("=", 0.9)], sure, unsure], 0, 3) is None


@pytest.mark.parametrize("hits, want", [([71, 71, 71], 71), ([71, 71, 77], 71), ([71, 77], None), ([], None)])
def test_meta_values_agree_across_sources(hits: list[int], want: int | None, caplog: pytest.LogCaptureFixture) -> None:
    """lead (A3): applied only when all sources agree or a strict majority does (minority WARNed); a tie is not
    applied and WARNed with its sources."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        got = annotations._agree("tempo", [(v, k, f"♩={v}") for k, v in enumerate(hits)])
    assert got == want
    assert bool([r for r in caplog.records if "[text]" in r.getMessage()]) == (len(set(hits)) > 1)


def _bar_number_page(text: str, bracket: bool, s: float = 30.0) -> np.ndarray:
    """A staff page with `text` (Arial, 0.6 s) 0.5 s above the top line at the second bar's left edge; optionally a
    volta bracket over it."""
    img = _staff_page(s=s)
    page = _page(img, "dark")
    sy = page.systems[0]
    x = sy.bars[1][0] + 3
    glyph = render_glyphs.render(text, _arial(0.6 * s)) >= 128
    y0 = int(sy.string_y[0] - 0.5 * s - glyph.shape[0])
    img[y0:y0 + glyph.shape[0], x:x + glyph.shape[1]][glyph] = (30, 30, 30)
    if bracket:
        img[y0 - int(0.4 * s):y0 - int(0.4 * s) + 2, x - 2:x + int(4 * s)] = (30, 30, 30)
        img[y0 - int(0.4 * s):y0 + glyph.shape[0], x - 2:x] = (30, 30, 30)
    return img


@pytest.mark.parametrize("text, bracket, want", [("12", False, 12), ("1.", True, None), ("2.", False, None),
                                                 ("3", True, None)])
def test_bar_number_shapes(text: str, bracket: bool, want: int | None) -> None:
    """cr-frets A4: a number with a period beside it (volta '1.') or under a bracket is not a bar number."""
    page = _page(_bar_number_page(text, bracket), "dark")
    got = annotations.read_bar_numbers(page, page.systems[0], "dark")
    assert {k: b.number for k, b in got.items()} == ({} if want is None else {1: want})


def _bn(number: int, dy: float = 0.5, h: float = 0.6) -> annotations.BarNumber:
    return annotations.BarNumber(number, dy, h, 0.0)


def test_bar_numbers_follow_the_video_style() -> None:
    """lead (A4): kept only at the video's bar-number position (at least BAR_NO_STYLE_MIN readings) and in order;
    a lone reading (mishiranu's chord 'G' read as '6') or one out of sequence is dropped."""
    assert annotations.consistent_bar_numbers([{1: _bn(6)}]) == [{}]
    pages = [{0: _bn(1)}, {0: _bn(5), 2: _bn(3, dy=2.0, h=1.0)}, {0: _bn(9)}, {0: _bn(4)}]
    assert annotations.consistent_bar_numbers(pages) == [{0: 1}, {0: 5}, {0: 9}, {}]


def test_clipped_chord_line_is_reported(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph B1: dream frame 1320 (page 2, t 37-51 s) shows only the bottom rows of its chord names (C, E7, F, G7,
    C clipped by the frame top): never silent, one located WARNING for the system."""
    video = ROOT / "sample_data" / "꿈꾸던 어른이 되었나요.mp4"
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 1320)
    ok, img = cap.read()
    cap.release()
    assert ok
    page = _page(img, "dark", 2, 37.2)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        chords = annotations.read_chords(page, page.systems[0], "dark")
    clipped = [r.getMessage() for r in caplog.records if "clipped by the frame edge" in r.getMessage()]
    assert len(clipped) == 1 and not [c for c in chords if not c.uncertain]


@pytest.mark.parametrize("t", [14.5, 43.3, 105.7, 115.3])
def test_video_crossing_the_frame_top_is_not_a_clipped_chord_line(t: float, caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph (round 1): on mishiranu the mic stand / guitar crossing the top edge is not a clipped chord line."""
    video = ROOT / "sample_data" / "スピッツ - 見知らぬ糸.mp4"
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, img = cap.read()
    cap.release()
    assert ok
    page = _page(img, "light", 0, t)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        annotations.read_chords(page, page.systems[0], "light")
    assert not [r for r in caplog.records if "clipped by the frame edge" in r.getMessage()]


def test_join_with_an_uncertain_follower_keeps_the_name() -> None:
    """qa-glyph (698e44c golden): summer's 'F♯ m7' with an unconfident '7' joins as an uncertain F#m7, never a
    confident truncated 'F#m'; a slash continuation ('/D' from italic 'to') still needs confident characters."""
    chars, sure = _word([("F", 0.95)], [("#", 0.95)], [("m", 0.95)], [("7", 0.7), ("1", 0.65)])
    whole = annotations.decode(chars, sure)
    assert whole is not None and whole.text == "F#m7" and whole.uncertain == [3]
    assert annotations.join_ok(whole, 2)
    chars, sure = _word([("A", 0.95)], [("m", 0.95)], [("slash", 0.7), ("t", 0.6)], [("D", 0.7), ("o", 0.6)])
    slash = annotations.decode(chars, sure)
    assert slash is not None and slash.text == "Am/D" and not annotations.join_ok(slash, 2)


@pytest.mark.parametrize("s", [20.0, 30.0])
@pytest.mark.parametrize("spec", ["arial.ttf", "arialbd.ttf", "times.ttf", "ariali.ttf"])
@pytest.mark.parametrize("cut", [0.3, 0.45, 0.6])
@pytest.mark.parametrize("line", [["Am", "F", "G7", "Dm"], ["Am7", "Em", "Cmaj7", "Dsus4"]])
def test_chord_line_cut_by_the_frame_top(s: float, spec: str, cut: float, line: list[str],
                                         caplog: pytest.LogCaptureFixture) -> None:
    """cr-frets (clip_probe) / WP7 7.1: a chord line whose top is cut off by the frame gives no confident wrong
    chord; its chords are flagged `clipped` (no per-chord WARNING) and those not read are reported once per system."""
    width, top = int(40 * s), int(3.5 * s)
    img = np.full((int(top + 8 * s), width, 3), 255, np.uint8)
    lines = [top + round(k * s) for k in range(6)]
    for y in lines:
        img[y:y + 1, int(s):width - int(s)] = 0
    for x in (int(s), int(20 * s), width - int(s)):
        img[lines[0]:lines[-1] + 1, x:x + 2] = 0
    font = render_glyphs._font(spec, render_glyphs._size_for_cap(spec, round(s)))
    x = int(3 * s)
    for t in line:
        word = render_glyphs.tight(render_glyphs.render(t, font) >= 128).astype(bool)
        vis = word[int(cut * s):]
        img[0:vis.shape[0], x:x + vis.shape[1]][vis] = 0
        x += word.shape[1] + int(2.5 * s)
    page = _page(img, "dark")
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        chords = annotations.read_chords(page, page.systems[0], "dark")
    # WP7 7.1: a cut chord may stay confident, but only with its right name; every cut chord is flagged
    assert not [c.text for c in chords if not c.uncertain and c.text not in line]
    assert all(c.clipped for c in chords)
    assert not [r for r in caplog.records if "chord '" in r.getMessage() and "clipped" in r.getMessage()]
    clipped = any("clipped by the frame edge" in r.getMessage() for r in caplog.records)
    assert len(chords) == len(line) or clipped


def test_video_line_fragments_are_not_periods() -> None:
    """qa-glyph (golden 9bc37d7, bar 83 / page 41): summer's 'F♯ m7' sits over the guitar edge, whose thin
    fragments under the '7' (7x4, 12x6 px) are no period: the chord is read (navigation text needs a compact dot)."""
    mask = np.zeros((40, 60), bool)
    for x0, y0, w, h in ((10, 30, 7, 4), (25, 26, 12, 6)):
        for k in range(w):                                      # a slanted line fragment
            mask[y0 + (h - 1) * k // max(1, w - 1), x0 + k] = True
            mask[min(39, y0 + (h - 1) * k // max(1, w - 1) + 1), x0 + k] = True
    mask[30:34, 45:49] = True                                   # a real period, 4 x 4
    sy = SimpleNamespace(s=30.0, string_y=[40.0], x0=0, x1=60)
    dots = annotations._dots(mask, sy)
    assert [(d.x, d.y) for d in dots] == [(45, 30)]


def test_a_high_misread_bar_number_does_not_hide_the_later_ones() -> None:
    """WP7 7.1 (cr-frets): the sequence check keeps the longest non-decreasing run, not the first-come numbers."""
    pages = [{0: _bn(1)}, {0: _bn(99)}, {0: _bn(9)}, {0: _bn(13)}]
    assert annotations.consistent_bar_numbers(pages) == [{0: 1}, {}, {0: 9}, {0: 13}]


def test_whole_chords_touching_the_frame_top_are_counted_not_warned(caplog: pytest.LogCaptureFixture) -> None:
    """WP7 7.1 (dream: 41 per-chord WARNINGs): chords that touch the frame top read with their names, flagged
    `clipped` and uncertain on their page (settle_clipped decides per video), counted per system
    (PageAnnotations.clipped), with no clipped WARNING."""
    s = 30.0
    img = _staff_page(s=s)
    for text, x in (("Am", 200), ("G7", 450)):
        glyph = render_glyphs.tight(render_glyphs.render(text, _arial(0.9 * s)) >= 128).astype(bool)
        img[0:glyph.shape[0], x:x + glyph.shape[1]][glyph] = (30, 30, 30)
    page = _page(img, "dark")
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        got = annotations.annotate_page(page, [[]], "dark", fps=24.0)
    assert [(c.text, c.clipped, c.uncertain) for c in got.chords[0]] == [("Am", True, True), ("G7", True, True)]
    assert got.clipped == [2]
    assert not [r for r in caplog.records if "clipped" in r.getMessage()]


def test_confident_chords_are_judged_by_position() -> None:
    """WP7 7.1: a confident chord is right only at its place in the line, not because the name occurs on the page."""
    from fixture_cmp_text import confident_by_position
    assert confident_by_position([("C", False), ("G", False)], ["C", "G"]) == (2, 0)
    assert confident_by_position([("G", False), ("C", False)], ["C", "G"]) == (1, 1)
    assert confident_by_position([("Am", True), ("C", False)], ["Dm", "C"]) == (1, 0)


def test_clipped_chords_are_confirmed_only_by_the_video_cap_height() -> None:
    """lead (WP7 7.1): a chord touching the frame top is uncertain on its page; settle_clipped restores it only when
    its root is as tall as the video's whole chord capitals (no reference: nothing restored)."""
    def chord(text: str, cap: float, clipped: bool) -> annotations.Chord:
        return annotations.Chord(0.0, text, 0.95, clipped, clipped, cap, True)
    ref = [chord("C", 30, False), chord("G", 30, False), chord("D", 31, False)]
    whole, cut = chord("Am", 30, True), chord("F", 22, True)
    assert annotations.settle_clipped(ref + [whole, cut], 30.0) == 1
    assert (whole.uncertain, cut.uncertain) == (False, True)
    alone = [chord("E", 22, True), chord("F", 22, True), chord("B", 22, True)]
    assert annotations.settle_clipped(alone, 30.0) == 0 and all(c.uncertain for c in alone)


def test_meta_disagreement_is_located(caplog: pytest.LogCaptureFixture) -> None:
    """WP7 7.1: with `where`, a capo/tempo disagreement names the pages, not source indices."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        annotations._agree("tempo", [(71, 0, "♩=71"), (77, 1, "♩=77")], ["page 1 @ 00:07.0", "page 2 @ 00:15.2"])
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "page 1 @ 00:07.0: 71" in text and "page 2 @ 00:15.2: 77" in text and "source" not in text


def test_letterbox_remnant_at_the_frame_top_is_not_a_clipped_chord_line(caplog: pytest.LogCaptureFixture) -> None:
    """qa-glyph F-W1 (interstellar page 7): dark rows 0-2 broken into pieces across the frame top are a letterbox
    remnant, not chord names cut by the frame edge."""
    s = 30.0
    img = _staff_page(s=s)
    for x0, x1 in ((100, 125), (300, 322), (500, 526), (700, 724)):
        img[0:3, x0:x1] = (30, 30, 30)
    page = _page(img, "dark")
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        annotations.read_chords(page, page.systems[0], "dark")
    assert not [r for r in caplog.records if "clipped by the frame edge" in r.getMessage()]


def test_confident_stroke_mark_without_an_event_in_its_column_is_warned(caplog: pytest.LogCaptureFixture) -> None:
    """Lead (WP7 7.2): no confident pick-stroke mark is dropped silently; one with no note or slash within reach is
    WARNed with its location; the attached one is converted."""
    sy = staff.System([100.0 + 20 * k for k in range(6)], 20.0, 0, 2000, [(0, 2000)], None, [], [1])
    page = SimpleNamespace(index=2, t0=12.0, systems=[sy])
    style = annotations.StrokeStyle(True, 1.0)
    marks = [annotations.StrokeMark(300.0, "down", True, 0.9, ("up", 0.2), True, 1.0),
             annotations.StrokeMark(900.0, "up", True, 0.9, ("down", 0.2), True, 1.0)]
    events = [recognize.RawEvent(302.0, "notes", [])]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        annotations.attach_strokes(page, sy, marks, events, style)
    text = [r.getMessage() for r in caplog.records]
    assert events[0].stroke == "down"
    assert len(text) == 1 and "x=900" in text[0] and "[text]" in text[0] and "'up'" in text[0]


def test_stroke_over_a_wide_hollow_slash_attaches_by_its_extent(caplog: pytest.LogCaptureFixture) -> None:
    """Lead (WP7 7.3; mishiranu p40 x=1002): a stroke mark over the left part of a wide, slanted hollow slash belongs
    to it; the distance is measured to the head's x extent, not to its centre."""
    sy = staff.System([100.0 + 35 * k for k in range(6)], 35.0, 0, 2000, [(0, 2000)], None, [], [1])
    page = SimpleNamespace(index=40, t0=182.3, systems=[sy])
    style = annotations.StrokeStyle(True, 1.0)
    mark = annotations.StrokeMark(1002.0, "down", True, 0.9, ("up", 0.2), True, 1.0)
    slash = recognize.RawEvent(1040.0, "slash", [], extent=(1005.0, 1075.0))
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        annotations.attach_strokes(page, sy, [mark], [slash], style)
    assert slash.stroke == "down" and not caplog.records


def test_chord_reading_is_done_once_per_page_image_until_cleared(monkeypatch) -> None:
    """WP7 7.5 (summer: the stroke-style pre-pass read every chord line again, 66 s): the chord pass is cached per
    page image, system and polarity, beyond the few text masks kept; clear_caches() drops it after a video."""
    pages = [_page(_staff_page(text=name), "dark", index=k) for k, name in enumerate(["Am", "G", "C", "D", "E", "F"])]
    calls = []
    real = annotations._chord_pass
    monkeypatch.setattr(annotations, "_chord_pass", lambda *a: calls.append(1) or real(*a))
    annotations.clear_caches()
    first = [[c.text for c in annotations.read_chords(p, p.systems[0], "dark")] for p in pages]
    again = [[c.text for c in annotations.read_chords(p, p.systems[0], "dark")] for p in pages]
    assert first == again == [["Am"], ["G"], ["C"], ["D"], ["E"], ["F"]] and len(calls) == 6
    annotations.clear_caches()
    annotations.read_chords(pages[0], pages[0].systems[0], "dark")
    assert len(calls) == 7


def test_late_frame_reading_the_same_does_not_repeat_its_warnings(monkeypatch, caplog) -> None:
    """qa-glyph F-73a (summer page 65 x=386): the late-frame re-read of a page that reads the same annotations must not
    log its reports a second time."""
    img = _staff_page(text="Am")
    page = _page(img, "dark", late_image=img.copy())
    real = annotations._chord_pass

    def noisy(mask, pg, system, scale):
        annotations.log.warning("page 1 @ 00:00.0, x=10: [text] unreadable mark in the chord line (best reading '-')")
        return real(mask, pg, system, scale)

    monkeypatch.setattr(annotations, "_chord_pass", noisy)
    annotations.clear_caches()
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        annotations.annotate_page(page, [[]], "dark", fps=24.0)
    assert len([r for r in caplog.records if "unreadable mark" in r.getMessage()]) == 1


def test_pipeline_reports_each_chord_line_once(monkeypatch, caplog) -> None:
    """The stroke-style pre-pass is the chord line's only read (the chord pass is cached per page image, 7.5): its
    reports must be logged there once, not silenced and not repeated by annotate_page."""
    from gp8tab import pipeline
    from gp8tab.recognize import RawBar
    page = _page(_staff_page(text="Am"), "dark")
    real = annotations._chord_pass

    def noisy(mask, pg, system, scale):
        annotations.log.warning("page 1 @ 00:00.0, x=10: [text] unreadable mark in the chord line (best reading '-')")
        return real(mask, pg, system, scale)

    monkeypatch.setattr(annotations, "_chord_pass", noisy)
    annotations.clear_caches()
    per = [[RawBar(0, 0, k, a, b, [], [], []) for k, (a, b) in enumerate(page.systems[0].bars)]]
    scan = SimpleNamespace(profile=SimpleNamespace(polarity="dark"), fps=24.0, pages=[page], tape=False)
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._annotate(scan, [(page, [], per)], 1.0, pipeline._Text())
    assert len([r for r in caplog.records if "unreadable mark" in r.getMessage()]) == 1


def test_annotation_warnings_of_a_late_frame_that_differs_are_not_repeated(monkeypatch, caplog) -> None:
    """cr-wp7 M2: when only part of a page changes, the late frame re-reads the unchanged text; a report already made
    for the page (same category, location and message) is not logged again."""
    from gp8tab import pipeline
    from gp8tab.recognize import RawBar
    page = _page(_staff_page(text="Am"), "dark", late_image=_staff_page(text="G7"), repeat=2, text_change=48)
    real = annotations._chord_pass

    def noisy(mask, pg, system, scale):
        annotations.log.warning("page 1 @ 00:00.0, x=10: [text] unreadable mark in the chord line (best reading '-')")
        return real(mask, pg, system, scale)

    monkeypatch.setattr(annotations, "_chord_pass", noisy)
    annotations.clear_caches()
    per = [[RawBar(0, 0, k, a, b, [], [], []) for k, (a, b) in enumerate(page.systems[0].bars)]]
    scan = SimpleNamespace(profile=SimpleNamespace(polarity="dark"), fps=24.0, pages=[page], tape=False)
    text = pipeline._Text()
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        pipeline._annotate(scan, [(page, [], per)], 1.0, text)
    assert 0 in text.late
    assert len([r for r in caplog.records if "unreadable mark" in r.getMessage()]) == 1


def test_an_unconfirmed_grace_is_dropped_before_the_late_frame_copies_the_bars() -> None:
    """cr-grace major: a grace candidate no H/P arc confirmed must not survive in the late-frame copies (text.late,
    written for the later repeats): _annotate settles each page before _late_bars copies it. The copy keeps the
    candidate's mark unexplained, as the first play does."""
    from gp8tab import pipeline
    from gp8tab.recognize import RawBar, RawEvent, RawNote
    page = _page(_staff_page(text="Am"), "dark", late_image=_staff_page(text="G7"), repeat=2, text_change=48)
    annotations.clear_caches()
    a, b = page.systems[0].bars[0]
    events = [RawEvent(a + 30.0, "notes", [RawNote(4, 0, False, False, None)]),
              RawEvent(a + 70.0, "notes", [RawNote(4, 0, False, False, None)])]
    events[1].grace, events[1].grace_x = RawNote(4, 1, False, False, None), a + 50.0
    per = [[RawBar(0, 0, 0, a, b, events, [], [a + 50.0])]]
    scan = SimpleNamespace(profile=SimpleNamespace(polarity="dark"), fps=24.0, pages=[page], tape=False)
    text = pipeline._Text()
    pipeline._annotate(scan, [(page, [], per)], 1.0, text)
    copy = text.late[0][0]
    assert [e.grace for e in copy.events] == [None, None] and copy.unexplained == [a + 50.0]
    assert [e.grace for e in per[0][0].events] == [None, None] and per[0][0].unexplained == [a + 50.0]


# --- P2-4: marlboro's printed tempo (docs/p2-marlboro-text.md) ------------------------------------------------------
MARLBORO = ROOT / "sample_data" / "tuki. - マルボロ.mp4"


@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
def test_touching_tempo_digits_are_split() -> None:
    """marlboro's '♩ = 80': the '8' and '0' touch and form one component (read '.' / 'm'). After a tempo keyword only a
    number can follow, so the component is split into digits judged among the digits only: tempo 80 from one frame of
    the first view (working scale)."""
    from gp8tab import video
    cap = cv2.VideoCapture(str(MARLBORO))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok
    frame = video._work(frame, 1.875)
    systems = staff.find_systems(frame, "light")
    meta = annotations.read_meta([frame], SimpleNamespace(polarity="light", s=systems[0].s), [systems])
    assert meta.tempo == 80



@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
def test_marlboro_pick_strokes_are_marks() -> None:
    """F-P24b: marlboro's pick strokes (open box = down, V = up) sit 2.6 s above the TAB, their tops 3.04 s up: the
    window holds marks by their centre (STROKE_ABOVE_S), so the strum view at frame 8980 gives its confident marks."""
    from gp8tab import video
    cap = cv2.VideoCapture(str(MARLBORO))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 8980)
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok
    frame = video._work(frame, 1.875)
    sy = staff.find_systems(frame, "light")[0]
    page = SimpleNamespace(index=15, t0=0.0, image=frame, systems=[sy], late_image=None)
    marks = [m for m in annotations.stroke_marks(page, sy, "light", scale=1.875) if m.confident]
    annotations.clear_caches()
    assert len(marks) >= 15 and all(m.above and 2.3 <= m.dy <= 2.9 for m in marks), [(m.stroke, m.dy) for m in marks]
    assert {m.stroke for m in marks} == {"down", "up"}


@pytest.mark.parametrize("text, shift", [
    ("Tune down 1/2 step", -1), ("Tuned down half step", -1), ("Half step down", -1), ("1/2 Step Down", -1),
    ("Eb tuning", -1), ("E♭ Tuning", -1),
    ("Drop D tuning", None), ("Tuning: DADGAD", None), ("Tune down 1 step", None), ("Tune to open G", None),
    ("Tuning", None), ("1 1/2 step down", None), ("Drop D tuning, 1/2 step down", None)])
def test_tuning_text_gives_a_shift_only_for_a_uniform_half_step_down(text: str, shift: int | None) -> None:
    """WP6: only the spellings of one uniform shift that GP8 is known to encode; any other tuning text keeps standard
    tuning (and the notice)."""
    assert annotations.tuning_shift(text) == shift


def test_a_tuning_card_line_sets_the_shift_and_an_unknown_one_does_not(monkeypatch, caplog) -> None:
    """WP6: read_meta carries the first named shift; a tuning line that names none keeps tuning_text only."""
    def line(text):
        return [[(c, 0.95)] for c in text], [None if c == " " else np.ones((20, 8), np.uint8) for c in text], 10.0

    for texts, shift in ((["Drop D tuning", "Tune down 1/2 step"], -1), (["Drop D tuning"], 0)):
        monkeypatch.setattr(annotations, "_text_lines", lambda *a, **k: [line(t) for t in texts])
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
            meta = annotations.read_meta([np.zeros((10, 10, 3), np.uint8)], SimpleNamespace(polarity="light", s=20.0))
        assert meta.tuning_text and meta.tuning == shift
        assert meta.tuning_line == ("Tune down 1/2 step" if shift else "Drop D tuning")     # cr-final m6
        warned = [r.getMessage() for r in caplog.records if "tuning text" in r.getMessage()]
        assert warned[-1].endswith("written as a -1 semitone shift" if shift else "standard tuning written")


TUNE_LINES = ROOT / "tools" / "glyph_sources" / "chauchau" / "tune_lines"
CHAUCHAU = ROOT / "correct" / "델리스파이스 - 챠우챠우 (너의 목소리가 들려).mp4"


def _tune_line(name: str) -> tuple[np.ndarray, float]:
    png = TUNE_LINES / name
    if not png.exists():
        pytest.skip(f"harvested tuning line not found: {png}")
    mask = cv2.imdecode(np.fromfile(str(png), np.uint8), cv2.IMREAD_GRAYSCALE) > 0
    (line, h), = annotations.line_images(mask, 20.74)          # chauchau's string spacing
    return line, h


@pytest.mark.parametrize("name", ["f12.png", "f40.png"])
def test_the_tune_group_reads_chauchaus_serif_tuning_line(name: str) -> None:
    """WP6: the 'tune' glyph group (gp8tab/resources/glyphs/tune.npz) reads the harvested intro-card line, whose
    touching serif letters the meta group reads as 'Tm1e do. 112 smp' / '.edo. 1n = o o'."""
    line, h = _tune_line(name)
    phrase = annotations.tuning_phrase(line, h)
    assert phrase is not None and phrase[0] == "Tune down 1/2 step"
    assert annotations.tuning_shift(phrase[0]) == -1


def test_a_tuning_line_without_its_amount_is_no_phrase() -> None:
    """WP6: direction and amount must both be read - the same line with "1/2" blanked out decodes to nothing (the
    notice-only path stays for it)."""
    line, h = _tune_line("f40.png")
    fits = {p: spans for p, _, spans in annotations.phrase_fits(line, h)}
    spans = fits["Tune down 1/2 step"]
    blank = line.copy()
    blank[:, spans[8][0]:spans[10][1]] = 0                      # letters 9-11 are '1', '/', '2'
    assert annotations.tuning_phrase(blank, h) is None


def test_a_tuning_phrase_inside_a_longer_text_is_no_phrase() -> None:
    """cr-final M2: a phrase must fill its whole run of ink - "1/2 step down" built from chauchau's own letters is
    read, the same with a '1' and a word space in front ("1 1/2 step down", 1.5 steps) is not: it keeps the
    notice-only path instead of being written as a half step."""
    line, h = _tune_line("f40.png")
    spans = {p: spans for p, _, spans in annotations.phrase_fits(line, h)}["Tune down 1/2 step"]
    space = line[:, spans[3][1]:spans[4][0]]                    # the blank between 'Tune' and 'down'
    one = line[:, spans[8][0]:spans[8][1]]
    amount = line[:, spans[8][0]:spans[-1][1]]                  # '1/2 step'
    down = line[:, spans[4][0]:spans[7][1]]
    phrase = np.hstack([amount, space, down])
    assert annotations.tuning_phrase(phrase, h)[0] == "1/2 step down"
    assert annotations.tuning_phrase(np.hstack([one, space, phrase]), h) is None


@pytest.mark.skipif(not CHAUCHAU.exists(), reason="chauchau video not found")
def test_chauchaus_intro_card_gives_a_half_step_down_on_a_held_out_frame() -> None:
    """WP6: read_meta on an intro-card frame not used for harvesting (frame 24; harvested: 12, 40) sets the shift and
    keeps tempo 115."""
    cap = cv2.VideoCapture(str(CHAUCHAU))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 24)
    ok, frame = cap.read()
    cap.release()
    assert ok
    meta = annotations.read_meta([frame], SimpleNamespace(polarity="light", s=20.75), [[]])
    assert (meta.tuning_text, meta.tuning, meta.tempo) == (True, -1, 115.0)
    assert "Tune down 1/2 step" in meta.evidence


def _fermata_page(dot: bool = True, opening_down: bool = True) -> tuple[np.ndarray, staff.System]:
    """A TAB (s = 20, top line y = 200) with a 36 x 19 px arc 30 px above it at x 500 (a dot under its middle when
    `dot`; `opening_down` False draws it upside down, like a tie under a note)."""
    mask = np.zeros((400, 1000), np.uint8)
    for k in range(6):
        mask[200 + 20 * k:202 + 20 * k, 50:950] = 1
    angles = (180, 360) if opening_down else (0, 180)
    cv2.ellipse(mask, (500, 170 if opening_down else 152), (17, 17), 0, *angles, 1, 4)
    if dot:
        cv2.circle(mask, (500, 165), 3, 1, -1)
    sy = staff.System([200.5 + 20 * k for k in range(6)], 20.0, 50, 950, [(50, 950)], None, [(48, 50), (950, 952)], [1])
    return mask.astype(bool), sy


def test_a_fermata_over_the_tab_marks_the_event_under_it(caplog) -> None:
    """WP8 (chauchau bar 120): an arc opening downward with a dot under it, above the top line, sets `fermata` on the
    event under it only; with no event under it, a [note] WARNING."""
    mask, sy = _fermata_page()
    page = SimpleNamespace(index=0, t0=0.0, systems=[sy])
    events = [recognize.RawEvent(x, "notes", []) for x in (420.0, 503.0, 580.0)]
    annotations.read_fermatas(mask, page, sy, events)
    assert [e.fermata for e in events] == [False, True, False]
    lone = [recognize.RawEvent(700.0, "notes", [])]
    with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
        annotations.read_fermatas(mask, page, sy, lone)
    assert not lone[0].fermata and any("[note] fermata with no note or rest" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("dot, opening_down", [(False, True), (True, False)])
def test_an_arc_without_a_dot_or_opening_upward_is_no_fermata(dot: bool, opening_down: bool) -> None:
    """WP8 guards: a tie / pull-off arc (no dot) and an upward-opening arc with a dot are not fermatas."""
    mask, sy = _fermata_page(dot, opening_down)
    events = [recognize.RawEvent(503.0, "notes", [])]
    annotations.read_fermatas(mask, SimpleNamespace(index=0, t0=0.0, systems=[sy]), sy, events)
    assert not events[0].fermata


def _hopo_page(letter: str | None, monkeypatch) -> tuple[np.ndarray, staff.System, SimpleNamespace]:
    """A TAB (s = 20, top line y = 200) with a 36 x 14 px arc 14 px above it from x 480 to 516 and, when `letter`, a
    letter-sized block 37 px above it that top_labels reads as that letter (the chord group's reject labels 'H' / 'P';
    forced, as the real glyph crops are not part of the test)."""
    mask = np.zeros((400, 1000), np.uint8)
    for k in range(6):
        mask[200 + 20 * k:202 + 20 * k, 50:950] = 1
    cv2.ellipse(mask, (498, 186), (18, 14), 0, 180, 360, 1, 2)
    if letter:
        mask[150:164, 493:503] = 1
    real = annotations.top_labels

    def labels(crop, group):
        if group == "chord" and crop.shape == (14, 10):
            return [(letter, 0.9), ("F", 0.5)], True
        return real(crop, group)

    monkeypatch.setattr(annotations, "top_labels", labels)
    sy = staff.System([200.5 + 20 * k for k in range(6)], 20.0, 50, 950, [(50, 950)], None, [(48, 50), (950, 952)], [1])
    return mask.astype(bool), sy, SimpleNamespace(index=0, t0=0.0, systems=[sy])


def _hopo_events(a: tuple[int, ...], b: tuple[int, ...], strings=(5,)) -> list:
    return [recognize.RawEvent(x, "notes", [recognize.RawNote(st, f, False, False, None) for st, f in zip(strings, frets)])
            for x, frets in ((440.0, (3,) * len(strings)), (481.0, a), (515.0, b), (560.0, (3,) * len(strings)))]


@pytest.mark.parametrize("letter, frets", [("P", (19, 15)), ("H", (5, 7))])
def test_a_letter_over_an_arc_joins_its_two_notes(letter: str, frets: tuple[int, int], monkeypatch) -> None:
    """WP8 (chauchau bars 80/84: 'P' over 19-15): HopoOrigin on the first note, HopoDestination on the second; a
    hammer-on the same way ('H' over rising frets; no real sample)."""
    mask, sy, page = _hopo_page(letter, monkeypatch)
    events = _hopo_events((frets[0],), (frets[1],))
    annotations.read_hopos(mask, page, sy, events)
    assert [(e.notes[0].hopo_origin, e.notes[0].hopo_dest) for e in events] == [
        (False, False), (True, False), (False, True), (False, False)]


def test_the_late_frame_does_not_read_h_and_p_arcs(monkeypatch) -> None:
    """cr-gp8 m1: the late-frame pass annotates shallow copies that share the original RawNotes, so a read_hopos there
    could set hopo flags from a reading that is then discarded; only the page's own frame reads H / P arcs."""
    img = _staff_page(text="Am")
    page = _page(img, "dark", late_image=img.copy())
    seen = []
    monkeypatch.setattr(annotations, "read_hopos", lambda mask, *a, **k: seen.append(mask))
    annotations.annotate_page(page, [[]], "dark", fps=24.0)
    assert len(seen) == 1


@pytest.mark.parametrize("hopos", [True, False])
def test_h_and_p_arcs_are_read_only_with_hopos(hopos: bool, monkeypatch) -> None:
    """WP8: annotate reads H / P arcs only with hopos (the pipeline always passes it, tape mode included)."""
    mask, sy, page = _hopo_page("P", monkeypatch)
    monkeypatch.setattr(annotations, "_page_text", lambda *a, **k: mask)
    monkeypatch.setattr(annotations, "_chord_read", lambda *a, **k: ([], None))
    events = _hopo_events((19,), (15,))
    annotations.annotate(page, sy, events, "light", hopos=hopos)
    assert events[1].notes[0].hopo_origin is hopos and events[2].notes[0].hopo_dest is hopos


@pytest.mark.parametrize("letter, frets, strings, message", [
    ("P", (5, 7), (5,), "'P' over frets 5 -> 7 on string 5 (the letter does not fit the frets)"),
    (None, (5, 7), (5,), "arc between frets 5 and 7 on string 5 without H or P"),
    ("P", (9, 7), (4, 5), "the notes at its ends share 2 strings")])
def test_an_arc_that_cannot_be_a_hammer_on_or_pull_off_is_warned(letter, frets, strings, message, monkeypatch,
                                                                  caplog) -> None:
    """WP8 guards: the letter must fit the fret direction, an arc without a letter between different frets is not
    guessed (slur / legato slide?), and the two notes must share exactly one string - each a [note] WARNING."""
    mask, sy, page = _hopo_page(letter, monkeypatch)
    events = _hopo_events((frets[0],) * len(strings), (frets[1],) * len(strings), strings)
    with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
        annotations.read_hopos(mask, page, sy, events)
    assert not any(n.hopo_origin or n.hopo_dest for e in events for n in e.notes)
    assert any(message in r.getMessage() and "[note]" in r.getMessage() for r in caplog.records), caplog.text


def test_fermata_and_arc_warnings_on_a_lower_system_name_it(monkeypatch, caplog) -> None:
    """cr-final m2: the [note] WARNINGs of read_fermatas / read_hopos carry the system (where(..., system)), so
    'Notes to check' lists them under the bar of that system, not of the page's first."""
    mask, sy, page = _hopo_page(None, monkeypatch)
    page.systems = [SimpleNamespace(), sy]
    with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
        annotations.read_hopos(mask, page, sy, _hopo_events((5,), (7,)))
        fmask, fsy = _fermata_page()
        annotations.read_fermatas(fmask, SimpleNamespace(index=0, t0=0.0, systems=[SimpleNamespace(), fsy]), fsy,
                                  [recognize.RawEvent(700.0, "notes", [])])
    notes = [r.getMessage() for r in caplog.records if "[note]" in r.getMessage()]
    assert len(notes) == 2 and all(m.startswith("page 1 @ 00:00.0, system 2, x=") for m in notes), notes


def test_split_tempo_outside_the_range_is_warned(monkeypatch, caplog: pytest.LogCaptureFixture) -> None:
    """Lead minor (c): a number split from touching digits after a tempo keyword but outside 30-300 is not applied and
    keeps the "without a confident number" WARNING (never silent)."""
    chars = [[("♩", 0.95), ("d", 0.3)], [(" ", 1.0)], [("m", 0.7), ("8", 0.6)]]
    crops = [np.ones((20, 8), np.uint8), None, np.ones((20, 30), np.uint8)]
    monkeypatch.setattr(annotations, "_text_lines", lambda *a, **k: [(chars, crops, 10.0)])
    monkeypatch.setattr(annotations, "_split_number", lambda *a, **k: 999)
    with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
        meta = annotations.read_meta([np.zeros((10, 10, 3), np.uint8)], SimpleNamespace(polarity="light", s=20.0))
    assert meta.tempo is None
    assert any("without a confident number" in r.getMessage() for r in caplog.records)


@pytest.mark.skipif(not MARLBORO.exists(), reason="marlboro video not found")
def test_isolated_stroke_mark_read_as_a_letter_is_kept(monkeypatch) -> None:
    """F-P24g (marlboro bar 62): the open box over the slash at x 1416 (view 20) scores closer to the letter 'M' than
    to a stroke on some frames. A mark standing alone on its line (no word around it) is not text: it stays a pick-
    stroke mark. Forced here: 'M' scores higher for every candidate, as on that frame."""
    from gp8tab import video
    cap = cv2.VideoCapture(str(MARLBORO))
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 11250)
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok
    frame = video._work(frame, 1.875)
    sy = staff.find_systems(frame, "light")[0]
    real = annotations.top_labels

    def letter_wins(crop, group):
        labels, sure = real(crop, group)
        return ([("M", 0.99)] + labels[1:], True) if group in ("chord", "meta") else (labels, sure)

    monkeypatch.setattr(annotations, "top_labels", letter_wins)
    page = SimpleNamespace(index=19, t0=0.0, image=frame, systems=[sy], late_image=None)
    marks = [m for m in annotations.stroke_marks(page, sy, "light", scale=1.875) if m.confident]
    annotations.clear_caches()
    assert any(abs(m.x - 1414) < 8 and m.stroke == "down" for m in marks), [(round(m.x), m.stroke) for m in marks]


def test_lone_letter_marks_never_make_a_stroke_style() -> None:
    """cr-p2 minor (ef6c906): a mark that reads closer to a letter but stands alone on its line (an unread one-letter
    chord name, a 'V') is a 'lone' candidate: it may attach to an event only in a video whose stroke style is already
    established from confident marks that are not lone - lone marks alone never establish one."""
    lone = [annotations.StrokeMark(100.0 * k, "down", True, 0.95, ("up", 0.3), True, 2.6, lone=True) for k in range(20)]
    assert annotations.stroke_style([lone[:10], lone[10:]]) is None
    plain = [annotations.StrokeMark(100.0 * k, "down", True, 0.95, ("up", 0.3), True, 2.6) for k in range(20)]
    assert annotations.stroke_style([plain[:10] + lone[:3], plain[10:]]) is not None


# --- Chord names over a 5-line staff (WP-B, "I See The Light": names 8-10 s above the TAB, into the notation reach) --

def _notation_page(name: str = "D7", s: float = 30.0, bar_number: str = "", volta: bool = False) -> np.ndarray:
    """A 5-line staff (spacing 0.67 s) 4.2 s above a 6-line TAB, a note in it whose stem rises 3.5 spacings above the
    staff, and `name` (Arial, 1.2 s) with its bottom 2.5 spacings above the staff at x=600 (over that stem's column
    range); optionally a bar number at the system's left edge 1.3 spacings above the staff and a volta bracket over
    the name, sharing its rows (light: bars 9 and 13)."""
    ink_, paper = (30,) * 3, (235,) * 3
    sp = round(0.67 * s)
    nt = int(6 * s)
    tab = nt + 4 * sp + int(4.2 * s)
    width = int(24 * s)
    img = np.full((int(tab + 9 * s), width, 3), paper, np.uint8)
    x0, t = int(1.5 * s), max(1, round(0.05 * s))
    for k in range(5):
        img[nt + k * sp:nt + k * sp + t, x0:width - x0] = ink_
    lines = [tab + round(k * s) for k in range(6)]
    for y in lines:
        img[y:y + t, x0:width - x0] = ink_
    for x in (x0, width // 2, width - x0 - t):
        img[nt:lines[-1] + t, x:x + t] = ink_
    for x in (width // 4, 3 * width // 4):
        digit = render_glyphs.tight(render_glyphs.render("0", _arial(0.85 * s)) >= 128).astype(bool)
        y0 = lines[2] - digit.shape[0] // 2
        img[lines[2]:lines[2] + t, x - 4:x + digit.shape[1] + 4] = paper
        img[y0:y0 + digit.shape[0], x:x + digit.shape[1]][digit] = ink_
    head_y = nt + 3 * sp
    cv2.ellipse(img, (520, head_y), (sp // 2 + 2, sp // 2), -20, 0, 360, ink_, -1)
    img[int(nt - 3.5 * sp):head_y, 520 + sp // 2:520 + sp // 2 + 2] = ink_      # its stem, up past the staff
    glyph = render_glyphs.tight(render_glyphs.render(name, _arial(1.2 * s)) >= 128).astype(bool)
    gy = int(nt - 2.5 * sp) - glyph.shape[0]
    img[gy:gy + glyph.shape[0], 600:600 + glyph.shape[1]][glyph] = ink_
    if bar_number:
        number = render_glyphs.render(bar_number, _arial(0.6 * s)) >= 128
        ny = nt - int(1.3 * sp) - number.shape[0]
        img[ny:ny + number.shape[0], x0:x0 + number.shape[1]][number] = ink_
    if volta:
        by = gy + int(0.7 * s)
        img[by - int(1.2 * s):by - int(1.2 * s) + 2, 250:700] = ink_
        img[by - int(1.2 * s):by, 250:252] = ink_
    return img


def test_chord_name_over_a_five_line_staff_is_read_and_attached_by_its_left_edge(caplog) -> None:
    """WP-B: with a 5-line staff the chord band is measured from its top line, the staff's own ink (a stem rising
    into the band) is not text, and the name is read whole although it reaches into the notation reach; it carries
    its left edge (names over notation are left-aligned with their note). A bar number at the system's left edge is
    no chord and no WARNING."""
    page = _page(_notation_page("D7", bar_number="17"), "dark")
    assert page.systems[0].notation is not None
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        got = annotations.read_chords(page, page.systems[0])
    annotations.clear_caches()
    assert [c.text for c in got] == ["D7"] and got[0].left is not None and abs(got[0].left - 600) <= 3
    assert not [r.getMessage() for r in caplog.records]


def test_digit_word_at_a_bar_start_over_a_tab_only_system_is_still_warned(caplog) -> None:
    """cr-text: the bar-number INFO applies over a 5-line staff only; over a TAB a digit word at a bar start in the
    chord band (a chord whose root is misread, '67' for 'G7') stays a WARNING."""
    img = _staff_page(text="67", text_x=_page(_staff_page(), "dark").systems[0].bars[1][0] + 3)
    page = _page(img, "dark")
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        got = annotations.read_chords(page, page.systems[0])
    annotations.clear_caches()
    assert got == [] and any("[text]" in r.getMessage() and "'67'" in r.getMessage() for r in caplog.records)


def test_volta_bracket_over_a_five_line_staff_is_not_part_of_a_chord_name() -> None:
    """WP-B: a volta bracket line sharing the name's rows is a line, not a character (light's '2.' bracket over 'C')."""
    page = _page(_notation_page("C", volta=True), "dark")
    got = annotations.read_chords(page, page.systems[0])
    annotations.clear_caches()
    assert [c.text for c in got] == ["C"]


def test_chord_name_over_a_tab_keeps_no_left_edge() -> None:
    """Over a TAB only, a name is still attached by its centre (spitz): read_chords leaves `left` unset."""
    page = _page(_staff_page(text="Am7"), "dark")
    got = annotations.read_chords(page, page.systems[0])
    annotations.clear_caches()
    assert [c.text for c in got] == ["Am7"] and got[0].left is None


def test_names_mask_drops_ink_joined_to_the_five_line_staff() -> None:
    """WP-B: text_mask(kind="names") keeps the rows above a 5-line staff, except ink joined to the staff there (stems,
    beams, heads above it); the plain text mask blanks the whole notation reach."""
    img = _notation_page("D7")
    sy = staff.find_systems(img, "dark")[0]
    raw = ink.ink_mask(img, "dark", sy.s)
    top, _, sp = sy.notation
    names = annotations.text_mask(raw, [sy], "names")
    plain = annotations.text_mask(raw, [sy])
    stem = (slice(int(top - 3.4 * sp), int(top - sp)), slice(520, 520 + int(sp)))
    name = (slice(int(top - 4 * sp), int(top - 2.5 * sp)), slice(600, 700))
    assert raw[stem].any() and not names[stem].any()
    assert names[name].sum() == raw[name].sum() and not plain[name].any()


# --- Metronome mark below the confident level (WP-D, "I See The Light": bold serif '♩=95' at 0.76 / 0.79 / 0.80) ---

_NOTE = [("♩", 0.76), ("2", 0.56), ("4", 0.55)]
_EQ = [("=", 0.96), (".", 0.79), ("m", 0.75)]


def _meta_of(lines: list[list], monkeypatch) -> annotations.MetaText:
    """read_meta over one blank source whose text lines are `lines` (character options, ' ' between words)."""
    monkeypatch.setattr(annotations, "_text_lines",
                        lambda *a, **k: [(chars, [None] * len(chars), 10.0) for chars in lines])
    profile = SimpleNamespace(polarity="dark", s=20.0)
    return annotations.read_meta([np.full((200, 400, 3), 235, np.uint8)], profile, where=["page 1 @ 00:00.0"])


def test_unconfident_metronome_mark_with_clear_digits_gives_the_tempo(monkeypatch, caplog) -> None:
    """A '♩' best label before a confident '=' and 2-3 digits, each >= TEMPO_MARK_MIN and MATCH_MARGIN over its
    runner-up, is the tempo (the short keyword alone would need a confident '♩')."""
    line = [_NOTE, _EQ, [("9", 0.79), ("g", 0.58)], [("5", 0.79), ("s", 0.69)], [(" ", 1.0)], [("C", 0.81), ("6", 0.79)]]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        meta = _meta_of([line], monkeypatch)
    assert meta.tempo == 95.0 and not caplog.records


@pytest.mark.parametrize("digits, why", [([[("9", 0.79), ("g", 0.58)], [("5", 0.70), ("s", 0.50)]], "low confidence"),
                                         ([[("9", 0.79), ("g", 0.75)], [("5", 0.79), ("s", 0.60)]], "low confidence"),
                                         ([[("9", 0.79), ("g", 0.58)]], "not 2-3 digits ending the word")])
def test_unclear_metronome_mark_is_warned_not_applied(digits: list, why: str, monkeypatch, caplog) -> None:
    """WP-D: a metronome mark that falls short (a digit too low, no margin, one digit only) is not applied, and never
    dropped silently: the WARNING gives the reason."""
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        meta = _meta_of([[_NOTE, _EQ] + digits], monkeypatch)
    warned = [r.getMessage() for r in caplog.records]
    assert meta.tempo is None and len(warned) == 1 and "[text] tempo mark" in warned[0] and "page 1" in warned[0]
    assert why in warned[0]


def test_fermata_over_the_tab_under_a_five_line_staff_is_read() -> None:
    """WP-E (light bars 35-36): with a 5-line staff above, the fermata over the TAB lies in the notation reach that
    the text mask blanks; read_fermatas reads it on a mask that keeps FERMATA_REACH_S above the TAB's top line."""
    img = _notation_page("D7")
    sy = staff.find_systems(img, "dark")[0]
    top = int(sy.string_y[0])
    cv2.ellipse(img, (300, top - 40), (25, 25), 0, 180, 360, (30, 30, 30), 4)         # 1.3 s above the top line
    cv2.circle(img, (300, top - 47), 4, (30, 30, 30), -1)
    page = _page(img, "dark")
    sy = page.systems[0]
    events = [recognize.RawEvent(x, "notes", []) for x in (240.0, 303.0, 350.0)]
    annotations.annotate(page, sy, events, "dark")
    annotations.clear_caches()
    assert [e.fermata for e in events] == [False, True, False]


@pytest.mark.parametrize("digits, value", [([("2", 0.9), ("9", 0.9)], "29"), ([("4", 0.9), ("0", 0.9), ("0", 0.9)], "400")])
def test_metronome_mark_out_of_range_is_warned_as_such(digits: list, value: str, monkeypatch, caplog) -> None:
    """qa-text M3: a clear metronome mark whose value is outside 30-300 is not applied, and its WARNING says so."""
    chars = [[(d, sc), ("s", 0.5)] for d, sc in digits]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        meta = _meta_of([[_NOTE, _EQ] + chars], monkeypatch)
    warned = [r.getMessage() for r in caplog.records]
    assert meta.tempo is None and len(warned) == 1 and f"{value} is out of range" in warned[0]


# --- ADR 0008: "H P over 0 (1) 0" - a flat arc on the top line, a letter on each side, over a grace fret -----------

# marlboro bar 3, view 1 (analysis/hp_marlboro/arc_rows.txt, native px, s = 17): the arc's rows +0.35 .. +0.06 s
_LOW_ARC = ["....................##....................",
            ".............###############..............",
            "..........######################..........",
            "........##########################........",
            ".......#########..........#########.......",
            "......######..................#######....."]


def _low_arc_page(letters: tuple[tuple[str, bool], ...] | None, monkeypatch, s: float = 17.0,
                  xs: tuple[int, ...] = (490, 508)) -> tuple[np.ndarray, np.ndarray, staff.System, SimpleNamespace]:
    """A TAB (s = 17, top line rows 200-201) with the marlboro arc right above the top line from x 480 and, per
    letter, a block 12 px tall 12 px above the arc that top_labels reads as (letter, sure): the first left of the arc's
    centre, the second right of it, or at `xs` (forced, as in _hopo_page). Returns the "text" mask, the "hopos" mask, the system,
    the page."""
    raw = np.zeros((400, 1000), np.uint8)
    for k in range(6):
        raw[200 + 17 * k:202 + 17 * k, 50:950] = 1
    for r, row in enumerate(_LOW_ARC):
        raw[194 + r, 480:480 + len(row)] = [c == "#" for c in row]
    shapes = {}
    for (letter, sure), x, w in zip(letters or (), xs, (8, 7)):
        raw[170:182, x:x + w] = 1
        shapes[(12, w)] = ([(letter, 0.9 if sure else 0.6), ("F", 0.5)], sure)
    real = annotations.top_labels
    monkeypatch.setattr(annotations, "top_labels",
                        lambda crop, group: shapes[crop.shape] if group == "chord" and crop.shape in shapes
                        else real(crop, group))
    sy = staff.System([200.5 + 17 * k for k in range(6)], s, 50, 950, [(50, 950)], None, [(48, 50), (950, 952)], [1])
    page = SimpleNamespace(index=0, t0=0.0, systems=[sy])
    return annotations.text_mask(raw, [sy]), annotations.text_mask(raw, [sy], "hopos"), sy, page


def _grace_events(frets: tuple[int, int, int] = (0, 1, 0), grace: bool = True) -> list:
    """origin (GP string 4) at the arc's left end, the destination at its right end with the grace fret between."""
    events = [recognize.RawEvent(x, "notes", [recognize.RawNote(4, f, False, False, None)])
              for x, f in ((440.0, 2), (490.0, frets[0]), (514.0, frets[2]), (560.0, 0))]
    if grace:
        events[2].grace, events[2].grace_x = recognize.RawNote(4, frets[1], False, False, None), 502.0
    return events


def _flags(events: list) -> list:
    return [(n.hopo_origin, n.hopo_dest) for e in events for n in e.notes + ([e.grace] if e.grace else [])]


def test_the_hopos_mask_keeps_the_rows_down_to_a_tab_only_top_line(monkeypatch) -> None:
    """ADR 0008 §1.2 step 3: over a TAB-only staff the "hopos" mask keeps the flat arc (rows above the top line's own
    rows) that the text mask blanks; over a 5-line staff it equals the text mask."""
    text, hopos, sy, _ = _low_arc_page(None, monkeypatch)
    arc = (slice(194, 199), slice(480, 522))
    assert not text[arc].any() and hopos[arc].any() and not hopos[199:].any()
    img = _notation_page("D7")
    nsy = staff.find_systems(img, "dark")[0]
    raw = ink.ink_mask(img, "dark", nsy.s)
    assert np.array_equal(annotations.text_mask(raw, [nsy], "hopos"), annotations.text_mask(raw, [nsy]))


def test_low_arc_accepts_the_marlboro_arc_and_rejects_other_shapes() -> None:
    """ADR 0008: the flat arc (bottom-row ink only at the ends, middle well above the ends) passes; a bar, an arc
    with ink under its middle, and two pieces do not."""
    arc = np.array([[c == "#" for c in row] for row in _LOW_ARC[:5]])[:, 7:36]
    assert annotations._low_arc(arc)
    assert not annotations._low_arc(np.ones((5, 30), bool))
    filled = arc.copy()
    filled[-1, 10:20] = True
    assert not annotations._low_arc(filled)
    split = arc.copy()
    split[:, 14:16] = False
    assert not annotations._low_arc(split)


@pytest.mark.parametrize("sure", [(True, True), (False, True), (True, False)])
def test_h_and_p_over_a_low_arc_chain_origin_grace_and_destination(sure, monkeypatch, caplog) -> None:
    """ADR 0008 (marlboro bars 3/7): 'H' left and 'P' right over a flat arc on the top line, 0 -> grace 1 -> 0: origin
    HopoOrigin, grace HopoDestination + HopoOrigin, destination HopoDestination; one of the letters may be unsure."""
    text, hopos, sy, page = _low_arc_page((("H", sure[0]), ("P", sure[1])), monkeypatch)
    events = _grace_events()
    with caplog.at_level(logging.INFO, logger="gp8tab.annotations"):
        annotations.read_hopos(text, page, sy, events, low=hopos)
    assert _flags(events) == [(False, False), (True, False), (False, True), (True, True), (False, False)]
    assert any("hammer-on/pull-off 0 -> 1 -> 0 on string 4 (grace)" in r.getMessage() for r in caplog.records)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_low_arc_is_read_only_with_the_hopos_mask(monkeypatch) -> None:
    """Without the "hopos" mask (a staff with notation: read_hopos gets none) the flat arc is not seen."""
    text, _, sy, page = _low_arc_page((("H", True), ("P", True)), monkeypatch)
    events = _grace_events()
    annotations.read_hopos(text, page, sy, events)
    assert not any(any(f) for f in _flags(events))


@pytest.mark.parametrize("letters, frets, grace, message", [
    ((("H", True), ("P", True)), (0, 1, 0), False, "'H'/'P' arc: no small fret between frets 0 and 0 on string 4"),
    ((("P", True), ("H", True)), (0, 1, 0), True, "'P'/'H' over frets 0 -> 1 -> 0 on string 4 (the letters do not "
                                                  "fit the frets)"),
    ((("H", True), ("H", True)), (0, 1, 0), True, "'H'/'H' over frets 0 -> 1 -> 0 on string 4"),
    ((("H", True), ("P", True)), (0, 0, 0), True, "'H'/'P' over frets 0 -> 0 -> 0 on string 4")])
def test_a_low_arc_chain_that_does_not_fit_is_warned_and_not_written(letters, frets, grace, message, monkeypatch,
                                                                     caplog) -> None:
    """ADR 0008 §1.4: arc + letters without a grace fret, or letters that do not fit the fret steps (equal frets within
    a step included): a [note] WARNING, no flag (the settle step then restores today's output)."""
    text, hopos, sy, page = _low_arc_page(letters, monkeypatch)
    events = _grace_events(frets, grace)
    with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
        annotations.read_hopos(text, page, sy, events, low=hopos)
    assert not any(any(f) for f in _flags(events))
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1 and message in said[0] and "[note]" in said[0] and said[0].endswith("not converted"), said


@pytest.mark.parametrize("letters", [None, (("H", False), ("P", False))])
def test_a_low_arc_without_sure_letters_is_skipped_silently(letters, monkeypatch, caplog) -> None:
    """ADR 0008: a flat arc on the top line with no letter (a tie) or only unsure ones is skipped at DEBUG - never the
    "without H or P" WARNING - and writes nothing."""
    text, hopos, sy, page = _low_arc_page(letters, monkeypatch)
    events = _grace_events((0, 1, 2))
    with caplog.at_level(logging.WARNING, logger="gp8tab.annotations"):
        annotations.read_hopos(text, page, sy, events, low=hopos)
    assert not any(any(f) for f in _flags(events)) and not caplog.records


def test_one_letter_centred_over_a_low_arc_joins_its_two_notes(monkeypatch, caplog) -> None:
    """ADR 0008 (the path that gave marlboro bar 56 its pull-off): a flat arc on the top line with one sure 'P'
    centred over it is read as today's single-letter arc: 1 -> 0 on its string, no grace involved."""
    text, hopos, sy, page = _low_arc_page((("P", True),), monkeypatch, xs=(497,))
    events = _grace_events((1, 1, 0), grace=False)
    with caplog.at_level(logging.INFO, logger="gp8tab.annotations"):
        annotations.read_hopos(text, page, sy, events, low=hopos)
    assert _flags(events) == [(False, False), (True, False), (False, True), (False, False)]
    assert any("pull-off 1 -> 0 on string 4" in r.getMessage() for r in caplog.records)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_low_arcs_needs_the_blanked_band_and_no_text_mask_arc(monkeypatch) -> None:
    """ADR 0008 (deviation 2): a flat arc is a low arc only if it reaches into the rows the text mask blanks above the
    top line, and overlaps no arc the text mask already shows."""
    _, hopos, sy, _ = _low_arc_page(None, monkeypatch)
    found = annotations._low_arcs(hopos, sy, [])
    assert len(found) == 1 and (found[0].x, found[0].y1) == (487, 199)
    assert annotations._low_arcs(np.roll(hopos, -12, axis=0), sy, []) == []          # wholly above the band
    assert annotations._low_arcs(hopos, sy, [annotations.Box(495, 190, 20, 6)]) == []   # a text-mask arc over it
