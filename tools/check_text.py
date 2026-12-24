"""Developer tool (not imported by the app): the WP6 gate for gp8tab.annotations (architecture §8, lead).

    python tools/check_text.py golden              summer: every page of video.scan, per page and bar, vs the golden
    python tools/check_text.py fixtures [key ...]  chords, strokes, bar numbers, time signatures per fixture page and
                                                   capo/tempo/tuning text (screens + first TAB pages) per video
    python tools/check_text.py lovo [key ...]      chord names leave-one-video-out (0 confident wrong, by position);
                                                   without keys also the stroke and meter groups

Videos are read one at a time. Exit code 0 when every gate passes.
"""
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gp8tab import annotations, glyphs, layout, recognize, staff, video  # noqa: E402
import build_glyphs  # noqa: E402
import fixture_cmp_text  # noqa: E402
import render_glyphs  # noqa: E402

KEYS = ("summer", "interstellar", "mishiranu", "dream", "chauchau")


class _Keep(logging.Handler):
    """Collects the [text] WARNING messages of gp8tab.annotations."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        if "[text]" in record.getMessage():
            self.messages.append(record.getMessage())


def _fixture(key: str) -> dict:
    return json.loads((ROOT / "tests" / "fixtures" / f"{key}.json").read_text(encoding="utf-8"))


def _page(image, index: int, t0: float) -> tuple[object, str]:
    polarity = staff.detect_polarity(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    systems = staff.find_systems(image, polarity)
    return type("Page", (), {"image": image, "systems": systems, "index": index, "t0": t0})(), polarity


def golden() -> bool:
    """Summer: chord names and strokes of every bar (repeats included) equal the golden's (125 chords, 641 strokes)."""
    path = ROOT / "Summer time [サマータイム].mp4"
    profile = video.probe(path)
    scan = video.scan(path, lambda f, m: None, profile)
    gold = json.loads((ROOT / "tests" / "golden" / "summer_time.json").read_text(encoding="utf-8"))["bars"]
    reads = [(p, [recognize.read_system(p.ink, sy, p.index, j, p.t0, profile.work_scale)
                  for j, sy in enumerate(p.systems)]) for p in scan.pages if p.systems]
    recognize.consensus([r for _, rs in reads for r in rs])
    bars: list[tuple[int, list[str], list[str]]] = []
    t = time.perf_counter()
    text = [[annotations.read_text(page, sy, profile.polarity, scale=profile.work_scale) for sy in page.systems]
            for page, _ in reads]                                        # one read per page, as the pipeline will
    style = annotations.stroke_style([[m for _, marks in per for m in marks] for per in text])
    for (page, rs), per in zip(reads, text):
        per_page = []
        for read, sy, (chords, marks) in zip(rs, page.systems, per):
            raw = recognize.finalize(read)
            events = sorted([e for b in raw for e in b.events], key=lambda e: e.x)
            annotations.attach_strokes(page, sy, marks, events, style, profile.work_scale)
            for b in raw:
                per_page.append((page.index, [c.text for c in chords if b.x0 <= c.x < b.x1],
                                 [e.stroke for e in b.events if e.stroke]))
        bars += per_page * page.repeat
    seconds = (time.perf_counter() - t) / max(1, len(reads))
    bad = 0
    for k, ((index, chords, strokes), gb) in enumerate(zip(bars, gold)):
        want_c = [b["chord"] for b in gb if b.get("chord")]
        want_s = [b["stroke"] for b in gb if b.get("stroke")]
        if chords != want_c or strokes != want_s:
            bad += 1
            print(f"  bar {k + 1} (page {index}): chords {chords} vs {want_c}, strokes {strokes} vs {want_s}")
    n_c = sum(len(c) for _, c, _ in bars)
    n_s = sum(len(s) for _, _, s in bars)
    ok = bad == 0 and len(bars) == len(gold)
    print(f"golden summer: {len(bars)} bars (golden {len(gold)}), chords {n_c}, strokes {n_s}, bars differing {bad}; "
          f"annotations {seconds:.2f} s/page -> {'PASS' if ok else 'FAIL'}")
    return ok


def fixtures(keys: list[str]) -> bool:
    ok = True
    keep = _Keep()
    logging.getLogger("gp8tab.annotations").addHandler(keep)
    for key in keys:
        fx = _fixture(key)
        cap = cv2.VideoCapture(str(ROOT / fx["video"]))
        bad = 0
        rows = []
        spacings = []
        for k, p in enumerate(fx["pages"]):
            cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
            okf, img = cap.read()
            if not okf:
                print(f"  {key} t={p['t']}: frame unreadable")
                bad += 1
                continue
            page, polarity = _page(img, k, p["t"])
            keep.messages.clear()
            chords = [c for sy in page.systems for c in annotations.read_chords(page, sy, polarity)]
            warned = list(keep.messages)
            marks = [m for sy in page.systems for m in annotations.stroke_marks(page, sy, polarity)]
            numbers = annotations.read_bar_numbers(page, page.systems[0], polarity)
            meters = annotations.read_time_signatures(page, page.systems[0], polarity)
            rows.append((p, chords, warned, marks, numbers, meters))
            spacings.append(page.systems[0].s)
        cap.release()
        # per-video styles (strokes, bar numbers, clipped chords) from all its fixture pages, pages in time order
        style = annotations.stroke_style([r[3] for r in rows])
        restored = annotations.settle_clipped([c for r in rows for c in r[1]], float(np.median(spacings)))
        rows.sort(key=lambda r: r[0]["t"])
        kept = annotations.consistent_bar_numbers([r[4] for r in rows])
        unsure = unsure_wrong = printed = read_no = 0
        for (p, chords, warned, marks, _, meters), numbers in zip(rows, kept):
            styled = [m for m in marks if annotations.in_style(m, style)]
            diff = fixture_cmp_text.compare_page(p, chords, warned, styled,
                                                 numbers, meters)
            for d in diff:
                print(f"  {key} t={p['t']}: {d}")
            bad += bool(diff)
            truth = fixture_cmp_text.chord_truth(p)
            unsure += sum(c.uncertain for c in chords)
            unsure_wrong += sum(c.uncertain and c.text not in truth for c in chords)
            printed += sum(b.get("bar_no") is not None for b in p["bars"][:1])
            read_no += len(numbers)
        print(f"  {key}: clipped chords made confident {restored}; uncertain chords {unsure}, of them differing/extra "
              f"{unsure_wrong}; bar numbers read "
              f"{read_no} (first bars numbered in the fixture: {printed}); stroke style {style}")
        sure_wrong = sum(fixture_cmp_text.confident_by_position([(c.text, c.uncertain) for c in r[1]],
                                                                fixture_cmp_text.chord_truth(r[0]))[1] for r in rows)
        print(f"  {key}: confident wrong chords {sure_wrong}")
        bad += sure_wrong
        meta = _meta(key, fx)
        want = fixture_cmp_text.META[key]
        good_meta = (meta.capo, meta.tempo) == want[:2] and want[2] in (None, meta.tuning_text)
        print(f"fixtures {key}: {len(fx['pages'])} pages, {bad} differing; meta capo {meta.capo} tempo {meta.tempo} "
              f"tuning {meta.tuning_text} (want {want}) -> {'PASS' if not bad and good_meta else 'FAIL'}")
        ok &= not bad and good_meta
    logging.getLogger("gp8tab.annotations").removeHandler(keep)
    return ok


def _meta(key: str, fx: dict) -> annotations.MetaText:
    """read_meta as WP7 calls it: the scan's screens and first META_TEXT_PAGES TAB pages one by one, and the static
    overlay of META_RUN_FRAMES frames spread over each screen and over the first META_RUN_PAGES TAB pages."""
    path = ROOT / fx["video"]
    profile = video.probe(path)
    scan = video.scan(path, lambda f, m: None, profile)
    pages = [p for p in scan.pages if p.systems][:layout.META_TEXT_PAGES]
    images = [s.image for s in scan.screens] + [p.image for p in pages]
    tab = [p for p in scan.pages if p.systems][:layout.META_RUN_PAGES]
    spans = [(sc.first_frame, sc.last_frame) for sc in scan.screens]          # stable within a screen segment
    if tab:
        spans.append((tab[0].first_frame, tab[-1].last_frame))                # the overlay over the first pages
    runs = []
    cap = cv2.VideoCapture(str(path))
    for a, b in spans:
        run = []
        for f in np.linspace(a, b, layout.META_RUN_FRAMES).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            okf, img = cap.read()
            if okf:
                run.append(video._work(img, profile.work_scale))
        runs.append(run)
    cap.release()

    def clock(frame: int) -> str:
        m, sec = divmod(frame / scan.fps, 60)
        return f"{int(m):02d}:{sec:04.1f}"

    where = ([f"screen @ {clock(sc.first_frame)}" for sc in scan.screens]
             + [f"page {p.index + 1} @ {clock(p.first_frame)}" for p in pages]
             + [f"screen @ {clock(a)}-{clock(b)} (stable overlay)" for a, b in spans[:len(scan.screens)]]
             + ([f"pages 1-{len(tab)} @ {clock(tab[0].first_frame)}-{clock(tab[-1].last_frame)} (stable overlay)"]
                if tab else []))
    return annotations.read_meta(images, profile, [[] for _ in scan.screens] + [p.systems for p in pages], runs,
                                 where=where)


def lovo(keys: list[str]) -> bool:
    """Chord names with the chord references rebuilt without the video's own crops: 0 confident wrong, matched by
    position (the confident readings in x order against the fixture's names in order)."""
    synth = render_glyphs.crops("chord")
    original = glyphs.references
    keep = _Keep()
    logging.getLogger("gp8tab.annotations").addHandler(keep)
    bad = 0
    try:
        for key in keys:
            labels, sources, vecs = build_glyphs.dedupe(synth + [h for h in build_glyphs.harvested("chord")
                                                                 if h[1] != key])
            refs = glyphs.make_references(labels, vecs, sources)
            glyphs.references = lambda group, refs=refs: refs if group == "chord" else original(group)
            annotations._TOP_CACHE.clear()
            fx = _fixture(key)
            cap = cv2.VideoCapture(str(ROOT / fx["video"]))
            right = wrong = 0
            for k, p in enumerate(fx["pages"]):
                cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
                okf, img = cap.read()
                if not okf:
                    continue
                page, polarity = _page(img, k, p["t"])
                keep.messages.clear()
                chords = [c for sy in page.systems for c in annotations.read_chords(page, sy, polarity)]
                truth = fixture_cmp_text.chord_truth(p)
                r, w = fixture_cmp_text.confident_by_position([(c.text, c.uncertain) for c in chords], truth)
                right, wrong = right + r, wrong + w
                if w:
                    print(f"  CONFIDENT WRONG {key} t={p['t']}: {[c.text for c in chords if not c.uncertain]} "
                          f"(fixture {truth})")
            cap.release()
            bad += wrong
            print(f"lovo {key}: confident chord names right {right}, wrong {wrong}")
    finally:
        glyphs.references = original
        annotations._TOP_CACHE.clear()
        logging.getLogger("gp8tab.annotations").removeHandler(keep)
    print("lovo:", "PASS" if bad == 0 else "FAIL", "(0 confident wrong chord names)")
    return bad == 0


def _held_out(group: str, key: str) -> glyphs.References:
    """The group's references rebuilt without the video's own harvested crops."""
    labels, sources, vecs = build_glyphs.dedupe(render_glyphs.crops(group)
                                                + [h for h in build_glyphs.harvested(group) if h[1] != key])
    return glyphs.make_references(labels, vecs, sources)


def lovo_strokes_meter() -> bool:
    """Leave-one-video-out for the stroke group (summer, mishiranu, chauchau: confident marks of the video's stroke
    style matched in x order to the fixture's strokes; 0 confident wrong, misses reported) and the meter group
    (chauchau, interstellar: every time signature read is the printed one)."""
    original = glyphs.references
    bad = 0
    try:
        for group, keys in (("stroke", ["summer", "mishiranu", "chauchau"]), ("meter", ["chauchau", "interstellar"])):
            for key in keys:
                refs = _held_out(group, key)
                glyphs.references = lambda g, refs=refs, group=group: refs if g == group else original(g)
                annotations._TOP_CACHE.clear()
                fx = _fixture(key)
                cap = cv2.VideoCapture(str(ROOT / fx["video"]))
                rows = []
                for k, p in enumerate(fx["pages"]):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, p["frame"])
                    okf, img = cap.read()
                    if not okf:
                        continue
                    page, polarity = _page(img, k, p["t"])
                    if group == "stroke":
                        marks = [m for sy in page.systems for m in annotations.stroke_marks(page, sy, polarity)]
                        rows.append((p, marks))
                    else:
                        rows.append((p, annotations.read_time_signatures(page, page.systems[0], polarity)))
                cap.release()
                wrong = right = missed = 0
                if group == "stroke":
                    style = annotations.stroke_style([m for _, m in rows])
                    for p, marks in rows:
                        got = [(m.stroke, False) for m in marks if m.confident and annotations.in_style(m, style)]
                        truth = fixture_cmp_text.stroke_truth(p)
                        r, w = fixture_cmp_text.confident_by_position(got, truth)   # in-order match, as chords
                        right, wrong, missed = right + r, wrong + w, missed + len(truth) - r
                else:
                    for p, meters in rows:
                        printed = p["text"].get("time_sig")
                        wrong += meters not in ({}, {0: tuple(printed)} if isinstance(printed, list) else {})
                bad += wrong
                detail = f", confident right {right}, missed {missed}" if group == "stroke" else ""
                print(f"lovo {group} {key}: {len(rows)} pages, confident wrong {wrong}{detail}")
    finally:
        glyphs.references = original
        annotations._TOP_CACHE.clear()
    print("lovo stroke/meter:", "PASS" if bad == 0 else "FAIL")
    return bad == 0


def main(argv: list[str]) -> int:
    need = ROOT / "tests" / ("golden" if argv[:1] == ["golden"] else "fixtures")
    if not need.is_dir():           # the public repository has no transcriptions of third-party arrangements
        print(f"skipped: {need} is not in this checkout")
        return 0
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger("gp8tab.annotations").setLevel(logging.WARNING)      # the [text] WARNINGs are gate input
    mode, keys = (argv[0] if argv else "fixtures"), (argv[1:] or None)
    if mode == "golden":
        return 0 if golden() else 1
    if mode == "lovo":
        chords = lovo(keys or ["summer", "mishiranu", "dream"])
        return 0 if chords and (keys or lovo_strokes_meter()) else 1
    return 0 if fixtures(keys or list(KEYS)) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
