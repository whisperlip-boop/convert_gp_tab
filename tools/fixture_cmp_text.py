"""Developer tool module (not imported by the app): compare text annotations with the fixtures (WP6).

Chord names, pick-stroke marks, printed bar numbers, time signatures and capo/tempo/tuning text read by
gp8tab.annotations against tests/fixtures/<key>.json (truth read by eye). tools/fixture_cmp.py (notes, rhythm) is
unified with this module in WP7.
"""
import functools
import re

# located [text] WARNINGs that account for a fixture chord not read (lead / architect, WP6)
UNREAD = ("unreadable chord label", "possible chord with unreadable root", "an unreadable mark follows",
          "with a period", "unreadable mark in the chord line")
UNSURE = re.compile(r"x=(\d+)(?: \(working px\))?: \[text\] chord '[^']*' (?:read with uncertain|uncertain:)")

# capo / tempo / tuning text per video (architecture §8 WP6; summer and interstellar have none). None = not
# gated: chauchau's tuning notice is a known limitation (touching serif "un" reads as a confident 'm'; lead, WP6)
META = {"summer": (None, None, False), "interstellar": (None, None, False), "mishiranu": (3, None, False),
        "dream": (6, 71.0, False), "chauchau": (None, 115.0, None)}


def chords_agree(got: list[tuple[str, bool]], want: list[str], unread: int) -> bool:
    """The chords read (text, read uncertain) agree with the fixture's, in order, except that a chord read uncertain
    (located WARNING) may be wrong or extra, and each fixture chord not read is covered by one located [text]
    WARNING of an unreadable mark (`unread` of them on the page). A confident wrong chord never agrees."""
    @functools.cache
    def fits(i: int, j: int, left: int) -> bool:
        if i == len(got):
            return len(want) - j <= left
        text, unsure = got[i]
        if j < len(want) and text == want[j] and fits(i + 1, j + 1, left):
            return True
        if unsure and (fits(i + 1, j, left) or (j < len(want) and fits(i + 1, j + 1, left))):
            return True
        return j < len(want) and left > 0 and fits(i, j + 1, left - 1)
    return fits(0, 0, unread)


def chord_truth(page: dict) -> list[str]:
    return [c[0] for b in page["bars"] for c in sorted(b.get("chords", []), key=lambda c: c[1])]


def stroke_truth(page: dict) -> list[str]:
    return [e["stroke"] for b in page["bars"] for e in b["events"] if e.get("stroke")]


def compare_page(page: dict, chords: list, warnings: list[str], marks: list, bar_numbers: dict[int, int],
                 meters: dict[int, tuple[int, int]]) -> list[str]:
    """Differences of one fixture page (empty = agrees).

    Args:
        page: The fixture page.
        chords: RawChords read on the page, left to right.
        warnings: The [text] WARNING messages logged while reading them.
        marks: annotations.StrokeMark of the page in the video's stroke style; the confident ones in x order must be
            the fixture's strokes.
        bar_numbers: Bar slot -> number kept (consistent_bar_numbers); each must equal the fixture's bar_no.
        meters: Bar slot -> time signature read; must equal the page's printed one (text 'time_sig') on bar 0.
    """
    out = []
    unsure = {m.group(1) for w in warnings if (m := UNSURE.search(w))}
    got = [(c.text, f"{c.x:.0f}" in unsure) for c in chords]
    if not chords_agree(got, chord_truth(page), sum(any(u in w for u in UNREAD) for w in warnings)):
        out.append(f"chords {got} vs {chord_truth(page)}")
    read = [m.stroke for m in marks if m.confident]
    if read != stroke_truth(page):
        out.append(f"strokes {''.join(r[0] for r in read)} vs {''.join(w[0] for w in stroke_truth(page))}")
    want_no = [b.get("bar_no") for b in page["bars"]]
    wrong = {k: n for k, n in bar_numbers.items() if k >= len(want_no) or want_no[k] != n}
    if wrong:
        out.append(f"bar numbers {wrong} vs {want_no}")
    printed = page["text"].get("time_sig")
    want_meter = {0: tuple(printed)} if isinstance(printed, list) else {}
    if meters != want_meter:
        out.append(f"time signatures {meters} vs {want_meter}")
    return out


def confident_by_position(got: list[tuple[str, bool]], want: list[str]) -> tuple[int, int]:
    """(right, wrong) confident chords of a page by position (WP7 7.1): the confident readings in x order matched to
    the fixture's names in order (longest common subsequence); a confident chord outside the match is wrong."""
    sure = [text for text, unsure in got if not unsure]
    table = [[0] * (len(want) + 1) for _ in range(len(sure) + 1)]
    for i, a in enumerate(sure):
        for j, b in enumerate(want):
            table[i + 1][j + 1] = table[i][j] + 1 if a == b else max(table[i][j + 1], table[i + 1][j])
    right = table[len(sure)][len(want)]
    return right, len(sure) - right
