"""Chord names, pick-stroke marks, time signatures and capo/tempo/tuning text (architecture §4.5, ADR 0005)."""
import dataclasses
import itertools
import logging
import re
from dataclasses import dataclass

import cv2
import numpy as np

from . import glyphs, ink, layout, staff
from .recognize import RawChord, where

log = logging.getLogger(__name__)

# ADR 0005 §3: ROOT ACC? QUAL? EXT* SUS? (/ROOT ACC?)?, extensions optionally parenthesised; the extension digits are
# the musical ones (a '1' or '8' after a chord is a misread '7' or '6', never a chord tone); SUS is a suspension after
# the extensions ('D7sus4', 'B7sus4': light)
_DEG = r"(?:2|4|5|6|7|9|11|13)"
_EXT = rf"(?:[b#]?{_DEG}|\([b#]?{_DEG}\))"
_SUS = r"(?:sus[24])?"
CHORD_RE = re.compile(rf"[A-G][#b]?(?:maj|min|dim|aug|sus|add|m|M|\+|-|°)?{_EXT}*{_SUS}(?:/[A-G][#b]?)?")
# architect (WP6): when no musical reading fits, a '1' or '8' extension is accepted, and that chord is uncertain
_LOOSE = r"(?:2|4|5|6|7|9|11|13|1|8)"
_LOOSE_EXT = rf"(?:[b#]?{_LOOSE}|\([b#]?{_LOOSE}\))"
CHORD_LOOSE_RE = re.compile(rf"[A-G][#b]?(?:maj|min|dim|aug|sus|add|m|M|\+|-|°)?{_LOOSE_EXT}*{_SUS}(?:/[A-G][#b]?)?")
SUFFIX_RE = re.compile(rf"(?:[#b]?(?:maj|min|dim|aug|sus|add|m|M|\+|-|°){_EXT}*|[#b]?{_EXT}+){_SUS}(?:/[A-G][#b]?)?")
REJECT_LABELS = frozenset({"P", "H", "T", "other"})     # technique letters, rehearsal letters, notation ink
_NORMALISE = str.maketrans({"♯": "#", "♭": "b", "−": "-"})

Options = list[tuple[str, float]]      # top labels of one character crop, best first
ROOTS = frozenset("ABCDEFG")
DIGITS = set("0123456789")
LABEL_TEXT = {"slash": "/"}             # reference labels that are not the character itself (folder-safe names)


@dataclass
class Chord(RawChord):
    """A chord name read (RawChord) with its uncertainty (lead, WP6: WP7 counts and lists uncertain chords) and
    whether its characters touch the frame's top edge (WP7 7.1: counted per system, one notice per video)."""
    uncertain: bool = False
    clipped: bool = False
    cap: float = 0.0                # height of its root character, px (settle_clipped compares it with the video's)
    whole_read: bool = False        # read confidently apart from touching the frame top


@dataclass
class Decoded:
    """The best chord string of a word, its mean character score, and the 0-based character positions that were not
    read confidently (best label not confident, or a lower-ranked label chosen to fit the grammar)."""
    text: str
    score: float
    uncertain: list[int]
    loose: bool = False                     # read with CHORD_LOOSE_RE (a '1' / '8' extension)


def normalise(text: str) -> str:
    """ADR 0005 §3 normal form: '♯' -> '#', '♭' -> 'b', '−' -> '-', no spaces."""
    return text.translate(_NORMALISE).replace(" ", "")


def is_chord(text: str) -> bool:
    return CHORD_RE.fullmatch(normalise(text)) is not None


def decode(chars: list[list[list[Options]]], confident: list[list[list[bool]]],
           grammar: re.Pattern = CHORD_RE) -> Decoded | None:
    """Grammar-constrained decoding of one word (ADR 0005 §3).

    Args:
        chars: Per character of the word, its segmentations (one crop, or two when the character is wide and is
            also tried as a touching pair); per piece of a segmentation, its top labels with scores, best first.
        confident: Same nesting as `chars` down to the piece: whether the piece's best label is confident.
        grammar: CHORD_RE, or CHORD_LOOSE_RE for the second pass (its '1' / '8' extension digits are uncertain).

    Returns:
        The highest mean-scoring label string that is a chord name, or None if no combination is. The root is the
        first piece's best label (never a lower-ranked one); labels under MATCH_FLOOR are never used; a segmentation
        of more than CHORD_MAX_CHARS pieces is not a chord name.
    """
    best: Decoded | None = None
    for segs in itertools.product(*[range(len(c)) for c in chars]):
        pieces = [(i, p) for i, k in enumerate(segs) for p in chars[i][k]]
        if len(pieces) > layout.CHORD_MAX_CHARS:
            continue
        sure = [s for i, k in enumerate(segs) for s in confident[i][k]]
        # a label under MATCH_FLOOR is not a reading of that piece (glyphs.Match 'not readable': a boxed rehearsal
        # letter above summer's chords scores 0.46 as 'D')
        ranks = [[r for r in range(1 if j == 0 else min(layout.CHORD_TOP_K, len(p))) if p[r][1] >= layout.MATCH_FLOOR]
                 for j, (_, p) in enumerate(pieces)]
        for pick in itertools.product(*ranks):
            text = normalise("".join(LABEL_TEXT.get(pieces[j][1][r][0], pieces[j][1][r][0])
                                     for j, r in enumerate(pick)))
            if grammar.fullmatch(text) is None:
                continue
            score = sum(pieces[j][1][r][1] for j, r in enumerate(pick)) / len(pick)
            if best is None or score > best.score:
                odd = set() if grammar is CHORD_RE else {pieces[j][0] for j, r in enumerate(pick)
                                                        if pieces[j][1][r][0] in ("1", "8")}
                unsure = sorted({pieces[j][0] for j, r in enumerate(pick) if r > 0 or not sure[j]} | odd)
                best = Decoded(text, score, unsure, grammar is not CHORD_RE)
    return best


@dataclass
class Box:
    """One ink component (or merged components) of the text mask, page pixels."""
    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h


def text_mask(mask: np.ndarray, systems: list[staff.System], kind: str = "text") -> np.ndarray:
    """The ink outside every staff band (ADR 0005 §1), full width: each TAB staff +- TEXT_STAFF_MARGIN_S and its
    rhythm band (stems and beams, RHYTHM_BAND_S below the bottom line); with a 5-line staff above the TAB, from
    NOTATION_REACH of its spacings above its top line down to the TAB. Other kinds differ only there:
    "names" (the chord pass) blanks that staff only from TEXT_STAFF_MARGIN_S of its spacings above its top line and
    removes the ink joined to it above (stems, beams, note heads): chord names printed over the notation reach into
    its reach (light: their bottoms 2.4-4 spacings above the staff) and stay whole. "fermatas" (read_fermatas) keeps
    the rows within FERMATA_REACH_S above the TAB's top line, where the fermatas over the TAB sit (light bars 35-36).
    "hopos" (read_hopos, ADR 0008) keeps, over a TAB-only staff, the rows down to its top line itself (the
    _without_lines convention): a flat H/P arc whose ends touch that line (marlboro bars 3/7)."""
    out = mask.astype(bool).copy()
    for sy in systems:
        m = layout.TEXT_STAFF_MARGIN_S * sy.s
        edge = int(np.floor(sy.string_y[0])) - 1 if kind == "hopos" and sy.notation is None else int(sy.string_y[0] - m)
        out[max(0, edge):int(np.ceil(sy.string_y[-1] + layout.RHYTHM_BAND_S * sy.s)) + 1] = False
        if sy.notation is None:
            continue
        top, _, spacing = sy.notation
        if kind == "names":
            edge = max(0, int(top - layout.TEXT_STAFF_MARGIN_S * spacing))
            out[edge:int(sy.string_y[0]) + 1] = False
            if edge > 0:
                _, labels = cv2.connectedComponents(out[:edge].astype(np.uint8), connectivity=8)
                joined = np.unique(labels[edge - 1][labels[edge - 1] > 0])
                out[:edge][np.isin(labels, joined)] = False
            continue
        # a 5-line staff, its ledger/stem reach above it and everything down to the TAB is notation, never
        # text (lead, WP6: interstellar's stems, beams and note heads)
        bottom = int(sy.string_y[0] - layout.FERMATA_REACH_S * sy.s) if kind == "fermatas" else int(sy.string_y[0]) + 1
        out[max(0, int(top - layout.NOTATION_REACH * spacing)):max(0, bottom)] = False
    if systems:
        _unjoin(out, systems[0].s)
    return out


def _unjoin(mask: np.ndarray, s: float) -> None:
    """In place: a component taller than TEXT_UNJOIN_S keeps only what survives an opening of TEXT_OPEN_S, so a
    character touching a thin line of the live video behind it (summer: the '7' of "m7" on the guitar edge) stands
    alone again; character strokes are thicker than the opening."""
    n, labels, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    k = max(2, round(layout.TEXT_OPEN_S * s))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    for j in range(1, n):
        x, y, w, h = st[j, :4]
        if h <= layout.TEXT_UNJOIN_S * s:
            continue
        part = (labels[y:y + h, x:x + w] == j).astype(np.uint8)
        kept = cv2.morphologyEx(part, cv2.MORPH_OPEN, kernel)
        mask[y:y + h, x:x + w] &= ~((part > 0) & (kept == 0))


def components(mask: np.ndarray, s: float) -> list[Box]:
    """Ink components at least TEXT_MIN_S in one direction (one lying inside another's box is part of it); a dot
    (at most TEXT_DOT_MAX_S tall) stacked over a
    character-sized component and overlapping >= TEXT_X_OVERLAP of the narrower one in x is merged with it (the dot
    of an 'i' or 'j', the bars of '='; ADR 0005 §1)."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = [Box(*map(int, st[k, :4])) for k in range(1, n) if max(st[k, 2], st[k, 3]) >= layout.TEXT_MIN_S * s]
    # ink inside another component's box belongs to it: a framed rehearsal letter (summer's boxed "A") is one mark
    boxes = [b for b in boxes if not any(o is not b and o.x <= b.x and b.x1 <= o.x1 and o.y <= b.y and b.y1 <= o.y1
                                         for o in boxes)]
    boxes.sort(key=lambda b: b.x)
    merged: list[Box] = []
    for b in boxes:
        for i, m in enumerate(merged):
            overlap = min(b.x1, m.x1) - max(b.x, m.x)
            gap = max(b.y, m.y) - min(b.y1, m.y1)
            if (overlap >= layout.TEXT_X_OVERLAP * min(b.w, m.w) and gap <= layout.TEXT_DOT_GAP_S * s
                    and min(b.h, m.h) <= layout.TEXT_DOT_MAX_S * s and max(b.h, m.h) <= layout.CHAR_H_S[1] * s):
                x, y = min(b.x, m.x), min(b.y, m.y)
                merged[i] = Box(x, y, max(b.x1, m.x1) - x, max(b.y1, m.y1) - y)
                break
        else:
            merged.append(b)
    return sorted(merged, key=lambda b: b.x)


def lines_of(boxes: list[Box]) -> list[list[Box]]:
    """Text lines (ADR 0005 §1): a box joins the line whose core (median top to median bottom of its boxes) it
    overlaps by >= TEXT_Y_OVERLAP of the shorter of the two, at most TEXT_LINE_H[1] x its median height and at least
    1 / TEXT_LINE_H[0] of it (punctuation stays in its line, a title glyph does not join small text); no
    chaining, so stacked lines (a tuning block) stay apart."""
    lines: list[list[Box]] = []
    for b in sorted(boxes, key=lambda b: (b.y + b.y1) / 2):
        best, overlap = None, 0.0
        for line in lines:
            top, bottom = float(np.median([o.y for o in line])), float(np.median([o.y1 for o in line]))
            height = float(np.median([o.h for o in line]))
            if b.h > layout.TEXT_LINE_H[1] * height or height > layout.TEXT_LINE_H[0] * b.h:
                continue                        # other text beside it (chauchau's title next to its tuning block)
            share = (min(b.y1, bottom) - max(b.y, top)) / max(1.0, min(b.h, bottom - top))
            if share >= layout.TEXT_Y_OVERLAP and share > overlap:
                best, overlap = line, share
        if best is not None:
            best.append(b)
        else:
            lines.append([b])
    return [sorted(line, key=lambda b: b.x) for line in lines]


def words_of(line: list[Box]) -> list[list[Box]]:
    """Words of one line: a gap of at least TEXT_WORD_GAP x the line's median character height starts a new word."""
    height = float(np.median([b.h for b in line]))
    words: list[list[Box]] = []
    for b in line:
        if words and b.x - max(o.x1 for o in words[-1]) < layout.TEXT_WORD_GAP * height:
            words[-1].append(b)
        else:
            words.append([b])
    return words


def top_labels(crop: np.ndarray, group: str) -> tuple[Options, bool]:
    """The CHORD_TOP_K best labels of a crop with scores, and whether the best is confident (score and margin).
    Cached per crop content (splitting and joining read the same pieces many times)."""
    key = (group, crop.shape, np.packbits(crop.astype(bool)).tobytes())
    if key not in _TOP_CACHE:
        if len(_TOP_CACHE) > layout.TOP_CACHE_MAX:
            _TOP_CACHE.clear()
        _TOP_CACHE[key] = _top_labels(crop, group)
    return _TOP_CACHE[key]


_TOP_CACHE: dict[tuple, tuple[Options, bool]] = {}


def _top_labels(crop: np.ndarray, group: str) -> tuple[Options, bool]:
    refs = glyphs.references(group)
    row = glyphs.label_scores(glyphs.normalize(crop)[None], refs)[0]
    order = np.argsort(row)[::-1][:max(2, layout.CHORD_TOP_K)]
    best = [(refs.labels[j], float(row[j])) for j in order]
    sure = glyphs.Match(best[0][0], best[0][1], best[1][0], best[1][1]).confident
    return best[:layout.CHORD_TOP_K], sure


def _tight(crop: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(crop)
    return crop[ys.min():ys.max() + 1, xs.min():xs.max() + 1] if ys.size else crop


def split(crop: np.ndarray, char_w: float, group: str = "chord") -> list[np.ndarray] | None:
    """A wide crop as touching characters (ADR 0005 §2 'tried as two', applied again to a piece that is still
    wide: summer's 'DM7' and 'G#dim7', chauchau's 'Tun'). A cut is a local ink minimum of the columns between
    SPLIT_MARGIN and 1 - SPLIT_MARGIN of the piece; each side is one confident character or, when still wider than
    CHAR_SPLIT_W x char_w, splits again. Of all such segmentations the one with the best mean score.

    Returns:
        The pieces (tight crops), or None when the crop cannot be read as touching confident characters.
    """
    cols = crop.sum(axis=0)
    cache: dict[tuple[int, int], tuple[float, int, list[np.ndarray]] | None] = {}

    def single(a: int, b: int) -> tuple[float, int, list[np.ndarray]] | None:
        piece = _tight(crop[:, a:b])
        if not piece.any():
            return None
        labels, sure = top_labels(piece, group)
        return (labels[0][1], 1, [piece]) if sure else None

    def best(a: int, b: int, whole: bool) -> tuple[float, int, list[np.ndarray]] | None:
        """(score sum, pieces, crops) of columns a:b: one character unless `whole` asks for a split."""
        if (a, b, whole) in cache:
            return cache[(a, b, whole)]
        out = None if whole else single(a, b)
        if b - a > layout.CHAR_SPLIT_W * char_w:
            w = b - a
            lo = a + max(1, int(layout.SPLIT_MARGIN * w))
            hi = a + min(w - 1, int(np.ceil((1 - layout.SPLIT_MARGIN) * w)))
            minima = [c for c in range(lo, hi) if cols[c] <= min(cols[c - 1], cols[c + 1])]
            # a run of equal minima (the gap beside an 'F' arm) counts by its two ends
            ends = [c for c in minima if c - 1 not in minima or c + 1 not in minima]
            for c in sorted(ends, key=lambda c: cols[c])[:layout.SPLIT_CUTS]:     # the least-ink local minima
                left, right = best(a, c, False), best(c, b, False)
                if left is None or right is None or left[1] + right[1] > layout.CHORD_MAX_CHARS:
                    continue
                cand = (left[0] + right[0], left[1] + right[1], left[2] + right[2])
                if out is None or cand[0] / cand[1] > out[0] / out[1]:
                    out = cand
        cache[(a, b, whole)] = out
        return out

    got = best(0, crop.shape[1], True)
    return got[2] if got else None


def deskew(crop: np.ndarray, shear: float) -> np.ndarray:
    """The crop with each row moved right by `shear` x its depth below the top: an italic run (leaning right) made
    upright, so touching italic characters that overlap in x (dream's 'G7') can be cut vertically."""
    h, w = crop.shape
    out = np.zeros((h, w + int(np.ceil(shear * h))), crop.dtype)
    for y in range(h):
        dx = int(round(shear * y))
        out[y, dx:dx + w] = crop[y]
    return _tight(out)


def segmentations(crop: np.ndarray, char_w: float) -> list[list[np.ndarray]]:
    """A character crop as itself and, when wider than CHAR_SPLIT_W x the line's median character width, also as the
    touching characters `split` finds, upright or (when that fails) after an ITALIC_SHEAR deskew."""
    out = [[crop]]
    # wider than a whole chord name: live-video edges or other marks, never split (and too slow to try); a wide
    # character read confidently as itself (an 'm') is not split either
    if (layout.CHAR_SPLIT_W * char_w < crop.shape[1] <= layout.CHORD_MAX_CHARS * char_w
            and not top_labels(crop, "chord")[1]):
        pieces = split(crop, char_w) or split(deskew(crop, layout.ITALIC_SHEAR), char_w)
        if pieces:
            out.append(pieces)
    return out


@dataclass
class Word:
    """Boxes of one text word and their binary crops."""
    boxes: list[Box]
    crops: list[np.ndarray]

    @property
    def x(self) -> float:
        return (self.boxes[0].x + max(b.x1 for b in self.boxes)) / 2


def read_word(word: Word, char_w: float) -> tuple[Decoded | None, str, bool, bool]:
    """Decoded chord (or None), the best-label reading of the word (for the log), and whether its first character
    is a confident root (A-G), and whether all its other characters are confident. A word with a character read
    confidently as a reject label (REJECT_LABELS) is not a chord; its reading then starts with '!'."""
    chars, sure = [], []
    for crop in word.crops:
        segs, flags = [], []
        for pieces in segmentations(crop, char_w):
            read = [top_labels(p, "chord") for p in pieces]
            segs.append([r[0] for r in read])
            flags.append([r[1] for r in read])
        chars.append(segs)
        sure.append(flags)
    plain = "".join(LABEL_TEXT.get(c[0][0][0][0], c[0][0][0][0]) for c in chars)
    first = chars[0][0][0][0][0] in ROOTS and sure[0][0][0]
    rest = all(f[0][0] for f in sure[1:])
    if any(c[0][0][0][0] in REJECT_LABELS and f[0][0] for c, f in zip(chars, sure)):     # a confident reject label
        return None, "!" + plain, False, rest
    return decode(chars, sure) or decode(chars, sure, CHORD_LOOSE_RE), plain, first, rest


def unreadable_root(plain: str, sure: bool) -> bool:
    """Architect (WP6): a word whose first character is not a root but whose other characters, all confident, read
    as a chord suffix ('?m7') may be a chord with an unreadable root."""
    return sure and len(plain) >= 2 and plain[0] not in ROOTS and SUFFIX_RE.fullmatch(normalise(plain[1:])) is not None


# (image, polarity, systems id, kind, text mask), newest last
_MASKS: list[tuple[np.ndarray, str, int, str, np.ndarray]] = []


def _page_text(page, system: staff.System, polarity: str | None, image: np.ndarray | None,
               kind: str = "text") -> np.ndarray:
    """The text mask of a page image (text_mask; `kind` as there), computed once per image and reused by every
    system and reader (cr-frets)."""
    image = page.image if image is None else image
    if polarity is None:
        polarity = staff.detect_polarity(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    for img, pol, key, got, mask in _MASKS:
        if img is image and pol == polarity and key == id(page.systems) and got == kind:
            return mask
    mask = text_mask(ink.ink_mask(image, polarity, system.s), page.systems, kind)
    _MASKS.append((image, polarity, id(page.systems), kind, mask))
    del _MASKS[:-layout.MASK_CACHE]
    return mask


# (image, polarity, system, scale, result), newest last: per page image, not per text mask, so a pass over all pages
# (the stroke style) and the next one (annotate_page) read each chord line once (WP7 7.5; summer: 66 s saved)
_CHORD_PASSES: list[tuple[np.ndarray, str | None, staff.System, float, tuple]] = []


def clear_caches() -> None:
    """Forget the text masks and chord passes (they hold page images): call when a video is done."""
    _MASKS.clear()
    _CHORD_PASSES.clear()


def _chords(mask: np.ndarray, page, system: staff.System, scale: float, image: np.ndarray | None = None,
            polarity: str | None = None) -> list[tuple[Chord, list[Box]]]:
    """Chord names of one system's chord band with the boxes of their characters (see read_chords)."""
    return _chord_read(mask, page, system, scale, image, polarity)[0]


def _chord_read(mask: np.ndarray, page, system: staff.System, scale: float, image: np.ndarray | None = None,
                polarity: str | None = None) -> tuple[list[tuple[Chord, list[Box]]], tuple[float, int] | None]:
    """_chord_pass computed once per page image (`image`, else page.image), polarity and system (stroke_marks,
    read_strokes and annotate all need it; `mask` is that image's text mask; a system with a 5-line staff is read on
    the page's "names" text mask instead, text_mask)."""
    image = page.image if image is None else image
    for img, pol, sy, k, result in _CHORD_PASSES:
        if img is image and pol == polarity and sy is system and k == scale:
            return result
    if system.notation is not None:
        mask = _page_text(page, system, polarity, image, "names")
    result = _chord_pass(mask, page, system, scale)
    _CHORD_PASSES.append((image, polarity, system, scale, result))
    del _CHORD_PASSES[:-layout.CHORD_CACHE]
    return result


def _chord_pass(mask: np.ndarray, page, system: staff.System,
                scale: float) -> tuple[list[tuple[Chord, list[Box]]], tuple[float, int] | None]:
    """The chords with their character boxes, and the clipped chord row's unread marks (x of the first, count) when
    they are reported (the caller logs them: once per system for read_chords, once per video in the pipeline)."""
    s = system.s
    top = _names_base(system)
    dots = _dots(mask, system, top)
    every = components(mask, s)
    # chord names cut by the frame's top edge show only their lowest rows (qa-glyph B1: dream page 2): never silent
    # every character-sized mark touching the frame's top edge is cut (cr-frets: capitals keep enough height to pass
    # as characters but no longer read); a clipped chord line is a row of them on one baseline
    clipped = [b for b in every if b.y == 0 and b.y1 <= top and CLIP_MARK_MIN_S * s <= b.h <= layout.CHAR_H_S[1] * s
               and b.w <= layout.CHAR_H_S[1] * s and system.x0 - s <= b.x and b.x1 <= system.x1 + s]
    row = max(([b for b in clipped if abs(b.y1 - o.y1) <= layout.CLIP_BASELINE_S * s] for o in clipped), key=len,
              default=[])
    band = [b for b in every if int(top - layout.CHORD_BAND_S * s) <= b.y and b.y1 <= top
            and layout.CHAR_H_S[0] * s <= b.h <= layout.CHAR_H_S[1] * s
            and system.x0 - s <= b.x and b.x1 <= system.x1 + s]
    if system.notation is not None:
        # over a 5-line staff the band holds its volta brackets and slurs: a line, not a character (light's '2.'
        # bracket shares a word with the 'C' under its end)
        band = [b for b in band if b.w <= layout.NAMES_LINE_ASPECT * b.h]
    out: list[tuple[Chord, list[Box]]] = []
    rejected: dict[str, int] = {}
    for line in lines_of(band):
        height = float(np.median([b.h for b in line]))
        narrow = [b.w for b in line if b.w <= b.h]
        char_w = float(np.median(narrow)) if narrow else layout.CHAR_W_RATIO * height     # ADR 0005 §2: median width
        words = [Word(w, [mask[b.y:b.y1, b.x:b.x1].astype(np.uint8) for b in w]) for w in words_of(line)]
        cache: dict[tuple, tuple[Decoded | None, str, bool, bool]] = {}

        def read(word: Word) -> tuple[Decoded | None, str, bool, bool]:
            key = tuple((b.x, b.y) for b in word.boxes)
            if key not in cache:
                long = len(word.boxes) > layout.CHORD_MAX_CHARS        # never a chord name; not classified
                cache[key] = ((None, f"<{len(word.boxes)} characters>", False, False) if long
                              else read_word(word, char_w))
            return cache[key]

        k = 0
        unread: list[tuple[str, str]] = []      # (location, reading) of words neither chord nor rejected
        found = len(out)
        if _tuning_line(words, [read(w)[1] for w in words], height):
            # a row of bare root letters ('E A D G B E') is a tuning line, not chords (cr-frets A2)
            log.info("%s: [text] tuning line '%s' (not chords)", where(page.index, page.t0, words[0].x, None, scale),
                     " ".join(read(w)[1] for w in words))
            continue
        while k < len(words):
            word = words[k]
            got, plain, first, rest = read(word)
            # a word that cannot start a chord, right after one, continues it ("F# m7": summer); one that neither
            # continues it nor is a rejected mark leaves the chord uncertain (it may be its unreadable end)
            dangling = ""
            while got is not None and k + 1 < len(words):
                nxt = words[k + 1]
                if nxt.boxes[0].x - max(b.x1 for b in word.boxes) > layout.CHORD_JOIN_GAP * height:
                    break
                if read(nxt)[2]:
                    if read(nxt)[0] is None or read(nxt)[0].uncertain:     # close text after it (E-Gt): suspicious
                        dangling = read(nxt)[1]
                    break
                # the whole next word, else its leading characters (dream: the 'm' of "Dm" is grouped with the
                # marks after it); the rest stays a word of its own
                for n in range(len(nxt.boxes), 0, -1):
                    joined = Word(word.boxes + nxt.boxes[:n], word.crops + nxt.crops[:n])
                    both, both_plain, _, _ = read(joined)
                    # a join must parse strictly ('Am' + 'to'); a slash part must be confident (italic 'to' read '/D')
                    if both is not None and join_ok(both, len(word.crops)):
                        break
                    both = None
                if both is None:
                    dangling = read(nxt)[1].lstrip("!")
                    break
                remainder = Word(nxt.boxes[n:], nxt.crops[n:])
                words[k:k + 2] = [joined] + ([remainder] if remainder.boxes else [])
                word, got, plain = joined, both, both_plain
                if remainder.boxes:             # only part of the next word continued it: the rest may be its end
                    dangling = read(remainder)[1].lstrip("!")
                    break
            at = where(page.index, page.t0, word.x, None, scale)
            if got is not None and _dotted(word, dots, height):
                # navigation text ('D.C.', 'D.S.', 'Gt.', 'rit.'): a period inside or right after (cr-frets A2)
                log.warning("%s: [text] '%s' with a period: not a chord name (navigation text?)", at, plain)
                k += 1
                continue
            if got is not None:
                # touching the frame top: flagged, and uncertain only for the usual reasons (WP7 7.1: dream's whole
                # chords that touch the top read confidently; a cut glyph loses its confident match instead)
                cut = any(b.y == 0 for b in word.boxes)
                sure = not (got.uncertain or dangling)
                # a name over a 5-line staff is engraved left-aligned with its note (light); over a TAB it is placed
                # by its centre (spitz): pipeline._attach_chords
                chord = Chord(word.x, got.text, got.score, bool(not sure or cut), cut, float(word.boxes[0].h),
                              sure, left=None if system.notation is None else float(word.boxes[0].x))
                out.append((chord, word.boxes))
                if got.uncertain:
                    log.warning("%s: [text] chord '%s' read with uncertain character(s) at position(s) %s "
                                "(best reading '%s')", at, got.text, ",".join(str(i + 1) for i in got.uncertain), plain)
                elif dangling:
                    log.warning("%s: [text] chord '%s' uncertain: an unreadable mark follows it (best reading '%s')",
                                at, got.text, dangling)
            elif plain.isdigit() and rest and system.notation is not None and _at_bar_start(word, system):
                # over a 5-line staff the band reaches the bar numbers; a TAB-only system keeps its WARNINGs
                log.info("%s: [text] '%s' at a bar start is a bar number, not a chord name", at, plain)
            elif plain.startswith("!"):
                # technique letters next to a TAB note (H, P) belong to [technique]; other rejected words are text
                tag = ("[technique]" if system.string_y[0] - min(b.y for b in word.boxes) <= layout.TECHNIQUE_REACH_S * s
                       else "[text]")
                log.info("%s: %s '%s' is not a chord name (reject label)", at, tag, plain[1:])
                rejected[tag] = rejected.get(tag, 0) + 1
            elif first:
                log.warning("%s: [text] unreadable chord label (best reading '%s')", at, plain)
            elif unreadable_root(plain, rest):
                log.warning("%s: [text] possible chord with unreadable root (best reading '%s')", at, plain)
            else:
                unread.append((at, plain))
            k += 1
        for at, plain in unread:
            if len(out) > found:            # on a line of chord names, an unread mark may be a chord (dream "Dm")
                log.warning("%s: [text] unreadable mark in the chord line (best reading '%s')", at, plain)
            else:
                log.info("%s: text '%s' is not a chord name", at, plain)
    if rejected:
        log.info("%s: words with reject labels in the chord band: %s", where(page.index, page.t0, system.x0, None,
                                                                             scale), rejected)
    # only a system with no chord line of its own (mishiranu: a mic stand crossing the frame top above its chords)
    # unread marks of a clipped row are reported, unless the system's own chord line lies below the row (mishiranu:
    # a mic stand crossing the frame top above its chords)
    used = {(b.x, b.y) for _, boxes in out for b in boxes}
    unread = [b for b in row if (b.x, b.y) not in used]
    below = any(min(b.y for b in boxes) > max(r.y1 for r in row) for _, boxes in out) if row else False
    cut = None
    if len(row) >= layout.CLIP_MIN and unread and not below:
        cut = (float(unread[0].x), len(unread))
    elif len(row) >= layout.CLIP_MIN and unread:
        log.info("%s: %d marks cut by the frame top above the chord line (not chord names)",
                 where(page.index, page.t0, unread[0].x, None, scale), len(unread))
    return sorted(out, key=lambda c: c[0].x), cut


def join_ok(joined: Decoded, own: int) -> bool:
    """A follower may continue a chord (the first `own` characters are the chord's own): the joined name parses
    strictly; its uncertain characters leave the chord uncertain (summer's 'F♯ m7' with an unconfident '7'), except
    in a slash bass, which must be confident (italic 'Am to' read 'Am/D')."""
    if joined.loose:
        return False
    slash = joined.text.find("/")
    return slash < 0 or not any(i >= own and i >= slash for i in joined.uncertain)


def _at_bar_start(word: "Word", system: staff.System) -> bool:
    """The word starts within BAR_NO_X_S of the system's start or a barline (where bar numbers are printed)."""
    starts = [system.x0] + [b for _, b in system.barlines]
    return min(abs(e - word.boxes[0].x) for e in starts) <= layout.BAR_NO_X_S * system.s


def _names_base(system: staff.System) -> float:
    """The line the chord band (CHORD_BAND_S) is measured from: the top line of the system's 5-line staff when it has
    one (the names are printed over the notation: light), else its top TAB line."""
    return float(system.notation[0]) if system.notation is not None else system.string_y[0]


def _dots(mask: np.ndarray, system: staff.System, top: float | None = None) -> list[Box]:
    """Period-sized specks of the chord band (at most TEXT_DOT_MAX_S, at least a third of TEXT_MIN_S in both
    directions; compact: at most DOT_MAX_ASPECT long and DOT_MIN_FILL filled, so the thin fragments of a live-video
    line under summer's 'F♯ m7' are none; characters are at least CHAR_H_S[0] tall): the periods of 'D.C.', 'Gt.'."""
    s = system.s
    top = system.string_y[0] if top is None else top           # the chord band's base line (_names_base)
    y0 = max(0, int(top - layout.CHORD_BAND_S * s))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask[y0:int(top)].astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        w, h = int(st[k, 2]), int(st[k, 3])
        if _is_dot(w, h, int(st[k, 4]), s):
            out.append(Box(int(st[k, 0]), int(st[k, 1]) + y0, w, h))
    return out


def _dotted(word: "Word", dots: list[Box], height: float) -> bool:
    """A period of the word: a speck on its baseline (its bottom within 0.25 / 0.15 of the line height above /
    below the word's bottom), not inside a character box, between two characters or within 0.6 of the height after
    the last one."""
    x0, x1 = word.boxes[0].x, max(b.x1 for b in word.boxes)
    y1 = max(b.y1 for b in word.boxes)
    for d in dots:
        if not y1 - 0.25 * height <= d.y1 <= y1 + 0.15 * height:
            continue
        # inside a character box is part of it, except under an italic overhang (the period of 'D.C.' in italics)
        if any(b.x <= d.x and d.x1 <= b.x1 - layout.ITALIC_SHEAR * height for b in word.boxes):
            continue
        if x0 < d.x and d.x1 <= x1 + 0.6 * height:
            return True
    return False


def _tuning_line(words: list["Word"], plains: list[str], height: float) -> bool:
    """Every word of the line read as root letters only (accidentals allowed; touching letters make one word),
    at least TUNING_LINE_MIN letters, and the words close together (gaps under TUNING_GAP x the line height; chord
    names over bars lie far apart)."""
    letters = sum(sum(ch in ROOTS for ch in p) for p in plains)
    gaps = [b.boxes[0].x - max(x.x1 for x in a.boxes) for a, b in zip(words, words[1:])]
    return (letters >= layout.TUNING_LINE_MIN and all(re.fullmatch(r"(?:[A-G][#b♯♭]?)+", p) for p in plains)
            and all(g <= layout.TUNING_GAP * height for g in gaps))


CLIP_MARK_MIN_S = 0.2       # a mark cut by the frame top is at least this tall (a letterbox remnant in rows 0-2,
                            # interstellar, is not chord text: qa-glyph F-W1)
CAP_TOL_S = 0.05            # a clipped chord's root equals the video's chord cap height within this (s) ...
CAP_MIN_REF = 3             # ... measured on at least this many chords that do not touch the frame top


def settle_clipped(chords: list[Chord], s: float) -> int:
    """Over a video's chords (lead, WP7 7.1): a chord touching the frame top is read uncertain by read_chords; it
    becomes confident again when it was read confidently otherwise and its root character is as tall as the video's
    chord capitals (the median root height of at least CAP_MIN_REF chords that do not touch the top, within
    CAP_TOL_S): nothing of it is missing above the frame edge. A letter cut at the top can match another glyph
    confidently (a cut 'E' read 'F'), so without that reference nothing is restored.

    Args:
        chords: All chords read in the video (read_chords; changed in place).
        s: TAB line spacing, px.

    Returns:
        The number of clipped chords made confident.
    """
    whole = [c.cap for c in chords if not c.clipped and not c.uncertain and c.cap > 0]
    if len(whole) < CAP_MIN_REF:
        return 0
    cap = float(np.median(whole))
    restored = 0
    for c in chords:
        if c.clipped and c.uncertain and c.whole_read and abs(c.cap - cap) <= CAP_TOL_S * s:
            c.uncertain = False
            restored += 1
    return restored


def read_chords(page, system: staff.System, polarity: str | None = None, image: np.ndarray | None = None,
                scale: float = 1.0) -> list[Chord]:
    """Chord names above one system (§4.5, ADR 0005 §1-3).

    Args:
        page: video.Page (index, t0, image, systems).
        system: The system whose chord band (CHORD_BAND_S above its top line) is read.
        polarity: Video polarity; detected from the image when None.
        image: Frame to read (page.late_image for the text_change hint); page.image when None.
        scale: Working scale k, for the location text.

    Returns:
        One RawChord per chord name (x = word centre, score = mean character score), left to right; uncertain
        ones are WARNed. A chord touching the frame top is flagged `clipped` (no WARNING of its own); marks cut by the
        frame top that are not read give one WARNING per system, except when the system's own chord line lies
        below them (then INFO: a clipped row above a fully visible chord line is not the chord line).
    """
    chords, cut = _chord_read(_page_text(page, system, polarity, image), page, system, scale, image, polarity)
    if cut is not None:
        log.warning("%s: [text] chord names clipped by the frame edge, %d marks not read",
                    where(page.index, page.t0, cut[0], None, scale), cut[1])
    return [c for c, _ in chords]


@dataclass
class StrokeMark:
    """A pick-stroke mark of a system: centre x (page px), 'down' / 'up', above or below the TAB, best score and
    whether it is confident."""
    x: float
    stroke: str
    above: bool
    score: float
    runner: tuple[str, float]
    confident: bool
    dy: float = 0.0             # distance of its centre from the top line (above) or bottom line (below), s
    lone: bool = False          # read closer to a letter but alone on its line: never makes a style (cr-p2)


@dataclass(frozen=True)
class StrokeStyle:
    """Where a video draws its pick-stroke marks (lead, B2): above or below the TAB, at `dy` s from it."""
    above: bool
    dy: float


def stroke_style(marks: list[list[StrokeMark]]) -> StrokeStyle | None:
    """The video's stroke style from the marks of its pages (stroke_marks, one list per page): the most common side
    and offset of the confident marks; a style needs at least STROKE_STYLE_MIN of them within STROKE_STYLE_TOL s of
    it on at least STROKE_STYLE_PAGES pages (marks repeated at one y over many columns). None: the video draws
    none, and no stroke is ever emitted for it (chauchau: a 'D' of "Distortion", a fermata)."""
    sure = [(k, m) for k, page in enumerate(marks) for m in page if m.confident and not m.lone]
    tol = layout.STROKE_STYLE_TOL

    def near(m: StrokeMark, ref: StrokeMark) -> bool:
        return m.above == ref.above and abs(m.dy - ref.dy) <= tol

    best = max((m for _, m in sure), key=lambda r: sum(near(m, r) for _, m in sure), default=None)
    if best is None:
        return None
    hits = [(k, m) for k, m in sure if near(m, best)]
    if len(hits) < layout.STROKE_STYLE_MIN or len({k for k, _ in hits}) < layout.STROKE_STYLE_PAGES:
        log.info("Pick-stroke marks: %d confident marks, %d at one position; the video draws none", len(sure),
                 len(hits))
        return None
    style = StrokeStyle(best.above, float(np.median([m.dy for _, m in hits])))
    log.info("Pick-stroke marks %s the TAB at %.1f s (%d marks on %d pages)", "above" if style.above else "below",
             style.dy, len(hits), len({k for k, _ in hits}))
    return style


def in_style(mark: StrokeMark, style: StrokeStyle | None) -> bool:
    return style is not None and mark.above == style.above and abs(mark.dy - style.dy) <= layout.STROKE_STYLE_TOL


def _marks(mask: np.ndarray, system: staff.System, taken: list[Box]) -> list[StrokeMark]:
    """Stroke-mark candidates (see read_strokes) that read closer to a stroke mark than to any text character."""
    s = system.s
    top, bottom = system.string_y[0], system.string_y[-1]
    used = {(b.x, b.y) for b in taken}
    out = []
    every = components(mask, s)
    for b in every:
        if (b.x, b.y) in used or not layout.STROKE_H_S[0] * s <= b.h <= layout.STROKE_H_S[1] * s:
            continue
        above = top - layout.STROKE_ABOVE_S * s <= (b.y + b.y1) / 2 and b.y1 <= top   # by its centre (marlboro 2.6 s)
        below = bottom + layout.STROKE_BELOW_S[0] * s <= b.y and b.y1 <= bottom + layout.STROKE_BELOW_S[1] * s
        if not (above or below) or not system.x0 - s <= b.x <= system.x1 + s:
            continue
        crop = mask[b.y:b.y1, b.x:b.x1].astype(np.uint8)
        labels, sure = top_labels(crop, "stroke")
        text = max(top_labels(crop, group)[0][0][1] for group in ("chord", "meta"))
        lone = labels[0][1] <= text
        if lone and _in_word(b, every, s):
            continue            # closer to a text character ('n' of "Clean tone" is a down-stroke shape: chauchau);
            #                     a mark alone on its line is no letter of a word (marlboro's open box read 'M')
        dy = (top - (b.y + b.y1) / 2) / s if above else ((b.y + b.y1) / 2 - bottom) / s
        out.append(StrokeMark((b.x + b.x1) / 2, labels[0][0], above, labels[0][1], labels[1], sure, dy, lone))
    return sorted(out, key=lambda m: m.x)


def _in_word(b: Box, boxes: list[Box], s: float) -> bool:
    """Another component on b's line (overlapping its rows) within STROKE_WORD_GAP_S of it: b is a letter of a word."""
    gap = layout.STROKE_WORD_GAP_S * s
    return any(o is not b and o.y < b.y1 and b.y < o.y1 and o.x - gap < b.x1 and b.x - gap < o.x1 for o in boxes)


def stroke_marks(page, system: staff.System, polarity: str | None = None, image: np.ndarray | None = None,
                 scale: float = 1.0) -> list[StrokeMark]:
    """The pick-stroke marks of one system with position and direction, whether or not an event lies under them
    (mishiranu's marks sit over strum slashes, events from WP5a); chord-name characters are never marks.

    Args:
        page: video.Page.
        system: The system read.
        polarity: As for read_chords.
        image: As for read_chords.
        scale: As for read_chords.
    """
    mask = _page_text(page, system, polarity, image)
    return _marks(mask, system, [b for _, boxes in _chords(mask, page, system, scale, image, polarity) for b in boxes])


def read_text(page, system: staff.System, polarity: str | None = None, image: np.ndarray | None = None,
              scale: float = 1.0) -> tuple[list[Chord], list[StrokeMark]]:
    """Chord names and pick-stroke marks of one system in one pass (the pipeline reads every page once, takes the
    video's stroke_style from all their marks, then attach_strokes)."""
    mask = _page_text(page, system, polarity, image)
    chords = _chords(mask, page, system, scale, image, polarity)
    return [c for c, _ in chords], _marks(mask, system, [b for _, boxes in chords for b in boxes])


def attach_strokes(page, system: staff.System, marks: list[StrokeMark], events: list, style: StrokeStyle | None,
                   scale: float = 1.0) -> None:
    """The marks of the video's stroke style onto the events of one system (see read_strokes)."""
    _attach(page, system, marks, events, style, scale)


def _reach(event, x: float) -> float:
    """Distance from x to an event: to its head's x extent when it has one (a wide hollow slash, lead WP7 7.3)."""
    extent = event.extent
    return max(extent[0] - x, 0.0, x - extent[1]) if extent else abs(event.x - x)


def _strokes(mask: np.ndarray, page, system: staff.System, events: list, scale: float, taken: list[Box],
             style: StrokeStyle | None) -> None:
    """Pick-stroke marks of one system onto its events (see read_strokes)."""
    _attach(page, system, _marks(mask, system, taken), events, style, scale)


def _attach(page, system: staff.System, marks: list[StrokeMark], events: list, style: StrokeStyle | None,
            scale: float) -> None:
    s = system.s
    targets = [e for e in events if e.kind in ("notes", "slash")]
    for mark in marks:
        if not in_style(mark, style):
            continue
        near = [e for e in targets if _reach(e, mark.x) <= layout.STROKE_X_S * s]
        at = where(page.index, page.t0, mark.x, None, scale)
        if not near:
            if mark.confident:          # lead (WP7 7.2): no confident mark is dropped silently
                log.warning("%s: [text] pick-stroke mark '%s' with no note or slash in its column; not converted", at,
                            mark.stroke)
            continue
        if not mark.confident:
            if mark.score >= layout.STROKE_WARN:
                log.warning("%s: [text] uncertain pick-stroke mark (best '%s' %.2f, runner-up '%s' %.2f); not "
                            "converted", at, mark.stroke, mark.score, *mark.runner)
            continue
        event = min(near, key=lambda e: _reach(e, mark.x))
        if event.stroke is not None and event.stroke != mark.stroke:
            log.warning("%s: [text] two pick-stroke marks ('%s', '%s') on one event; keeping '%s'", at, event.stroke,
                        mark.stroke, event.stroke)
            continue
        event.stroke = mark.stroke


def read_strokes(page, system: staff.System, events: list, polarity: str | None = None,
                 image: np.ndarray | None = None, scale: float = 1.0, style: StrokeStyle | None = None) -> None:
    """Pick-stroke marks (down / up) of one system onto its events (§4.5, ADR 0005 §6): components STROKE_H_S tall,
    within STROKE_ABOVE_S above the top line or STROKE_BELOW_S below the bottom line, within STROKE_X_S of an
    event, not part of a chord name and closer to a stroke mark than to any chord or meta text character (an 'n' of
    "Clean tone" is a down-stroke shape: chauchau). A confident mark sets
    the nearest event's `stroke`; an uncertain one is not converted (WARNING when its best score >= STROKE_WARN).
    Only marks of the video's stroke style (stroke_style) count; without a style no stroke is set.

    Args:
        page: video.Page.
        system: The system read.
        events: Its RawEvents (all bars), page coordinates.
        polarity: As for read_chords.
        image: As for read_chords.
        scale: As for read_chords.
        style: The video's stroke style (stroke_style over its pages); None = it draws none.
    """
    mask = _page_text(page, system, polarity, image)
    _strokes(mask, page, system, events, scale, [b for _, boxes in _chords(mask, page, system, scale, image, polarity)
                                                 for b in boxes],
             style)


def annotate(page, system: staff.System, events: list, polarity: str | None = None,
             image: np.ndarray | None = None, scale: float = 1.0, style: StrokeStyle | None = None,
             cut: list | None = None, hopos: bool = True) -> list[Chord]:
    """read_chords and read_strokes of one system on one text mask (chord characters are never strokes).

    Args:
        cut: Receives (x of the first unread mark, count) when the system's chord line is clipped by the frame top;
            the caller reports it (WP7: one notice per video). Logged at INFO here.
        hopos: Read H / P arcs (read_hopos); on for every video, tape mode included.

    Returns:
        The system's chord names; the events' `stroke` is set from marks of `style`.
    """
    mask = _page_text(page, system, polarity, image)
    chords, row = _chord_read(mask, page, system, scale, image, polarity)
    if row is not None:
        log.info("%s: chord names clipped by the frame edge, %d marks not read", where(page.index, page.t0, row[0],
                                                                                        None, scale), row[1])
        if cut is not None:
            cut.append(row)
    _strokes(mask, page, system, events, scale, [b for _, boxes in chords for b in boxes], style)
    # over a 5-line staff, the fermatas above the TAB lie in the blanked notation reach (light bars 35-36)
    read_fermatas(mask if system.notation is None else _page_text(page, system, polarity, image, "fermatas"), page,
                  system, events, scale)
    if hopos:
        read_hopos(mask, page, system, events, scale,
                   _page_text(page, system, polarity, image, "hopos") if system.notation is None else None)
    return [c for c, _ in chords]


def read_fermatas(mask: np.ndarray, page, system: staff.System, events: list, scale: float = 1.0) -> None:
    """Fermatas over the TAB (WP8) onto the event under them (RawEvent.fermata): a text component within
    FERMATA_REACH_S above the top line, FERMATA_W_S x FERMATA_H_S in size, holding exactly an arc and a dot - the arc
    spans the box and, in its lower third, has ink only at its two ends (it opens downward); the dot is at most
    FERMATA_DOT_S, centred within FERMATA_DOT_X of the width, below the arc's top. A tie or pull-off arc has no dot,
    a letter no such arc. A fermata with no event within FERMATA_X_S is a [note] WARNING."""
    s = system.s
    top = system.string_y[0]
    for b in components(mask, s):
        if not (top - layout.FERMATA_REACH_S * s <= b.y and b.y1 <= top
                and layout.FERMATA_W_S[0] * s <= b.w <= layout.FERMATA_W_S[1] * s
                and layout.FERMATA_H_S[0] * s <= b.h <= layout.FERMATA_H_S[1] * s
                and system.x0 <= b.x and b.x1 <= system.x1 and _fermata_shape(mask[b.y:b.y1, b.x:b.x1], s)):
            continue
        x = b.x + b.w / 2
        at = where(page.index, page.t0, x, None, scale, _system_no(page, system))
        near = [e for e in events if abs(e.x - x) <= layout.FERMATA_X_S * s]
        if not near:
            log.warning("%s: [note] fermata with no note or rest under it; not converted", at)
            continue
        event = min(near, key=lambda e: abs(e.x - x))
        event.fermata = True
        log.info("%s: fermata over the event at x=%.0f", at, event.x)


def read_hopos(mask: np.ndarray, page, system: staff.System, events: list, scale: float = 1.0,
               low: np.ndarray | None = None) -> None:
    """Hammer-ons / pull-offs above the TAB (WP8) onto the two notes they join (RawNote.hopo_origin / hopo_dest):
    an arc (HOPO_ARC_W_S x HOPO_ARC_H_S, opening downward) within HOPO_REACH_S above the top line, under a confident
    'H' or 'P' (chord-group reject label) centred over it. Its ends lie within HOPO_END_S of two note events that
    share exactly one string; 'P' needs the second fret lower, 'H' higher. Anything else is a [note] WARNING and not
    converted; an arc with no letter over it between different frets is not written either (it may be a slur or a
    legato slide): a [note] WARNING.

    `low` (text_mask kind "hopos" of a TAB-only staff, ADR 0008) adds the flat arcs whose ends touch the top line,
    which the text mask cuts off (_low_arcs). One with an 'H' or 'P' on each side of its centre is a chain over a
    grace fret (_hopo_chain); one with a centred letter is read as above; one with no letter is skipped (ties sit
    there too)."""
    s = system.s
    top = system.string_y[0]
    boxes = [b for b in components(mask, s) if top - layout.HOPO_REACH_S * s <= b.y and b.y1 <= top
             and system.x0 <= b.x and b.x1 <= system.x1]
    marked = []                     # (box, 'H' | 'P', sure): a chain over a grace needs only one of its two sure
    for b in boxes:
        labels, sure = top_labels(mask[b.y:b.y1, b.x:b.x1].astype(np.uint8), "chord")
        if labels[0][0] in ("H", "P"):
            marked.append((b, labels[0][0], sure))
    letters = [(b, t) for b, t, sure in marked if sure]
    notes = sorted((e for e in events if e.kind == "notes" and e.notes), key=lambda e: e.x)
    arcs = [b for b in boxes if layout.HOPO_ARC_W_S[0] * s <= b.w <= layout.HOPO_ARC_W_S[1] * s
            and layout.HOPO_ARC_H_S[0] * s <= b.h <= layout.HOPO_ARC_H_S[1] * s and _arc_down(mask[b.y:b.y1, b.x:b.x1])]
    lows = _low_arcs(low, system, arcs) if low is not None else []
    used: set[int] = set()          # letters (id of their box) an arc has taken
    for k, b in enumerate(arcs + lows):
        is_low = k >= len(arcs)
        at = where(page.index, page.t0, b.x + b.w / 2, None, scale, _system_no(page, system))
        if is_low and _hopo_chain(b, marked, used, notes, at, s):
            continue
        over = [(lb, t) for lb, t in letters if abs(lb.x + lb.w / 2 - (b.x + b.w / 2)) <= layout.HOPO_LETTER_X_S * s
                and 0 <= b.y - lb.y1 <= layout.HOPO_LETTER_GAP_S * s and not (is_low and id(lb) in used)]
        used.update(id(lb) for lb, _ in over)
        left = [e for e in notes if abs(e.x - b.x) <= layout.HOPO_END_S * s]
        right = [e for e in notes if abs(e.x - b.x1) <= layout.HOPO_END_S * s]
        if not left or not right:
            if over:
                log.warning("%s: [note] '%s' arc without a note at each end; not converted", at, over[0][1])
            continue
        a, z = min(left, key=lambda e: abs(e.x - b.x)), min(right, key=lambda e: abs(e.x - b.x1))
        common = {n.string for n in a.notes} & {n.string for n in z.notes}
        if a is z or len(common) != 1:
            if over:
                log.warning("%s: [note] '%s' arc: the notes at its ends share %d strings; not converted", at,
                            over[0][1], len(common))
            continue
        string = common.pop()
        origin = next(n for n in a.notes if n.string == string)
        dest = next(n for n in z.notes if n.string == string)
        if not over:
            if is_low:
                log.debug("%s: low arc between frets %d and %d on string %d without H or P: skipped", at,
                          origin.fret, dest.fret, string)
            elif origin.fret != dest.fret:
                log.warning("%s: [note] arc between frets %d and %d on string %d without H or P; not converted", at,
                            origin.fret, dest.fret, string)
            continue
        letter = over[0][1]
        if (letter == "P") != (dest.fret < origin.fret) or dest.fret == origin.fret:
            log.warning("%s: [note] '%s' over frets %d -> %d on string %d (the letter does not fit the frets); not "
                        "converted", at, letter, origin.fret, dest.fret, string)
            continue
        origin.hopo_origin = dest.hopo_dest = True
        log.info("%s: %s %d -> %d on string %d", at, "pull-off" if letter == "P" else "hammer-on", origin.fret,
                 dest.fret, string)


def _low_arcs(low: np.ndarray, system: staff.System, arcs: list[Box]) -> list[Box]:
    """ADR 0008: components of the "hopos" text mask that reach into the band the text mask blanks above the top line,
    HOPO_ARC_W_S x HOPO_LOW_ARC_H_S, of the _low_arc shape and overlapping no arc of the text mask. Plain connected
    components: `components` would merge the flat arc, as short as a dot, with the letter over it."""
    s, top = system.s, system.string_y[0]
    n, _, st, _ = cv2.connectedComponentsWithStats(low.astype(np.uint8), connectivity=8)
    out = []
    for b in (Box(*map(int, st[k, :4])) for k in range(1, n)):
        if not (top - layout.HOPO_REACH_S * s <= b.y and b.y1 <= top and system.x0 <= b.x and b.x1 <= system.x1
                and b.y1 > top - layout.TEXT_STAFF_MARGIN_S * s
                and layout.HOPO_ARC_W_S[0] * s <= b.w <= layout.HOPO_ARC_W_S[1] * s
                and layout.HOPO_LOW_ARC_H_S[0] * s <= b.h <= layout.HOPO_LOW_ARC_H_S[1] * s):
            continue
        if any(b.x < a.x1 and a.x < b.x1 and b.y < a.y1 and a.y < b.y1 for a in arcs):
            continue
        if not _low_arc(low[b.y:b.y1, b.x:b.x1]):
            log.debug("x=%d-%d: low %.2f x %.2f s component is no flat arc", b.x, b.x1, b.w / s, b.h / s)
            continue
        out.append(b)
    return out


def _low_arc(crop: np.ndarray) -> bool:
    """A flat arc whose ends stand on the line (ADR 0008; _arc_down fails on it: its bottom row has ink to 0.3 w):
    one component; bottom-row ink only within HOPO_LOW_END x its width of each end, at both ends; the top of its
    middle third at least HOPO_LOW_RISE x its height above the top of each outer tenth."""
    n, labels, _, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    if n != 2:
        return False
    h, w = crop.shape
    ink = labels == 1
    cols = np.flatnonzero(ink[-1])
    end = layout.HOPO_LOW_END * w
    outer = (cols < end) | (cols >= w - end)
    if not (outer.all() and (cols < end).any() and (cols >= w - end).any()):
        return False

    def top_of(a: int, b: int) -> int:
        rows = np.flatnonzero(ink[:, a:b].any(axis=1))
        return int(rows[0]) if rows.size else h

    tenth = max(1, round(0.1 * w))
    middle = top_of(w // 3, int(np.ceil(2 * w / 3)))
    return min(top_of(0, tenth), top_of(w - tenth, w)) - middle >= layout.HOPO_LOW_RISE * h


def _hopo_chain(b: Box, marked: list, used: set[int], notes: list, at: str, s: float) -> bool:
    """ADR 0008: a low arc with exactly one 'H' / 'P' on each side of its centre (bottom within HOPO_LETTER_GAP_S
    above the arc, one of the two sure, neither taken by another arc) over origin -> grace fret -> destination: the
    arc's end notes share one string, the destination event's grace fret (stems.read_graces) is on it between them,
    and the first letter fits origin -> grace, the second grace -> destination (as read_hopos). Sets the four flags,
    or gives a [note] WARNING. False when the letters are not there (the arc is not a chain)."""
    cx = b.x + b.w / 2
    near = [m for m in marked if id(m[0]) not in used and 0 <= b.y - m[0].y1 <= layout.HOPO_LETTER_GAP_S * s]
    first = [m for m in near if b.x <= m[0].x + m[0].w / 2 < cx]
    second = [m for m in near if cx < m[0].x + m[0].w / 2 <= b.x1]
    if len(first) != 1 or len(second) != 1 or not (first[0][2] or second[0][2]):
        return False
    (l1, t1, _), (l2, t2, _) = first[0], second[0]
    used.update((id(l1), id(l2)))
    left = [e for e in notes if abs(e.x - b.x) <= layout.HOPO_END_S * s]
    right = [e for e in notes if abs(e.x - b.x1) <= layout.HOPO_END_S * s]
    if not left or not right:
        log.warning("%s: [note] '%s'/'%s' arc without a note at each end; not converted", at, t1, t2)
        return True
    a, z = min(left, key=lambda e: abs(e.x - b.x)), min(right, key=lambda e: abs(e.x - b.x1))
    common = {n.string for n in a.notes} & {n.string for n in z.notes}
    if a is z or len(common) != 1:
        log.warning("%s: [note] '%s'/'%s' arc: the notes at its ends share %d strings; not converted", at, t1, t2,
                    len(common))
        return True
    string = common.pop()
    origin = next(n for n in a.notes if n.string == string)
    dest = next(n for n in z.notes if n.string == string)
    grace = z.grace
    if grace is None or grace.string != string or not a.x < z.grace_x < z.x:
        log.warning("%s: [note] '%s'/'%s' arc: no small fret between frets %d and %d on string %d; not converted", at,
                    t1, t2, origin.fret, dest.fret, string)
        return True

    def fits(letter: str, f0: int, f1: int) -> bool:
        return (letter == "P") == (f1 < f0) and f1 != f0

    if not (fits(t1, origin.fret, grace.fret) and fits(t2, grace.fret, dest.fret)):
        log.warning("%s: [note] '%s'/'%s' over frets %d -> %d -> %d on string %d (the letters do not fit the frets); "
                    "not converted", at, t1, t2, origin.fret, grace.fret, dest.fret, string)
        return True
    origin.hopo_origin = grace.hopo_dest = grace.hopo_origin = dest.hopo_dest = True
    name = {"H": "hammer-on", "P": "pull-off"}
    log.info("%s: %s/%s %d -> %d -> %d on string %d (grace)", at, name[t1], name[t2], origin.fret, grace.fret,
             dest.fret, string)
    return True


def _system_no(page, system: staff.System) -> int:
    """The system's index on its page, for where(): 'Notes to check' finds the bar by it (cr-final m2)."""
    return next((k for k, sy in enumerate(page.systems) if sy is system), 0)


def _arc_down(crop: np.ndarray) -> bool:
    """One stroke spanning the box that opens downward: in its lower third, ink only near its two ends."""
    n, labels, _, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    if n != 2:
        return False
    h, w = crop.shape
    low = labels[h - max(1, h // 3):, :] == 1
    return (not low[:, int(0.25 * w):int(np.ceil(0.75 * w))].any() and low[:, :int(0.25 * w)].any()
            and low[:, int(np.ceil(0.75 * w)):].any())


def _fermata_shape(crop: np.ndarray, s: float) -> bool:
    """An arc opening downward with a dot under its middle (read_fermatas)."""
    n, labels, st, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    parts = sorted(range(1, n), key=lambda k: -st[k, 4])
    if len(parts) != 2:
        return False
    arc, dot = parts
    h, w = crop.shape
    ax, ay, aw, ah = st[arc, :4]
    dx, dy, dw, dh = st[dot, :4]
    if aw < 0.9 * w or ay > 0 or max(dw, dh) > layout.FERMATA_DOT_S * s:
        return False
    if abs(dx + dw / 2 - w / 2) > layout.FERMATA_DOT_X * w or dy + dh / 2 < h / 3:
        return False
    low = labels[h - max(1, h // 3):, :] == arc
    middle = low[:, int(0.25 * w):int(np.ceil(0.75 * w))]
    return not middle.any() and low[:, :int(0.25 * w)].any() and low[:, int(np.ceil(0.75 * w)):].any()


@dataclass
class PageAnnotations:
    """Chord names and pick strokes of one page, per system (strokes per given event, None = no mark)."""
    chords: list[list[RawChord]]
    strokes: list[list[str | None]]
    late: "PageAnnotations | None" = None      # the differing reading of page.late_image (ADR 0003 §10)
    clipped: list[int] = dataclasses.field(default_factory=list)   # per system: chords touching the frame top
    cut: list[tuple[float, int]] = dataclasses.field(default_factory=list)   # clipped chord rows: (x, unread marks)


def annotate_page(page, events: list[list], polarity: str, fps: float, scale: float = 1.0,
                  style: StrokeStyle | None = None, hopos: bool = True) -> PageAnnotations:
    """Annotations of every system of a page (sets the events' `stroke` from page.image). With a text_change hint
    (ADR 0003 §10) page.late_image is read too, on copies of the events: equal readings are DEBUG only; different
    ones are returned as `late` (the pipeline uses them for the page's later repeats, or WARNs for a page played once).

    Args:
        page: video.Page (image, late_image, text_change, repeat, systems).
        events: Per system of the page, its RawEvents.
        polarity: Video polarity.
        fps: Frame rate (time of the text change in the WARNING).
        scale: Working scale k (location text).
        style: The video's stroke style (stroke_style); None = no strokes.
        hopos: As for annotate.
    """
    cut: list[tuple[float, int]] = []
    chords = [annotate(page, sy, ev, polarity, scale=scale, style=style, cut=cut, hopos=hopos)
              for sy, ev in zip(page.systems, events)]
    out = PageAnnotations(chords, [[e.stroke for e in ev] for ev in events],
                          clipped=[sum(c.clipped for c in cs) for cs in chords], cut=cut)
    if page.late_image is None:
        return out
    copies = [[dataclasses.replace(e, stroke=None) for e in ev] for ev in events]
    held: list[logging.LogRecord] = []

    def hold(record: logging.LogRecord) -> bool:
        held.append(record)
        return False

    log.addFilter(hold)             # the late frame's reports are made only when it reads differently (F-73a)
    try:
        # the copies share the original RawNotes, and the notation does not change within a page: no H / P re-read
        late_chords = [annotate(page, sy, ev, polarity, page.late_image, scale, style, hopos=False)
                       for sy, ev in zip(page.systems, copies)]
    finally:
        log.removeFilter(hold)
    late = PageAnnotations(late_chords, [[e.stroke for e in ev] for ev in copies])
    at = where(page.index, page.t0, page.systems[0].x0 if page.systems else 0, None, scale)
    if ([[c.text for c in cs] for cs in late.chords] == [[c.text for c in cs] for cs in out.chords]
            and late.strokes == out.strokes):
        log.debug("%s: text_change hint, but the late frame reads the same annotations", at)
        return out
    for record in held:
        log.handle(record)
    # whether the later plays use them is the pipeline's decision, once the page's final repeat is known (cr-wp7 M1)
    log.info("%s: annotations change within the page (the late frame reads differently)", at)
    out.late = late
    return out


def _without_lines(mask: np.ndarray, ys: list[float], s: float) -> np.ndarray:
    """The mask without staff-line pixels (on the rows of each line, runs longer than LINE_RUN_S; digits are
    narrower), then closed vertically across those rows so a tall digit the line ran through is one piece again."""
    out = mask.astype(np.uint8).copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, int(layout.LINE_RUN_S * s)), 1))
    bridge = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
    for y in ys:
        a, b = max(0, int(np.floor(y)) - 1), min(out.shape[0], int(np.ceil(y)) + 2)
        out[a:b] &= 1 - cv2.morphologyEx(out[a:b], cv2.MORPH_OPEN, kernel)
        c, d = max(0, a - 3), min(out.shape[0], b + 3)
        out[a:b] |= cv2.morphologyEx(out[c:d], cv2.MORPH_CLOSE, bridge)[a - c:b - c]
    return out


def _digit_boxes(mask: np.ndarray, x0: int, x1: int, y0: int, y1: int, unit: float) -> list[Box]:
    """Time-signature digit candidates in a window: components TIME_SIG_H_S tall (in `unit`) and TIME_SIG_MIN_ASPECT
    wide (stems are thinner). A component as tall as two such digits (bold digits touching each other: chauchau) is
    cut at the row within TIME_SIG_CUT of its middle where both halves read best with the meter group."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask[y0:y1, x0:x1], connectivity=8)
    lo, hi = layout.TIME_SIG_H_S[0] * unit, layout.TIME_SIG_H_S[1] * unit
    boxes = []
    for k in range(1, n):
        b = Box(int(st[k, 0]) + x0, int(st[k, 1]) + y0, int(st[k, 2]), int(st[k, 3]))
        if 2 * lo <= b.h <= 2 * hi and b.w >= layout.TIME_SIG_MIN_ASPECT * b.h / 2:
            crop = mask[b.y:b.y1, b.x:b.x1]
            best: tuple[float, int] | None = None
            for r in range(int((0.5 - layout.TIME_SIG_CUT) * b.h), int(np.ceil((0.5 + layout.TIME_SIG_CUT) * b.h))):
                halves = [_tight(crop[:r]), _tight(crop[r:])]
                if all(h.any() for h in halves):
                    score = sum(glyphs.match(h, "meter").score for h in halves)
                    if best is None or score > best[0]:
                        best = (score, r)
            if best is not None:
                boxes += [_ink_box(mask, Box(b.x, b.y, b.w, best[1])),
                          _ink_box(mask, Box(b.x, b.y + best[1], b.w, b.h - best[1]))]
                continue
        boxes.append(b)
    boxes = [b for b in boxes if lo <= b.h <= hi and b.w >= layout.TIME_SIG_MIN_ASPECT * b.h]
    # the TAB clef letters are as tall and stacked too: never time-signature digits
    return [b for b in boxes if not _clef_letter(mask[b.y:b.y1, b.x:b.x1])]


def _ink_box(mask: np.ndarray, b: Box) -> Box:
    """The box shrunk to the ink inside it (a half of a cut component keeps only its own width)."""
    ys, xs = np.nonzero(mask[b.y:b.y1, b.x:b.x1])
    if ys.size == 0:
        return b
    return Box(b.x + int(xs.min()), b.y + int(ys.min()), int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)


def _clef_letter(crop: np.ndarray) -> bool:
    m = glyphs.match(_tight(crop), "fret")
    return m.confident and m.label in ("T", "A", "B")


def _stacks(boxes: list[Box]) -> list[tuple[list[Box], Box]]:
    """(numerator boxes left to right, denominator box): every box above a candidate denominator, overlapping its x
    range widened by its width on each side and ending within half its height above its middle (a two-digit
    numerator such as interstellar's 12/8 sits over a one-digit denominator)."""
    out = []
    for low in boxes:
        ups = sorted((a for a in boxes if a is not low and a.y1 <= low.y + low.h / 2
                      and low.y - a.y1 <= low.h / 2
                      and min(a.x1, low.x1 + low.w) - max(a.x, low.x - low.w) > 0), key=lambda a: a.x)
        if ups:
            out.append((ups, low))
    return out


def _digits(mask: np.ndarray, boxes: list[Box], char_w: float) -> list[glyphs.Match]:
    """The meter-group readings of a row of digit boxes; a box wider than CHAR_SPLIT_W x char_w is read as the
    touching digits split() finds (a touching '12')."""
    out = []
    for b in boxes:
        crop = _tight(mask[b.y:b.y1, b.x:b.x1])
        pieces = split(crop, char_w, group="meter") if crop.shape[1] > layout.CHAR_SPLIT_W * char_w else None
        out += [glyphs.match(p, "meter") for p in (pieces or [crop])]
    return out


def read_time_signatures(page, system: staff.System, polarity: str | None = None, image: np.ndarray | None = None,
                         scale: float = 1.0, boxes: list[tuple[float, float]] | None = None
                         ) -> dict[int, tuple[int, int]]:
    """Time signatures at the start of any bar (ADR 0005 §5): in the first TIME_SIG_WINDOW_S of the bar (after the
    TAB clef letters, if any), in the TAB or in the 5-line staff above it, a numerator (one or two digits) stacked
    over a denominator, each TIME_SIG_H_S tall in units of their own staff's spacing, read with the 'meter'
    reference group (engraved digits; lead, WP6 Q4); accepted when every digit is confident, the numerator is 1-16
    and the denominator 2, 4 or 8. Structure (cr-frets A1): each digit at least TIME_SIG_DIGIT_MIN tall (fret digits
    are at most DIGIT_H_S[1]), the stack at least TIME_SIG_STACK_MIN tall and centred on the staff within
    TIME_SIG_CENTRE_TOL (all in the staff's spacing). Their components are taller than a fret digit, so they are
    never offered as frets.

    Args:
        page: video.Page.
        system: The system read.
        polarity: As for read_chords.
        image: As for read_chords.
        scale: As for read_chords.
        boxes: If given, receives the x range (page px) of every time signature read.

    Returns:
        Bar slot (index into system.bars) -> (numerator, denominator) starting there.
    """
    image = page.image if image is None else image
    if polarity is None:
        polarity = staff.detect_polarity(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    s = system.s
    mask = ink.ink_mask(image, polarity, s)
    staves = [(system.string_y, s)]
    if system.notation is not None:
        top, bottom, spacing = system.notation
        staves.append(([top + k * spacing for k in range(5)], spacing))
    out: dict[int, tuple[int, int]] = {}
    for slot, (a, b) in enumerate(system.bars):
        for ys, unit in staves:
            y0, y1 = max(0, int(ys[0] - unit)), min(mask.shape[0], int(np.ceil(ys[-1] + unit)) + 1)
            clean = _without_lines(mask, ys, unit)
            end = min(b, int(a + layout.TIME_SIG_WINDOW_S * s + _clef_width(clean, a, b, ys, s)))
            middle = (ys[0] + ys[-1]) / 2
            for ups, low in _stacks(_digit_boxes(clean, a, end, y0, y1, unit)):
                # structure (cr-frets A1): digits taller than any fret digit, the pair spanning the staff and
                # centred on it; two frets on adjacent strings are neither
                top_y = min(u.y for u in ups)
                if (min(min(u.h for u in ups), low.h) < layout.TIME_SIG_DIGIT_MIN * unit
                        or low.y1 - top_y < layout.TIME_SIG_STACK_MIN * unit
                        or abs((top_y + low.y1) / 2 - middle) > layout.TIME_SIG_CENTRE_TOL * unit):
                    continue
                num, den = _digits(clean, ups, low.w), _digits(clean, [low], low.w)
                at = where(page.index, page.t0, (low.x + low.x1) / 2, None, scale)
                text = "".join(m.label for m in num), "".join(m.label for m in den)
                if not (text[0].isdigit() and text[1] in ("2", "4", "8") and 1 <= int(text[0]) <= 16):
                    continue
                if not all(m.confident for m in num + den):
                    if all(m.score >= layout.TIME_SIG_WARN for m in num + den) and text[0] != "1":   # notation ink
                        log.warning("%s: [text] uncertain time signature '%s/%s' (%s); not converted", at, *text,
                                    ", ".join(f"{m.score:.2f}" for m in num + den))
                    continue
                meter = (int(text[0]), int(text[1]))
                if out.get(slot, meter) != meter:
                    log.warning("%s: [text] two time signatures %s and %s in one bar; keeping %s", at, out[slot],
                                meter, out[slot])
                    continue
                out[slot] = meter
                if boxes is not None:
                    boxes.append((float(min(u.x for u in ups + [low])), float(max(u.x1 for u in ups + [low]))))
                log.info("%s: time signature %d/%d", at, *meter)
    return out


def _clef_width(mask: np.ndarray, a: int, b: int, ys: list[float], s: float) -> int:
    """Width of the clef at the start of a bar: the TAB clef letters (components read 'T', 'A' or 'B' with the fret
    group) or a staff clef (a component taller than the staff: interstellar's treble clef before its 12/8), whose
    left edge is within TIME_SIG_WINDOW_S of the bar start; 0 if none."""
    y0, y1 = max(0, int(ys[0] - s)), min(mask.shape[0], int(np.ceil(ys[-1] + s)) + 1)
    x1 = min(b, int(a + layout.TIME_SIG_WINDOW_S * s))
    n, _, st, _ = cv2.connectedComponentsWithStats(mask[y0:y1, a:x1], connectivity=8)
    right = 0
    for k in range(1, n):
        if st[k, 3] < layout.TEXT_MIN_S * s:
            continue
        crop = mask[y0 + st[k, 1]:y0 + st[k, 1] + st[k, 3], a + st[k, 0]:a + st[k, 0] + st[k, 2]]
        if st[k, 3] >= ys[-1] - ys[0] or glyphs.match(crop, "fret").label in ("T", "A", "B"):
            right = max(right, int(st[k, 0] + st[k, 2]))
    return right


# ADR 0005 §4: capo 1-12 ("capo" ["fret"] number), tempo 30-300 ("♩" | "bpm" | "tempo", "=", number), tuning words
CAPO_WORDS = ("capo",)
TEMPO_WORDS = ("♩", "bpm", "tempo")
TUNING_WORDS = ("tune", "tuning", "drop")
# WP6: tuning texts that are one uniform shift of all six strings (spaces removed, lower case) -> semitones; the whole
# text must be the phrase ("1 1/2 step down", "Drop D tuning, 1/2 step down" are other tunings; cr-final M2)
TUNING_SHIFTS = ((re.compile(r"(tuning[:=]?)?(tuned?down(1/2|half)steps?|(1/2|half)steps?down|e(b|♭)tuning)"), -1),)


def tuning_shift(text: str) -> int | None:
    """The uniform shift a tuning text names ("Tune down 1/2 step" -> -1); None for any other tuning text."""
    plain = "".join(text.lower().split())
    return next((shift for pattern, shift in TUNING_SHIFTS if pattern.fullmatch(plain)), None)


# WP6: the phrases the 'tune' group re-reads (direction and amount both in the phrase); characters -> tune labels
# (no "Eb tuning": the group has no 'B' / 'D' to tell "Bb tuning" from it; the meta group's text still takes it)
TUNING_PHRASES = ("Tune down 1/2 step", "Tuned down 1/2 step", "Tune down half step", "Tuned down half step",
                  "Half step down", "1/2 step down")
_TUNE_LABEL = {"/": "slash", "♭": "b"}


def line_images(mask: np.ndarray, s: float) -> list[tuple[np.ndarray, float]]:
    """The text lines of a text mask (lines_of, as _text_lines) of at least TUNE_MIN_BOXES components, each as its
    own ink image (only its components' boxes) with its median component height."""
    out = []
    for line in sorted(lines_of(components(mask, s)), key=lambda line: min(b.y for b in line)):
        if len(line) < layout.TUNE_MIN_BOXES:
            continue
        y0, y1, x0, x1 = min(b.y for b in line), max(b.y1 for b in line), min(b.x for b in line), max(b.x1 for b in line)
        img = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for b in line:
            img[b.y - y0:b.y1 - y0, b.x - x0:b.x1 - x0] |= mask[b.y:b.y1, b.x:b.x1].astype(np.uint8)
        out.append((img, float(np.median([b.h for b in line]))))
    return out


def tuning_phrase(img: np.ndarray, h: float) -> tuple[str, float] | None:
    """A TUNING_PHRASES phrase read in a line image (line_images) with the 'tune' glyph group (phrase_fits).
    Accepted when the mean letter score >= TUNE_MEAN_MIN and every letter >= TUNE_CHAR_MIN.

    Returns:
        (phrase, mean score) of the best accepted phrase, or None.
    """
    best: tuple[str, float] | None = None
    for phrase, letters, _ in phrase_fits(img, h):
        mean = float(np.mean(letters))
        log.debug("tuning phrase '%s': mean %.2f, lowest letter %.2f", phrase, mean, min(letters))
        if mean >= layout.TUNE_MEAN_MIN and min(letters) >= layout.TUNE_CHAR_MIN and (best is None or mean > best[1]):
            best = (phrase, mean)
    return best


def phrase_fits(img: np.ndarray, h: float) -> list[tuple[str, list[float], list[tuple[int, int]]]]:
    """Each TUNING_PHRASES phrase fitted to each run of ink of a line image without a blank of TUNE_CLUSTER_GAP x h:
    the run is cut, at column minima, into the phrase's letters (spaces dropped; touching serif letters are cut
    apart), the cut maximising the summed 'tune' score of the expected letters. The letters fill the run (first and
    last within TUNE_EDGE x h of its ends): a phrase inside a longer text is another tuning (cr-final M2).

    Returns:
        (phrase, score of each letter, column span of each letter in img) per run and phrase that fits at all.
    """
    refs = glyphs.references("tune")
    column = {label: k for k, label in enumerate(refs.labels)}
    wants = {p: [column[_TUNE_LABEL.get(c, c)] for c in p if c != " "] for p in TUNING_PHRASES}
    lo, hi = (w * h for w in layout.TUNE_CHAR_W)
    cols = img.sum(axis=0)
    inked = np.flatnonzero(cols)
    out: list[tuple[str, list[float], list[tuple[int, int]]]] = []
    if not inked.size:
        return out
    breaks = np.flatnonzero(np.diff(inked) > layout.TUNE_CLUSTER_GAP * h)
    for a0, a1 in zip(np.r_[inked[0], inked[breaks + 1]], np.r_[inked[breaks] + 1, inked[-1] + 1]):
        if not min(len(w) for w in wants.values()) * lo <= a1 - a0 <= max(len(w) for w in wants.values()) * hi:
            continue
        c = np.r_[cols[a0:a1], 0]
        minima = {k for k in range(1, a1 - a0) if c[k] <= c[k - 1] and c[k] <= c[k + 1]}
        # a run of equal minima (a blank, a serif joint) counts by its two ends, as in split()
        cuts = [0] + sorted(k for k in minima if k - 1 not in minima or k + 1 not in minima) + [a1 - a0]
        segs, vecs = {}, []
        for i, a in enumerate(cuts):
            for b in cuts[i + 1:]:
                if b - a > hi + layout.TUNE_SPACE * h:
                    break
                part = img[:, a0 + a:a0 + b]
                ys, xs = np.nonzero(part)
                if xs.size and lo <= xs[-1] - xs.min() + 1 <= hi:
                    segs[(a, b)] = len(vecs)
                    vecs.append(glyphs.normalize(part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]))
        if not vecs:
            continue
        scores = glyphs.label_scores(np.stack(vecs), refs)
        for phrase, want in wants.items():
            # ends[c] = (sum, letter scores, spans) of the best cut of the letters so far ending at cut c
            ends: dict[int, tuple[float, list[float], list[tuple[int, int]]]] = {
                c0: (0.0, [], []) for c0 in cuts if c0 <= layout.TUNE_EDGE * h}
            for label in want:
                nxt: dict[int, tuple[float, list[float], list[tuple[int, int]]]] = {}
                for (a, b), k in segs.items():
                    if a in ends:
                        v = float(scores[k, label])
                        total = ends[a][0] + v
                        if b not in nxt or total > nxt[b][0]:
                            nxt[b] = (total, ends[a][1] + [v], ends[a][2] + [(a0 + a, a0 + b)])
                ends = nxt
            ends = {b: e for b, e in ends.items() if b >= a1 - a0 - layout.TUNE_EDGE * h}
            if ends:
                _, letters, spans = max(ends.values(), key=lambda e: e[0])
                out.append((phrase, letters, spans))
    return out


@dataclass
class MetaText:
    """Capo / tempo read from on-screen text (None = not found), tuning text seen, and the decoded lines."""
    capo: int | None
    tempo: float | None
    tuning_text: bool
    evidence: list[str]
    tuning: int = 0             # the uniform shift the tuning text names (tuning_shift); 0 = standard written
    tuning_line: str | None = None  # the tuning line the notice quotes: the one that gave `tuning`, else the first


def stable_image(frames: list[np.ndarray], polarity: str) -> np.ndarray:
    """The static overlay of a run of frames (lead, WP6): per pixel the least ink-bright grey over the frames (the
    3-frame AND of the notation masks, over a long time base). Capo / tempo / tuning text overlaid on live video
    stays; the moving video behind it does not (mishiranu's "Capo.3"). Returned as a BGR frame in the video's
    polarity, for the text readers."""
    grey = np.stack([ink.normalise(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), polarity) for f in frames]).min(axis=0)
    return cv2.cvtColor(ink.normalise(grey, polarity), cv2.COLOR_GRAY2BGR)


def stable_mask(frames: list[np.ndarray], polarity: str) -> np.ndarray:
    """Ink of the static overlay of a run of frames: the stable image (stable_image) cut at META_STABLE_RATIO of
    its 99.5th-percentile ink brightness, relative to the overlay text itself (its drop shadow and the static
    scenery behind are darker)."""
    grey = ink.normalise(cv2.cvtColor(stable_image(frames, polarity), cv2.COLOR_BGR2GRAY), polarity).astype(np.float32)
    return grey >= layout.META_STABLE_RATIO * float(np.percentile(grey, 99.5))


def text_lines(image: np.ndarray | None, polarity: str, s: float, systems: list[staff.System],
               mask: np.ndarray | None = None) -> list[list[Options]]:
    """Every text line outside the staff bands (of `image`'s ink, or of the given ink `mask`) as its characters'
    top meta labels (a ' ' entry between words), top to bottom."""
    return [chars for chars, _, _ in _text_lines(image, polarity, s, systems, mask)]


def _text_lines(image: np.ndarray | None, polarity: str, s: float, systems: list[staff.System],
                mask: np.ndarray | None = None) -> list[tuple[list[Options], list[np.ndarray | None], float]]:
    """text_lines with each character's crop (None for the ' ' entries) and the line's character width."""
    mask = text_mask(ink.ink_mask(image, polarity, s) if mask is None else mask, systems)
    out = []
    for line in sorted(lines_of(components(mask, s)), key=lambda line: min(b.y for b in line)):
        narrow = [b.w for b in line if b.w <= b.h]
        char_w = float(np.median(narrow)) if narrow else layout.CHAR_W_RATIO * float(np.median([b.h for b in line]))
        chars: list[Options] = []
        crops: list[np.ndarray | None] = []
        for word in words_of(line):
            if chars:
                chars.append([(" ", 1.0)])
                crops.append(None)
            for b in word:
                crop = mask[b.y:b.y1, b.x:b.x1].astype(np.uint8)
                # touching serif letters ('Tun' of chauchau's "Tune down") are read as the pieces split() finds
                pieces = (split(crop, char_w, group="meta")
                          if layout.CHAR_SPLIT_W * char_w < crop.shape[1] <= layout.CHORD_MAX_CHARS * char_w
                          and not top_labels(crop, "meta")[1] else None) or [crop]
                chars += [top_labels(p, "meta")[0] for p in pieces]
                crops += pieces
        out.append((chars, crops, char_w))
    return out


def _plain(chars: list[Options]) -> str:
    return "".join(LABEL_TEXT.get(c[0][0], c[0][0]) for c in chars)


def _find(chars: list[Options], words: tuple[str, ...]) -> int | None:
    """End index of the first run of characters spelling one of `words` (case-insensitive): every character has the
    letter among its top labels, and its best label is that letter for all characters but at most one in a word of
    four or more letters (dream's 'fret' read 'eet'; garbage text has the letters only lower down); a shorter word
    must be read confidently; None if none."""
    for k in range(len(chars)):
        for word in words:
            if k + len(word) > len(chars):
                continue
            run = chars[k:k + len(word)]
            if not all(any(label.lower() == ch for label, _ in c) for c, ch in zip(run, word)):
                continue
            misses = sum(c[0][0].lower() != ch for c, ch in zip(run, word))
            if len(word) < 4 and not all(_sure(c) for c in run):
                continue        # a short keyword ('♩', 'bpm') must be read confidently: a stray mark is no tempo
            if misses <= (1 if len(word) >= 4 else 0):
                return k + len(word)
    return None


def _sure(options: Options) -> bool:
    """The best label of a character is confident (glyphs.Match.confident on its top two)."""
    best, second = options[0][1], options[1][1] if len(options) > 1 else -1.0
    return best >= layout.MATCH_MIN and best - second >= layout.MATCH_MARGIN


def _metronome(chars: list[Options]) -> tuple[int | None, str, str] | None:
    """A metronome mark that _find cannot take because its note symbol is not confident (light's bold serif '♩=95':
    0.76 / 0.79 / 0.80): the first '♩' best label right before a confident '=', then 2-3 digit best labels ending
    the word. Its value counts when the note symbol and every digit score at least TEMPO_MARK_MIN, each MATCH_MARGIN
    over its runner-up.

    Returns:
        (value, or None when it does not count; the characters' scores as text; why it does not count, '' when it
        does), or None when no '♩' stands before a confident '='.
    """
    for k in range(len(chars) - 1):
        if chars[k][0][0] != "♩" or chars[k + 1][0][0] != "=" or not _sure(chars[k + 1]):
            continue
        run = []
        j = k + 2
        while j < len(chars) and chars[j][0][0].isdigit() and len(run) < 3:
            run.append(chars[j])
            j += 1
        scores = ", ".join(f"'{c[0][0]}' {c[0][1]:.2f}" for c in [chars[k], chars[k + 1]] + run)
        if len(run) < 2 or not (j == len(chars) or chars[j][0][0] == " "):
            return None, scores, "not 2-3 digits ending the word"

        def clear(c: Options) -> bool:
            return c[0][1] >= layout.TEMPO_MARK_MIN and (len(c) < 2 or c[0][1] - c[1][1] >= layout.MATCH_MARGIN)

        if not all(clear(c) for c in [chars[k]] + run):
            return None, scores, "low confidence"
        return int("".join(c[0][0] for c in run)), scores, ""
    return None


def _number(chars: list[Options], start: int, digits: int) -> int | None:
    """The first run of up to `digits` characters read as digits (best label) within META_NUMBER_REACH characters
    after `start` (skipping '.', '=', spaces and a word such as 'fret'); None when one of its digits is not
    confident (cr-frets A3: a '1' read '7' must not make a tempo)."""
    for k in range(start, min(len(chars), start + layout.META_NUMBER_REACH)):
        if chars[k][0][0].isdigit():
            run = []
            while k < len(chars) and chars[k][0][0].isdigit() and len(run) < digits:
                run.append(chars[k])
                k += 1
            return int("".join(c[0][0] for c in run)) if all(_sure(c) for c in run) else None
    return None


def _digit(crop: np.ndarray) -> glyphs.Match:
    """The crop read among the digits only (best digit, runner-up the next digit)."""
    refs = glyphs.references("meta")
    row = glyphs.label_scores(glyphs.normalize(_tight(crop))[None], refs)[0]
    order = sorted((j for j, label in enumerate(refs.labels) if label in DIGITS), key=lambda j: -row[j])
    return glyphs.Match(refs.labels[order[0]], float(row[order[0]]), refs.labels[order[1]], float(row[order[1]]))


def _digit_run(crop: np.ndarray, char_w: float, most: int) -> list[glyphs.Match] | None:
    """A crop as 1..`most` touching digits, each confident among the digits: the whole crop, else cuts at the local
    ink minima of its columns (as `split`), the segmentation with the best mean score; None if there is none."""
    cols = crop.sum(axis=0)
    w = crop.shape[1]

    def read(a: int, b: int, left: int) -> list[glyphs.Match] | None:
        piece = crop[:, a:b]
        if not piece.any() or left < 1:
            return None
        whole = _digit(piece)
        best = [whole] if whole.confident else None
        if left > 1 and b - a > layout.CHAR_SPLIT_W * char_w:
            lo, hi = a + max(1, int(layout.SPLIT_MARGIN * (b - a))), a + int((1 - layout.SPLIT_MARGIN) * (b - a))
            for c in sorted((c for c in range(lo, hi) if cols[c] <= min(cols[c - 1], cols[c + 1])),
                            key=lambda c: cols[c])[:layout.SPLIT_CUTS]:
                first = read(a, c, 1)
                rest = read(c, b, left - 1) if first else None
                if first and rest and (best is None or np.mean([m.score for m in first + rest])
                                       > np.mean([m.score for m in best])):
                    best = first + rest
        return best

    return read(0, w, most)


def _split_number(chars: list[Options], crops: list[np.ndarray | None], start: int, digits: int,
                  char_w: float) -> int | None:
    """One attempt at a number that _number could not read (marlboro's '80': two touching digits read '.' or 'm'):
    the first word after the keyword that is not a confident '=' or ':' is read as digits only - after a tempo
    keyword only a number can follow - each component at least META_DIGIT_H of the word's tallest split into touching
    digits, every digit confident among the digits. None if that fails."""
    k = start
    while k < len(chars) and (crops[k] is None or chars[k][0][0] in "=:" and _sure(chars[k])):
        k += 1
    word = []
    while k < len(chars) and crops[k] is not None:
        word.append(crops[k])
        k += 1
    found: list[glyphs.Match] = []
    for crop in word:
        if crop.shape[0] < layout.META_DIGIT_H * max(c.shape[0] for c in word):
            continue                # not a digit of the number (marlboro: a piece of the playback cursor, 22 x 3 px)
        got = _digit_run(crop, char_w, digits - len(found))
        if got is None:
            return None
        found += got
    return int("".join(m.label for m in found)) if found else None


def _agree(what: str, hits: list[tuple[int, int, str]], where_: list[str] | None = None) -> int | None:
    """The value of a capo / tempo read in several sources (value, source index, line): all agree, or a strict
    majority (the others WARNed); else none, WARNed with the readings (lead, A3)."""
    if not hits:
        return None
    values = [v for v, _, _ in hits]
    best = max(set(values), key=values.count)
    if values.count(best) == len(values):
        return best
    def at(k: int) -> str:
        return where_[k] if where_ and k < len(where_) else f"source {k}"

    others = "; ".join(f"{at(k)}: {v} ('{text}')" for v, k, text in hits if v != best)
    if values.count(best) * 2 > len(values):
        log.warning("[text] %s %d read in %d of %d sources; differing: %s", what, best, values.count(best),
                    len(values), others)
        return best
    log.warning("[text] %s readings disagree (%s); not applied", what,
                "; ".join(f"{at(k)}: {v} ('{text}')" for v, k, text in hits))
    return None


def read_meta(images: list[np.ndarray], profile, systems: list[list[staff.System]] | None = None,
              segments: list[list[np.ndarray]] | None = None, where: list[str] | None = None) -> MetaText:
    """Capo, tempo and tuning text (ADR 0005 §4) from the probe frames, the non-TAB screens and the first TAB pages.

    Args:
        images: Frames to read one by one, in time order (working scale).
        profile: video.VideoProfile (polarity, s).
        systems: Per image, its TAB systems (their bands are not text); None = no systems on any image.
        segments: Runs of frames (a title screen; frames spread over the first TAB pages) whose static overlay is
            read as one stable image (lead, WP6: overlay text on live video, mishiranu's "Capo.3").
        where: One location text per source, images first then segments (e.g. "page 3 @ 00:12.4", "screen
            00:00.0-00:06.8"), used in the WARNINGs; None = "source k" (WP7 7.1).

    Returns:
        Capo (1-12) and tempo (30-300) when their confident readings agree over the sources (images first, then
        the runs; source k in the WARNINGs); a tuning line gives one WARNING and, when it names a uniform shift
        (tuning_shift, or a TUNING_PHRASES phrase re-read with the 'tune' group: tuning_phrase), the first such
        shift; otherwise standard tuning is written.
    """
    masks = [text_mask(ink.ink_mask(image, profile.polarity, profile.s), systems[k] if systems else [])
             for k, image in enumerate(images)]
    masks += [stable_mask(run, profile.polarity) for run in segments or [] if run]
    sources = [_text_lines(None, profile.polarity, profile.s, [], mask) for mask in masks]
    capos: list[tuple[int, int, str]] = []
    tempos: list[tuple[int, int, str]] = []
    tuning = False
    shift = 0
    said: tuple[str, str] | None = None     # the tuning line the one WARNING names: the first, or the one with the shift
    evidence: list[str] = []
    for k, lines in enumerate(sources):
        for chars, crops, char_w in lines:
            text = _plain(chars)
            found = False
            for words, digits, lo, hi, hits, what in ((CAPO_WORDS, 2, 1, 12, capos, "capo"),
                                                       (TEMPO_WORDS, 3, 30, 300, tempos, "tempo")):
                end = _find(chars, words)
                if end is None and what == "tempo":
                    mark = _metronome(chars)
                    at = where[k] if where and k < len(where) else f"source {k}"
                    if mark is not None and mark[0] is not None and lo <= mark[0] <= hi:
                        log.info("%s: metronome mark read below the confident level (%s): tempo %d", at, mark[1],
                                 mark[0])
                        hits.append((mark[0], k, text))
                        found = True
                    elif mark is not None and mark[0] is not None:      # never dropped silently (WP-D)
                        log.warning("[text] tempo mark '%s' in %s: %d is out of range (%d-%d); not applied", text,
                                    at, mark[0], lo, hi)
                    elif mark is not None:
                        log.warning("[text] tempo mark '%s' in %s: %s (%s); not applied", text, at, mark[2], mark[1])
                if end is None:
                    continue
                value = _number(chars, end, digits)
                split = False
                if value is None and what == "tempo":
                    value = _split_number(chars, crops, end, digits, char_w)
                    if value is not None:
                        split = True
                        text = f"{text} (number read as digits: {value})"
                        log.info("%s: tempo number read as touching digits: %d", where[k] if where and k < len(where)
                                 else f"source {k}", value)
                if value is None or split and not lo <= value <= hi:    # a split out of range is no tempo (minor c)
                    log.warning("[text] %s text '%s' in %s without a confident number; not applied", what,
                                text, where[k] if where and k < len(where) else f"source {k}")
                elif lo <= value <= hi:
                    hits.append((value, k, text))
                    found = True
            if _find(chars, TUNING_WORDS) is not None:
                found = True
                named = tuning_shift(text)
                if not tuning or named and not shift:
                    said = (text, where[k] if where and k < len(where) else f"source {k}")
                tuning = True
                shift = shift or named or 0
            if found and text not in evidence:
                evidence.append(text)
        if not shift:       # WP6: serif tuning phrases the meta group cannot spell, re-read with the 'tune' group
            for line, height in line_images(masks[k], profile.s):
                phrase = tuning_phrase(line, height)
                if phrase is None:
                    continue
                shift = tuning_shift(phrase[0]) or 0
                said = (phrase[0], f"{where[k] if where and k < len(where) else f'source {k}'}; tuning letters, "
                                   f"score {phrase[1]:.2f}")
                tuning = True
                if phrase[0] not in evidence:
                    evidence.append(phrase[0])
                break
    if said is not None:        # one WARNING, stating what is written (cr-gp8 n4)
        log.warning("[text] tuning text found ('%s', %s); %s", *said,
                    f"written as a {shift:+d} semitone shift" if shift else "standard tuning written")
    capo, tempo = _agree("capo", capos, where), _agree("tempo", tempos, where)
    log.info("Meta text: capo %s, tempo %s, tuning text %s (shift %d); lines %s", capo, tempo, tuning, shift,
             evidence)
    return MetaText(capo, None if tempo is None else float(tempo), tuning, evidence, shift,
                    None if said is None else said[0])


@dataclass
class BarNumber:
    """A printed bar-number candidate: its number, offset of its bottom above the top line and height (both in the
    staff's spacing), and its x (page px)."""
    number: int
    dy: float
    h: float
    x: float


def read_bar_numbers(page, system: staff.System, polarity: str | None = None, image: np.ndarray | None = None,
                     scale: float = 1.0) -> dict[int, BarNumber]:
    """Bar-number candidates of one system (decision D5): a word of digits within BAR_NO_BAND_S above the top line
    of the system's top staff (its 5-line staff if it has one), BAR_NO_H_S tall, starting within BAR_NO_X_S of a
    bar's left edge, every digit read confidently with the meta group (digits only; italic faces included); not
    with a period beside it nor under a bracket stroke (volta '1.', cr-frets A4). consistent_bar_numbers keeps the
    ones at the video's bar-number position and in order. A number is never a chord name (the chord grammar needs a
    root) nor a fret (it lies outside the TAB band).

    Args:
        page: video.Page.
        system: The system read.
        polarity: As for read_chords.
        image: As for read_chords.
        scale: As for read_chords.

    Returns:
        Bar slot (index into system.bars) -> candidate.
    """
    image = page.image if image is None else image
    if polarity is None:
        polarity = staff.detect_polarity(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    s = system.s
    mask = text_mask(ink.ink_mask(image, polarity, s), [])          # the staff bands are excluded by position below
    if system.notation is not None:
        top, _, unit = system.notation
    else:
        top, unit = system.string_y[0], s
    y_top = max(0, int(top - layout.BAR_NO_BAND_S * s))
    band = [b for b in components(mask, s) if y_top <= b.y and b.y1 <= top
            and layout.BAR_NO_H_S[0] * unit <= b.h <= layout.BAR_NO_H_S[1] * unit]
    dots = _specks(mask[y_top:int(top)], s, y_top)
    starts = [system.x0] + [b for _, b in system.barlines]
    out: dict[int, BarNumber] = {}
    for line in lines_of(band):
        for word in words_of(line):
            reads = [glyphs.match_among(mask[b.y:b.y1, b.x:b.x1].astype(np.uint8), "meta", DIGITS) for b in word]
            if not all(m.confident for m in reads):
                continue
            x = word[0].x
            x1, y0, y1 = max(b.x1 for b in word), min(b.y for b in word), max(b.y1 for b in word)
            height = y1 - y0
            if any(x1 <= d.x <= x1 + layout.TEXT_WORD_GAP * 2 * height and y0 + height / 2 <= d.y for d in dots):
                log.debug("bar number candidate with a period (volta?) at x=%d dropped", x)
                continue
            if _under_bracket(mask, x, x1, y0, height):
                log.debug("bar number candidate under a bracket (volta / tuplet) at x=%d dropped", x)
                continue
            edge = min(starts, key=lambda e: abs(e - x))
            if abs(edge - x) > layout.BAR_NO_X_S * s:
                continue
            slot = next((k for k, (a, _) in enumerate(system.bars) if abs(a - edge) <= layout.BAR_NO_X_S * s), None)
            if slot is None:
                continue
            number = int("".join(m.label for m in reads))
            if slot in out and out[slot].number != number:
                log.warning("%s: [text] two bar numbers %d and %d over one bar; keeping %d",
                            where(page.index, page.t0, x, None, scale), out[slot].number, number, out[slot].number)
                continue
            out[slot] = BarNumber(number, (top - y1) / unit, height / unit, float(x))
    return out


def _specks(mask: np.ndarray, s: float, dy: int) -> list[Box]:
    """Period-sized compact specks of a mask region (the test of _dots), page coordinates (region starts at row dy)."""
    n, _, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return [Box(int(st[k, 0]), int(st[k, 1]) + dy, int(st[k, 2]), int(st[k, 3])) for k in range(1, n)
            if _is_dot(int(st[k, 2]), int(st[k, 3]), int(st[k, 4]), s)]


def _is_dot(w: int, h: int, area: int, s: float) -> bool:
    """A period: TEXT_MIN_S / 3 to TEXT_DOT_MAX_S in size, at most DOT_MAX_ASPECT long, DOT_MIN_FILL filled."""
    return (layout.TEXT_MIN_S * s / 3 <= min(w, h) and max(w, h) <= layout.TEXT_DOT_MAX_S * s
            and max(w, h) <= layout.DOT_MAX_ASPECT * min(w, h) and area >= layout.DOT_MIN_FILL * w * h)


def _under_bracket(mask: np.ndarray, x0: int, x1: int, y0: int, height: int) -> bool:
    """A horizontal stroke within one word height above the word, reaching over it and BRACKET_W x its height
    beyond (a volta or tuplet bracket)."""
    rows = mask[max(0, y0 - height):y0, max(0, x0 - 2):int(x1 + layout.BRACKET_W * height)]
    return bool(rows.size) and bool((rows.sum(axis=1) >= 0.9 * rows.shape[1]).any())


def consistent_bar_numbers(pages: list[dict[int, BarNumber]]) -> list[dict[int, int]]:
    """The bar numbers a video prints (lead, A4): candidates at its bar-number position (the most common offset
    and height, within BAR_NO_STYLE_TOL of a spacing; at least BAR_NO_STYLE_MIN of them, else the video prints none),
    then in page order the longest non-decreasing run is kept; the others are out of sequence (WP7 7.1).

    Args:
        pages: Per page, in time order, its candidates (read_bar_numbers; slots of one system).

    Returns:
        Per page, bar slot -> number kept.
    """
    all_ = [b for page in pages for b in page.values()]
    tol = layout.BAR_NO_STYLE_TOL
    mode = max(all_, key=lambda b: sum(abs(o.dy - b.dy) <= tol and abs(o.h - b.h) <= tol for o in all_), default=None)
    near = [b for b in all_ if mode is not None and abs(b.dy - mode.dy) <= tol and abs(b.h - mode.h) <= tol]
    if len(near) < layout.BAR_NO_STYLE_MIN:
        if all_:
            log.debug("bar numbers: %d candidates, no consistent position; the video prints none", len(all_))
        return [{} for _ in pages]
    # in page order, the longest non-decreasing run is kept (a high misread number must not hide the later ones)
    seq = [(k, slot, page[slot]) for k, page in enumerate(pages) for slot in sorted(page) if page[slot] in near]
    keep = _longest_run([b.number for _, _, b in seq])
    out: list[dict[int, int]] = [{} for _ in pages]
    for i, (k, slot, b) in enumerate(seq):
        if i in keep:
            out[k][slot] = b.number
        else:
            log.debug("bar number %d is out of sequence; dropped", b.number)
    return out


def _longest_run(values: list[int]) -> set[int]:
    """Indices of a longest non-decreasing subsequence (O(n^2); a video has at most a few hundred numbers)."""
    best = [1] * len(values)
    prev = [-1] * len(values)
    for i in range(len(values)):
        for j in range(i):
            if values[j] <= values[i] and best[j] + 1 > best[i]:
                best[i], prev[i] = best[j] + 1, j
    i = max(range(len(values)), key=lambda k: best[k], default=-1)
    out = set()
    while i >= 0:
        out.add(i)
        i = prev[i]
    return out
