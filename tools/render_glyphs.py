"""Developer tool (not imported by the app): render synthetic glyph crops from local Windows fonts with Pillow.

Each label is drawn in every font face at several cap heights and cut at several binarisation thresholds
(thin / normal / heavy stroke). A crop is the tight bounding box of the binary ink, like the components the
recognizer cuts from a video frame.

    python tools/render_glyphs.py [group] [out.png]   writes a montage (one row per font) for visual checks
"""
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gp8tab import glyphs, layout  # noqa: E402

log = logging.getLogger("render_glyphs")

FONT_DIR = Path(r"C:\Windows\Fonts")

# family -> font files ('#n' = face index in a .ttc, '@Name' = named instance of a variable font).
# A family is the unit of leave-one-font-out.
FONTS: dict[str, tuple[str, ...]] = {
    "Arial": ("arial.ttf", "arialbd.ttf"),
    "Arial Narrow": ("ARIALN.TTF", "ARIALNB.TTF"),
    "Times New Roman": ("times.ttf", "timesbd.ttf"),
    "Georgia": ("georgia.ttf", "georgiab.ttf"),
    "Cambria": ("cambria.ttc#0", "cambriab.ttf"),
    "Calibri": ("calibri.ttf", "calibrib.ttf", "calibril.ttf"),
    "Segoe UI": ("segoeui.ttf", "segoeuib.ttf", "segoeuil.ttf", "segoeuisl.ttf"),
    "Verdana": ("verdana.ttf", "verdanab.ttf"),
    "Tahoma": ("tahoma.ttf", "tahomabd.ttf"),
    "Bookman Old Style": ("BOOKOS.TTF", "BOOKOSB.TTF"),
    "Garamond": ("GARA.TTF", "GARABD.TTF"),
    "Century": ("CENTURY.TTF",),
    "Consolas": ("consola.ttf", "consolab.ttf"),
    "Courier New": ("cour.ttf", "courbd.ttf"),
    "Lucida Console": ("lucon.ttf",),
    "Malgun Gothic": ("malgun.ttf", "malgunbd.ttf"),
    "Meiryo": ("meiryo.ttc#0", "meiryob.ttc#0"),
    "Yu Gothic": ("YuGothR.ttc#0", "YuGothB.ttc#0"),
    "Noto Sans KR": ("NotoSansKR-VF.ttf@Regular", "NotoSansKR-VF.ttf@Bold"),
    "Trebuchet MS": ("trebuc.ttf", "trebucbd.ttf"),
    "Franklin Gothic": ("framd.ttf", "FRAMDCN.TTF"),
    "Gill Sans": ("GIL_____.TTF", "GILB____.TTF", "GILC____.TTF"),
    "Candara": ("Candara.ttf", "Candarab.ttf"),
    "Corbel": ("corbel.ttf", "corbelb.ttf"),
    "Constantia": ("constan.ttf", "constanb.ttf"),
    "Palatino Linotype": ("pala.ttf", "palab.ttf"),
    "Century Gothic": ("GOTHIC.TTF", "GOTHICB.TTF"),
    "Lucida Sans": ("LSANS.TTF", "LSANSD.TTF"),
    "Microsoft Sans Serif": ("micross.ttf",),
    "Bahnschrift": ("bahnschrift.ttf",),
    "Arial Italic": ("ariali.ttf", "arialbi.ttf"),
    "Times Italic": ("timesi.ttf", "timesbi.ttf"),
}

# label -> text drawn (or several texts drawn under one label). Reject labels (TAB clef letters, strum slash) are
# part of the fret group (ADR 0002 §2). Text groups (ADR 0005 §2): 'chord' characters, 'meta' characters (capo /
# tempo / tuning text), 'stroke' pick-stroke marks; '/' is the label 'slash' (folder-safe, gp8tab.annotations).
GROUP_TEXT: dict[str, dict[str, str | tuple[str, ...]]] = {
    "fret": {**{d: d for d in "0123456789"}, "X": "X", "(": "(", ")": ")",
             "T": "T", "A": "A", "B": "B", "slash": "/"},
    # rests (WP5a): label = note value; whole and half rests are the same bar ('block', told apart by the line it
    # hangs from or sits on, stems.py)
    "rest": {"block": "𝄻", "4": "𝄽", "8": "𝄾", "16": "𝄿",
             "32": "𝅀"},
    "chord": {**{c: c for c in "ABCDEFG" "adgijmsuM" "0123456789" "()+°"}, "#": ("#", "♯"), "b": ("b", "♭"),
              "slash": "/", "-": ("−", "-"),
              # reject labels (lead, WP6): technique / rehearsal letters and notation ink are never chord text
              "P": "P", "H": "H", "T": "T",
              "other": ("♩", "♪", "♫", "♬", "𝅘𝅥", "𝅗𝅥", "↑", "⬆", "▲", "^", "∧")},   # + strum-arrow heads (marlboro)
    "meta": {**{c: c for c in "CapofretunigdmsBPMT=.0123456789"}, "♩": "♩"},
    "stroke": {"down": ("⊓", "Π", "\U0001D1AA"), "up": ("V", "∨", "\U0001D1AB")},
    # engraved time-signature digits (lead, WP6 Q4): bold serif faces, see GROUP_FONTS
    "meter": {d: d for d in "0123456789"},
    # tuning phrases (WP6 fix): only the characters of the phrases annotations.TUNING_PHRASES decodes
    "tune": {**{c: c for c in "TunedowstpHhalfEig12"}, "slash": "/", "b": ("b", "♭")},
}

# Groups drawn from their own fonts instead of FONTS (music symbols exist only in Segoe UI Symbol on Windows).
GROUP_FONTS: dict[str, dict[str, tuple[str, ...]]] = {
    "rest": {"Segoe UI Symbol": ("seguisym.ttf",)},
    "stroke": {"Segoe UI Symbol": ("seguisym.ttf",), "Arial": ("arial.ttf", "arialbd.ttf"),
               "Segoe UI": ("segoeui.ttf", "segoeuib.ttf")},
    "tune": {"Times New Roman": ("times.ttf", "timesbd.ttf"), "Georgia": ("georgia.ttf",), "Arial": ("arial.ttf",),
             "Segoe UI": ("segoeui.ttf",), "Segoe UI Symbol": ("seguisym.ttf",)},
    "meter": {"Times New Roman": ("timesbd.ttf",), "Georgia": ("georgiab.ttf",), "Century": ("CENTURY.TTF",),
              "Bookman Old Style": ("BOOKOSB.TTF",), "Cambria": ("cambriab.ttf",), "Constantia": ("constanb.ttf",),
              "Palatino Linotype": ("palab.ttf",), "Garamond": ("GARABD.TTF",)},
}
# Extra families for a group on top of FONTS: symbols (♯ ♭ ♩) exist in few text fonts.
GROUP_EXTRA_FONTS: dict[str, dict[str, tuple[str, ...]]] = {
    "chord": {"Segoe UI Symbol": ("seguisym.ttf",)},
    "meta": {"Segoe UI Symbol": ("seguisym.ttf",)},
}
MISSING_PROBE = "\U0010FFFD"     # a code point no font has: its render is the font's 'missing glyph' box

# Families not rendered for a group: TAB fret digits are upright in every video (survey §8), and an italic '1'
# is a slash, which is itself a fret-group reject label.
GROUP_SKIP: dict[str, set[str]] = {"fret": {"Arial Italic", "Times Italic"}}

CAP_HEIGHTS = (14, 18, 24, 31)      # px, the range of the Phase 1 videos (survey §8: 14-31 px)
THRESHOLDS = (64, 128, 192)         # grey level cut of the anti-aliased render: heavy, normal, thin stroke

# Plain strokes as reject label 'other' (QA WP3 B2): barline/stem pieces between two string lines and staff-line
# segments. Secondary guard only (defence in depth): WP4's geometric pre-filter (§4.3) is the mechanism that keeps
# line fragments away from match(); do not rely on these references for that. Width up to 0.12 x height; real '1's in the videos are >= 0.18 x height (QA: >= 0.17 s at 0.82-0.94 s).
SHAPES_SOURCE = "shapes"
STROKE_MAX_RATIO = 0.12
SHAPES_GROUPS = {"fret"}
VERTICAL_SHAPES_GROUPS = {"chord"}   # only the upright bars as 'other' (stems); flat ones are the minus sign


def _font(spec: str, size: int) -> ImageFont.FreeTypeFont:
    spec, _, instance = spec.partition("@")
    name, _, index = spec.partition("#")
    font = ImageFont.truetype(str(FONT_DIR / name), size, index=int(index or 0))
    if instance:
        font.set_variation_by_name(instance)
    return font


def _size_for_cap(spec: str, cap: int) -> int:
    """Font size whose digit '0' is `cap` px tall."""
    probe = 100
    _, top, _, bottom = _font(spec, probe).getbbox("0")
    return max(4, round(probe * cap / (bottom - top)))


def render(text: str, font: ImageFont.FreeTypeFont) -> np.ndarray:
    """Anti-aliased grey render (uint8, 255 = ink) with a margin around the glyph."""
    left, top, right, bottom = font.getbbox(text)
    pad = 4
    img = Image.new("L", (right - left + 2 * pad, bottom - top + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad - left, pad - top), text, fill=255, font=font)
    return np.asarray(img)


def tight(binary: np.ndarray) -> np.ndarray | None:
    ys, xs = np.nonzero(binary)
    if ys.size == 0:
        return None
    return binary[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.uint8)


def strokes() -> list[np.ndarray]:
    """Vertical bars of 1 px up to STROKE_MAX_RATIO x height at every cap height, and the same bars lying flat."""
    out = []
    for cap in CAP_HEIGHTS:
        for w in range(1, max(1, int(STROKE_MAX_RATIO * cap)) + 1):
            bar = np.ones((cap, w), np.uint8)
            out += [bar, bar.T.copy()]
    return out


def crops(group: str) -> list[tuple[str, str, np.ndarray]]:
    """All synthetic crops of a group as (label, family, binary crop with 1 = ink), plus stroke shapes
    (label 'other', family SHAPES_SOURCE) for the groups in SHAPES_GROUPS.

    Raises:
        FileNotFoundError: A listed font file is missing on this PC (the reference set would silently differ).
    """
    families = GROUP_FONTS.get(group) or {**{f: specs for f, specs in FONTS.items()
                                             if f not in GROUP_SKIP.get(group, set())},
                                          **GROUP_EXTRA_FONTS.get(group, {})}
    missing = [s for specs in families.values() for s in specs
               if not (FONT_DIR / s.partition("@")[0].partition("#")[0]).exists()]
    if missing:
        log.error("Font files missing in %s: %s", FONT_DIR, missing)
        raise FileNotFoundError(f"Font files missing, the reference set would differ: {missing}")
    shapes = strokes() if group in SHAPES_GROUPS else []
    shape_mat = np.stack([glyphs.normalize(s) for s in shapes]) if shapes else np.empty((0, 1))
    out = [("other", SHAPES_SOURCE, s) for s in shapes]
    if group in VERTICAL_SHAPES_GROUPS:
        out += [("other", SHAPES_SOURCE, s) for s in strokes() if s.shape[0] > s.shape[1]]
    degenerate: dict[str, int] = {}
    for family, specs in families.items():
        for spec in specs:
            for cap in CAP_HEIGHTS:
                font = _font(spec, _size_for_cap(spec, cap))
                missing = render(MISSING_PROBE, font)
                for label, texts in GROUP_TEXT[group].items():
                    for text in (texts,) if isinstance(texts, str) else texts:
                        grey = render(text, font)
                        if grey.shape == missing.shape and np.array_equal(grey, missing):
                            continue                # the face has no such glyph (it would draw its missing-glyph box)
                        for t in THRESHOLDS:
                            crop = tight(grey >= t)
                            if crop is None:
                                continue
                            # a thin face cut at a high threshold can lose parts and become a plain stroke ('T' without
                            # bar, or only its bar left at half height); such a render is no longer that label
                            stroke_like = bool(shapes) and float(np.max(shape_mat @ glyphs.normalize(crop)))                                 >= layout.CLUSTER_MIN
                            if group in SHAPES_GROUPS and (crop.shape[0] < 0.5 * cap or stroke_like):
                                degenerate[label] = degenerate.get(label, 0) + 1
                                continue
                            out.append((label, family, crop))
    log.info("Rendered %d '%s' crops from %d families; dropped renders that became plain strokes: %s",
             len(out), group, len({f for _, f, _ in out}), degenerate)
    return out


def montage(items: list[tuple[str, str, np.ndarray]], out_path: Path) -> None:
    """One row per (family, cap 24, normal threshold) sample for a visual check."""
    cell = 40
    rows: dict[str, list[np.ndarray]] = {}
    for label, family, crop in items:
        if crop.shape[0] not in range(23, 26):
            continue
        rows.setdefault(family, [])
        if len(rows[family]) < 3 * len(GROUP_TEXT["fret"]):
            rows[family].append(crop)
    width = max(len(v) for v in rows.values()) // 3
    sheet = np.zeros((len(rows) * cell, width * cell), np.uint8)
    for r, (family, cs) in enumerate(rows.items()):
        for c, crop in enumerate(cs[1::3]):
            h, w = crop.shape
            sheet[r * cell + 2:r * cell + 2 + min(h, cell - 4), c * cell + 2:c * cell + 2 + min(w, cell - 4)] = \
                crop[:cell - 4, :cell - 4] * 255
    ok, buf = cv2.imencode(".png", sheet)
    buf.tofile(str(out_path))
    log.info("Montage written: %s (%s)", out_path, " / ".join(rows))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    grp = sys.argv[1] if len(sys.argv) > 1 else "fret"
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("analysis/out/render_glyphs.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    montage(crops(grp), dest)
