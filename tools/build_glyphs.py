"""Developer tool (not imported by the app): build gp8tab/resources/glyphs/<group>.npz and check it.

Sources (ADR 0002 §1):
- synthetic renders of tools/render_glyphs.py (Pillow, local Windows fonts), source = font family;
- labelled real crops tools/glyph_sources/<video>/<group>/<label folder>/*.png, source = video (summer: the former
  PNG templates of the Summer-only engine).

    python tools/build_glyphs.py build [group]   writes the .npz, then runs the checks
    python tools/build_glyphs.py check [group]   leave-one-font-out and leave-one-video-out on the stored .npz

Checks (architecture §8 WP3, ADR 0002): every row of one source is matched against the references of all other
sources; 0 confident errors and 0 confident confusions between {5-9} and {0-4} pass.
"""
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gp8tab import glyphs  # noqa: E402

import render_glyphs  # noqa: E402

log = logging.getLogger("build_glyphs")

SOURCES_DIR = Path(__file__).resolve().parent / "glyph_sources"
DISTINCT_MAX = 0.995            # rows of one source and label more similar than this are stored once
HIGH, LOW = set("56789"), set("01234")
FONT_GATE_FAMILIES = 3          # leave-one-font-out is a gate only for groups rendered from this many families
TEXT_GROUPS = {"chord", "meta", "stroke", "meter", "tune"}     # ADR 0005: gated on whole chord names / readings (tests), not per font
FRET_LABELS = {*"0123456789", "X", "(", ")"}   # leave-one-video-out scores these (architecture §8 WP4: real fret crops)


def _png_crops(root: Path, source: str) -> list[tuple[str, str, np.ndarray]]:
    out = []
    for folder in sorted(p for p in root.glob("*") if p.is_dir()):
        label = glyphs.label_from_folder(folder.name)
        for png in sorted(folder.glob("*.png")):
            out.append((label, source, (glyphs.read_png(png) > 0).astype(np.uint8)))
    return out


def harvested(group: str) -> list[tuple[str, str, np.ndarray]]:
    """Labelled real crops of all videos as (label, video, crop)."""
    out = []
    for vdir in sorted(p for p in SOURCES_DIR.glob("*") if p.is_dir()):
        out += _png_crops(vdir / group, vdir.name)
    log.info("Harvested '%s' crops: %d from %s", group, len(out), sorted({s for _, s, _ in out}))
    return out


def dedupe(items: list[tuple[str, str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalise and drop near-duplicates within one (label, source)."""
    keep: dict[tuple[str, str], list[np.ndarray]] = {}
    for label, source, crop in items:
        v = glyphs.normalize(crop)
        kept = keep.setdefault((label, source), [])
        if not kept or float(np.max(np.stack(kept) @ v)) <= DISTINCT_MAX:
            kept.append(v)
    labels, sources, vecs = [], [], []
    for (label, source), vs in keep.items():
        labels += [label] * len(vs)
        sources += [source] * len(vs)
        vecs += vs
    return np.array(labels), np.array(sources), np.stack(vecs).astype(np.float32)


def build(group: str) -> Path:
    labels, sources, vecs = dedupe(render_glyphs.crops(group) + harvested(group))
    videos = _videos(group)
    kinds = np.array(["video" if s in videos else "shape" if s == render_glyphs.SHAPES_SOURCE else "font"
                      for s in sources])
    path = glyphs.reference_path(group)
    np.savez_compressed(path, labels=labels, vectors=vecs.astype(np.float16), sources=sources, kinds=kinds)
    log.info("Wrote %s: %d references, %d labels, %d bytes", path, len(labels), len(set(labels)), path.stat().st_size)
    glyphs.references.cache_clear()
    return path


def _videos(group: str) -> set[str]:
    return {p.name for p in SOURCES_DIR.glob("*") if (p / group).is_dir()}


@dataclass
class Result:
    """Leave-one-source-out outcome over all sources of one kind."""
    n: int = 0
    correct: int = 0
    confident_errors: int = 0
    uncertain: int = 0
    high_low: int = 0               # confident confusions between {5-9} and {0-4}
    high_low_any: int = 0           # same, top-1 regardless of confidence
    lowest_correct: dict[str, float] = field(default_factory=dict)
    per_source: dict[str, list[int]] = field(default_factory=dict)    # source -> [n, correct, uncertain]
    confusion: dict[tuple[str, str], int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    def line(self, name: str) -> str:
        return (f"{name}: n={self.n} correct={self.correct / max(self.n, 1):.2%} confident_errors={self.confident_errors} "
                f"5-9<->0-4 confident={self.high_low} (top-1 {self.high_low_any}) "
                f"uncertain={self.uncertain / max(self.n, 1):.2%}")


def leave_one_out(group: str, kind: str, truths: set[str] | None = None) -> Result:
    """Match each source of `kind` ('font' or 'video') against the references of every other source.

    Only rows whose label is in `truths` are scored (all rows if None).
    """
    path = glyphs.reference_path(group)
    with np.load(path, allow_pickle=False) as z:
        labels, vecs, sources, kinds = z["labels"], z["vectors"].astype(np.float32), z["sources"], z["kinds"]
    res = Result()
    for src in sorted(set(sources[kinds == kind])):
        test = sources == src
        refs = glyphs.make_references(labels[~test], vecs[~test], sources[~test])
        known = set(refs.labels)
        for truth, m in zip(labels[test], glyphs.match_vectors(vecs[test], refs)):
            if truth not in known or (truths is not None and truth not in truths):
                continue
            res.n += 1
            stats = res.per_source.setdefault(str(src), [0, 0, 0])
            stats[0] += 1
            stats[1] += m.label == truth
            stats[2] += not m.confident
            if m.label == truth:
                res.correct += 1
                res.lowest_correct[src] = min(res.lowest_correct.get(src, 1.0), m.score)
            else:
                res.confusion[(truth, m.label)] = res.confusion.get((truth, m.label), 0) + 1
                hl = {truth, m.label} & HIGH and {truth, m.label} & LOW
                res.high_low_any += bool(hl)
                if m.confident:
                    res.confident_errors += 1
                    res.high_low += bool(hl)
                    res.errors.append(f"{src}: '{truth}' -> '{m.label}' {m.score:.3f} (runner '{m.runner_up}' "
                                      f"{m.runner_score:.3f})")
            res.uncertain += not m.confident
    return res


def font_families(group: str) -> int:
    """Font families a group is rendered from (render_glyphs: its own fonts, or FONTS minus the group's skips)."""
    own = render_glyphs.GROUP_FONTS.get(group)
    return len(own) if own else len(set(render_glyphs.FONTS) - render_glyphs.GROUP_SKIP.get(group, set()))


def check(group: str) -> bool:
    """Gates: leave-one-font-out (0 confident errors, >= 98 % correct) only for groups rendered from at least
    FONT_GATE_FAMILIES families; with fewer (rest: Segoe UI Symbol only) it is printed for information and the group
    is gated by leave-one-video-out on real crops (0 confident errors) alone."""
    ok = True
    families = font_families(group)
    for kind, name in (("font", "leave-one-font-out"), ("video", "leave-one-video-out (harvested videos only)")):
        res = leave_one_out(group, kind, FRET_LABELS if kind == "video" and group == "fret" else None)
        gated = kind == "video" or (families >= FONT_GATE_FAMILIES and group not in TEXT_GROUPS)
        print(res.line(f"{group} {name}") + ("" if gated else f"  [not gated: {families} font family]"))
        for e in res.errors[:30]:
            print("  CONFIDENT ERROR", e)
        if res.confusion:
            print("  top-1 confusions (truth->got: n):",
                  ", ".join(f"{t}->{g}: {n}" for (t, g), n in sorted(res.confusion.items(), key=lambda x: -x[1])))
        if kind == "video":
            print("  lowest correct score per video:", {str(k): round(v, 3) for k, v in res.lowest_correct.items()})
            for src, (n, ok_, unc) in sorted(res.per_source.items()):
                print(f"  {src}: n={n} correct={ok_ / n:.2%} uncertain={unc}/{n} ({unc / n:.2%})")
        if not gated:
            continue
        passed = res.confident_errors == 0 and res.high_low == 0 and (kind == "video" or res.correct >= 0.98 * res.n)
        print(f"  gate {name}: {'PASS' if passed else 'FAIL'}")
        ok &= passed
    print("GATES", "PASS" if ok else "FAIL",
          "(leave-one-video-out only)" if families < FONT_GATE_FAMILIES else "(font and video)")
    return ok


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cmd, grp = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "fret")
    if cmd == "build":
        build(grp)
    sys.exit(0 if check(grp) else 1)
