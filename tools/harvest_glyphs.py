"""Developer tool (not imported by the app): harvest glyph templates from a TAB video.

1. python tools/harvest_glyphs.py extract <video> <workdir>
   Scans the video, cuts every fret-glyph candidate, clusters near-identical crops and writes
   <workdir>/fret/cNNN/*.png plus <workdir>/fret_montage.png (one representative per cluster), for labelling.
2. python tools/harvest_glyphs.py import <video> <labels.csv> [<labels.csv> ...]   (fret group)
   Copies hand-labelled crops (CSV columns file,label; PNGs next to the CSV, nonzero = ink) into
   tools/glyph_sources/<video>/<group>/<label folder>/, the real-crop source of tools/build_glyphs.py.
   Labels 'nonglyph', 'text_*' and 'timesig_*' are skipped: line fragments are rejected by the recognizer's geometric
   pre-filter (architecture §4.3), not by references, and QA's non-glyph set also holds TAB clef letters.
   Near-identical crops of one label (the same glyph on repeated pages) are stored once. Crops named in
   tools/glyph_sources/EXCLUDE.txt (<video>/<stored file name>; held-out pages) are never imported.
Chord, stroke, meta and meter crops are harvested with tools/harvest_text.py (WP6); the old Summer-only chord/stroke
PNG templates and their apply/check commands are gone (WP7 7.2).
"""
import csv
import logging
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gp8tab import glyphs, recognize, video  # noqa: E402

SOURCES_DIR = Path(__file__).resolve().parent / "glyph_sources"
IMPORT_SKIP = ("nonglyph", "text_", "timesig_")
CLUSTER_MIN = 0.95      # crops this similar are the same glyph
DISTINCT_MAX = 0.995    # crops more similar than this are not stored twice

log = logging.getLogger("harvest")


def extract(video_path: Path, workdir: Path) -> None:
    """Fret crops of any video (generic reader, every candidate that passed the pre-filter)."""
    scan = video.scan(video_path, lambda f, m: None, video.probe(video_path))
    crops: dict[str, list[tuple[str, np.ndarray]]] = {"fret": []}
    for page in scan.pages:
        for k, sy in enumerate(page.systems):
            for g in recognize.read_system(page.ink, sy, page.index, k, page.t0).glyphs:
                crops["fret"].append((f"p{page.index:02d}_x{g.x}_l{g.line}", g.crop))

    for group, items in crops.items():
        reps: list[np.ndarray] = []
        members: list[list[tuple[str, np.ndarray]]] = []
        for name, crop in items:
            v = glyphs.normalize(crop)
            sims = [float(r @ v) for r in reps]
            if sims and max(sims) >= CLUSTER_MIN:
                members[int(np.argmax(sims))].append((name, crop))
            else:
                reps.append(v)
                members.append([(name, crop)])
        gdir = workdir / group
        shutil.rmtree(gdir, ignore_errors=True)
        tiles = []
        for k, mem in enumerate(members):
            cdir = gdir / f"c{k:03d}"
            cdir.mkdir(parents=True)
            for name, crop in mem:
                cv2.imwrite(str(cdir / f"{name}.png"), crop * 255)
            tiles.append((f"c{k:03d} n={len(mem)}", mem[0][1]))
        cv2.imwrite(str(workdir / f"{group}_montage.png"), _montage(tiles))
        log.info("%s: %d crops, %d clusters", group, len(items), len(members))


def _montage(tiles: list[tuple[str, np.ndarray]]) -> np.ndarray:
    cell_w, cell_h, cols = 130, 110, 10
    rows = (len(tiles) + cols - 1) // cols
    out = np.zeros((rows * cell_h, cols * cell_w), np.uint8)
    for i, (text, crop) in enumerate(tiles):
        r, c = divmod(i, cols)
        scale = min(2.0, 70 / max(crop.shape))
        img = cv2.resize(crop * 255, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        y, x = r * cell_h + 22, c * cell_w + 5
        out[y:y + img.shape[0], x:x + img.shape[1]] = img
        cv2.putText(out, text, (c * cell_w + 2, r * cell_h + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 200, 1)
    return out


def excluded(sources: Path) -> set[str]:
    """Names '<video>/<stored file name>' listed in <sources>/EXCLUDE.txt ('#' starts a comment)."""
    path = sources / "EXCLUDE.txt"
    if not path.exists():
        return set()
    lines = (line.split("#", 1)[0].strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line}


def import_labels(csv_paths: list[Path], video_key: str, group: str = "fret") -> dict[str, int]:
    """Copy labelled crops into SOURCES_DIR/<video_key>/<group>/<label folder>/, except excluded ones.

    Returns:
        Number of crops stored per label.
    """
    dest_root = SOURCES_DIR / video_key / group
    skip = excluded(SOURCES_DIR)
    kept: dict[str, list[np.ndarray]] = {}
    for folder in dest_root.glob("*"):
        label = glyphs.label_from_folder(folder.name)
        kept[label] = [glyphs.normalize(glyphs.read_png(p)) for p in folder.glob("*.png")]
    stored: dict[str, int] = {}
    for csv_path in csv_paths:
        with open(csv_path, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            label = row["label"]
            if label.startswith(IMPORT_SKIP):
                continue
            src = csv_path.parent / row["file"]
            name = f"{csv_path.stem}_{src.name}"
            if f"{video_key}/{name}" in skip:
                log.info("%s/%s excluded (EXCLUDE.txt)", video_key, name)
                continue
            v = glyphs.normalize(glyphs.read_png(src))
            same = kept.setdefault(label, [])
            if same and float(np.max(np.stack(same) @ v)) > DISTINCT_MAX:
                continue
            dest = dest_root / glyphs.folder_from_label(label)
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dest / name)
            same.append(v)
            stored[label] = stored.get(label, 0) + 1
        log.info("%s: %d rows read", csv_path, len(rows))
    log.info("%s/%s: stored %s", video_key, group, dict(sorted(stored.items())))
    return stored


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cmd = sys.argv[1]
    if cmd == "extract":
        extract(Path(sys.argv[2]), Path(sys.argv[3]))
    elif cmd == "import":
        import_labels([Path(a) for a in sys.argv[3:]], sys.argv[2])
