"""Glyph references: legacy PNG templates (until WP4) and the WP3 multi-font reference set with match/consensus.

WP3 gate (architecture §8, ADR 0002): leave-one-font-out on the synthetic fret set gives 0 confident errors,
0 confident {5-9}<->{0-4} confusions and top-1 >= 98 %.
WP4 gate: leave-one-video-out on the harvested real fret crops of the 5 Phase 1 videos (tools/glyph_sources/<video>/fret,
legacy Summer PNGs) gives 0 confident errors, 0 confident {5-9}<->{0-4} confusions, and no correct crop below MATCH_FLOOR.

Known limitation: italic faces are not rendered for the fret group (render_glyphs.GROUP_SKIP; still available to
other groups). With Arial Italic and Times Italic included, leave-one-font-out had 1 confident error:
Times Italic '1' -> 'slash' 0.849 (runner-up '7' 0.730). Italic fret digits are unsupported ('1' can read as slash).
"""
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gp8tab import glyphs, layout

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_glyphs  # noqa: E402
import harvest_glyphs  # noqa: E402
import render_glyphs  # noqa: E402

REQUIRED = {
    "fret": {"0", "1", "2", "3", "4", "X", "(", ")"},
    "chord": {"A", "B", "D", "E", "F", "G", "#", "m", "M", "7", "d", "i"},
    "stroke": {"down", "up"},
}
FRET_LABELS = set("0123456789") | {"X", "(", ")", "T", "A", "B", "slash"}


def test_required_labels_present() -> None:
    for group, labels in REQUIRED.items():
        found = glyphs.references(group).labels
        assert labels <= set(found), group


# --- WP3: multi-font references ---------------------------------------------------------------------------

def test_fret_references_every_label_in_every_font() -> None:
    refs = glyphs.references("fret")
    assert FRET_LABELS <= set(refs.labels)
    with np.load(glyphs.reference_path("fret"), allow_pickle=False) as z:
        labels, sources, kinds = z["labels"], z["sources"], z["kinds"]
    fonts = set(sources[kinds == "font"])
    assert len(fonts) >= 20
    assert fonts == set(render_glyphs.FONTS) - render_glyphs.GROUP_SKIP["fret"]
    for font in fonts:
        assert FRET_LABELS <= set(labels[sources == font]), font
    assert np.allclose(np.linalg.norm(refs.vectors, axis=1), 1.0, atol=1e-2)


def test_missing_font_fails_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render_glyphs, "FONT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="arial.ttf"):
        render_glyphs.crops("fret")


def test_leave_one_font_out_gate() -> None:
    res = build_glyphs.leave_one_out("fret", "font")
    print(res.line("fret leave-one-font-out"))
    assert res.n > 0
    assert res.confident_errors == 0, res.errors
    assert res.high_low == 0
    assert res.correct >= 0.98 * res.n


def test_leave_one_video_out_gate() -> None:
    res = build_glyphs.leave_one_out("fret", "video", build_glyphs.FRET_LABELS)
    print(res.line("fret leave-one-video-out"), res.lowest_correct, res.per_source)
    # the 5 Phase 1 videos and marlboro (Phase 2, P2-1: crops at working scale)
    assert set(res.per_source) == {"summer", "interstellar", "mishiranu", "dream", "chauchau", "marlboro"}
    assert res.confident_errors == 0, res.errors
    assert res.high_low == 0
    assert min(res.lowest_correct.values()) >= layout.MATCH_FLOOR


def test_match_reads_legacy_summer_templates() -> None:
    folder = ROOT / "tools" / "glyph_sources" / "summer" / "fret" / "3"
    png = sorted(folder.glob("*.png"))[0]
    m = glyphs.match(glyphs.read_png(png), "fret")
    assert m.label == "3" and m.confident and m.readable


def test_match_states() -> None:
    assert glyphs.Match("5", 0.80, "6", 0.72).confident
    assert not glyphs.Match("5", 0.79, "6", 0.50).confident          # below MATCH_MIN
    assert not glyphs.Match("5", 0.95, "6", 0.88).confident          # margin 0.07
    uncertain = glyphs.Match("5", 0.60, "6", 0.58)
    assert not uncertain.confident and uncertain.readable
    assert not glyphs.Match("5", 0.54, "6", 0.30).readable          # below MATCH_FLOOR -> dropped


def _digit(label: str) -> np.ndarray:
    folder = ROOT / "tools" / "glyph_sources" / "summer" / "fret" / label
    return (glyphs.read_png(sorted(folder.glob("*.png"))[0]) > 0).astype(np.uint8)


def test_consensus_outvotes_a_misreading(caplog: pytest.LogCaptureFixture) -> None:
    two, zero = _digit("2"), _digit("0")
    crops = [two, two.copy(), two.copy(), zero]
    first = [glyphs.match(c, "fret") for c in crops]
    # a rare misreading inside the '2' cluster
    first[1] = glyphs.Match("7", 0.70, "2", 0.69)
    with caplog.at_level(logging.INFO, logger="gp8tab.glyphs"):
        out = glyphs.consensus(crops, first, "fret")
    assert [m.label for m in out] == ["2", "2", "2", "0"]
    assert out[0].cluster == out[1].cluster == out[2].cluster != out[3].cluster
    assert all(m.confident for m in out)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_consensus_uncertain_cluster_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    blob = np.ones((20, 14), np.uint8)          # a solid block resembles no reference well
    crops = [blob, blob.copy()]
    first = [glyphs.match(c, "fret") for c in crops]
    with caplog.at_level(logging.INFO, logger="gp8tab.glyphs"):
        out = glyphs.consensus(crops, first, "fret")
    assert not out[0].confident and out[0] == out[1]
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "[0, 1]" in warnings[0].getMessage()


def test_empty_crop_is_unreadable() -> None:
    for crop in (np.zeros((0, 0), np.uint8), np.zeros((0, 5), np.uint8), np.zeros((12, 8), np.uint8)):
        m = glyphs.match(crop, "fret")
        assert not m.readable and not m.confident


@pytest.mark.parametrize("shape", [(200, 2), (24, 1), (14, 1), (31, 3), (2, 200), (1, 24)])
def test_strokes_are_not_digits_or_letters(shape: tuple[int, int]) -> None:
    """Barline/stem pieces and staff-line segments (QA WP3 B2/B3) must not read as a confident '1' or 'T'."""
    m = glyphs.match(np.ones(shape, np.uint8), "fret")
    assert m.label == "other" or not m.confident, m


def test_consensus_warning_lists_locations(caplog: pytest.LogCaptureFixture) -> None:
    blob = np.ones((20, 14), np.uint8)
    crops = [blob, blob.copy()]
    first = [glyphs.match(c, "fret") for c in crops]
    with caplog.at_level(logging.WARNING, logger="gp8tab.glyphs"):
        glyphs.consensus(crops, first, "fret", ["page 1 @ 00:01.0, x=10", "page 2 @ 00:05.0, x=99"])
    (record,) = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert "page 1 @ 00:01.0, x=10; page 2 @ 00:05.0, x=99" in record.getMessage()
    with pytest.raises(ValueError):
        glyphs.consensus(crops, first, "fret", ["only one"])


def test_match_among_keeps_the_rival_as_runner_up() -> None:
    bar = np.zeros((24, 16), np.uint8)
    for i in range(24):                                     # a '/' stroke
        bar[i, max(0, 15 - (i * 16) // 24 - 1):16 - (i * 16) // 24] = 1
    free = glyphs.match(bar, "fret")
    digit = glyphs.match_among(bar, "fret", set("0123456789"))
    assert digit.label in set("0123456789")
    if free.label not in set("0123456789"):
        assert digit.runner_up == free.label and not digit.confident


def test_consensus_input_checks() -> None:
    assert glyphs.consensus([], [], "fret") == []
    with pytest.raises(ValueError):
        glyphs.consensus([_digit("2")], [], "fret")


def test_missing_references_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(layout, "GLYPH_DIR", tmp_path)
    glyphs.references.cache_clear()
    try:
        with pytest.raises(glyphs.TemplateError):
            glyphs.references("fret")
        np.savez(tmp_path / "fret.npz", labels=np.array(["0"]), vectors=np.zeros((1, 5), np.float16),
                 sources=np.array(["x"]))
        with pytest.raises(glyphs.TemplateError):
            glyphs.references("fret")
    finally:
        glyphs.references.cache_clear()


def test_app_does_not_import_pillow() -> None:
    code = "import sys, gp8tab.pipeline, gp8tab.glyphs; print('PIL' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_import_honours_the_exclusion_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A re-import cannot bring back crops listed in tools/glyph_sources/EXCLUDE.txt (held-out pages)."""
    qa = tmp_path / "qa"
    qa.mkdir()
    for name, label in (("0001.png", "2"), ("0002.png", "3")):
        src = ROOT / "tools" / "glyph_sources" / "summer" / "fret" / label
        (qa / name).write_bytes(sorted(src.glob("*.png"))[0].read_bytes())
    (qa / "labels.csv").write_text("file,label\n0001.png,2\n0002.png,3\n", encoding="utf-8")
    sources = tmp_path / "glyph_sources"
    sources.mkdir()
    (sources / "EXCLUDE.txt").write_text("# held out\nvid/labels_0002.png\n", encoding="utf-8")
    monkeypatch.setattr(harvest_glyphs, "SOURCES_DIR", sources)
    stored = harvest_glyphs.import_labels([qa / "labels.csv"], "vid")
    assert stored == {"2": 1}
    assert [p.name for p in (sources / "vid").rglob("*.png")] == ["labels_0001.png"]


def test_held_out_crops_are_not_in_the_sources() -> None:
    root = ROOT / "tools" / "glyph_sources"
    excluded = harvest_glyphs.excluded(root)
    assert len(excluded) >= 55
    present = {f"{p.relative_to(root).parts[0]}/{p.name}" for p in root.rglob("*.png")}
    assert not excluded & present


def test_label_scores_in_blocks_equal_the_single_product(monkeypatch) -> None:
    """Gate 3 M3: scoring is done in blocks of rows (the consensus' crops x references product was ~215 MB on summer).
    BLAS rounds a product differently for different row counts (even the single product differs row by row in the
    last bits), so the scores agree to float32 precision; the videos' scores stay byte-identical (gate runs)."""
    import numpy as np
    refs = glyphs.references("fret")
    rng = np.random.default_rng(0)
    vecs = rng.standard_normal((700, refs.vectors.shape[1])).astype(np.float32)
    whole = np.maximum.reduceat(vecs @ refs.vectors.T, refs.starts[:-1], axis=1)
    monkeypatch.setattr(glyphs.layout, "SCORE_BLOCK", 256)
    assert np.allclose(glyphs.label_scores(vecs, refs), whole, rtol=0, atol=1e-5)
