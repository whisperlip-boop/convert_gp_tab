"""WP0: the Summer time output is frozen in tests/golden/; the harness detects any change."""
import copy
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT / "tools"))

import check_video  # noqa: E402
import score_json  # noqa: E402
from gp8tab import pipeline  # noqa: E402
from gp8tab.model import Bar, Beat, Note, Score  # noqa: E402

GOLDEN = ROOT / "tests" / "golden"


def test_diff_reports_changed_beat_and_counts() -> None:
    gold = score_json.load(GOLDEN / "summer_time.json")
    assert score_json.diff(gold, gold) == []
    changed = copy.deepcopy(gold)
    beat_no = next(i for i, b in enumerate(changed["bars"][2]) if b["notes"])
    changed["bars"][2][beat_no]["notes"][0][1] += 1
    assert score_json.diff(gold, changed)[0].startswith(f"3/{beat_no + 1}: expected ")
    changed["bars"].pop()
    assert any(d.startswith("bars: expected 130 bars got 129 bars") for d in score_json.diff(gold, changed))


def test_diff_is_capped_at_20() -> None:
    gold = score_json.load(GOLDEN / "summer_time.json")
    changed = copy.deepcopy(gold)
    for bar in changed["bars"]:
        bar[0]["value"] = 99
    assert len(score_json.diff(gold, changed)) == 20


def test_bars_off_meter() -> None:
    ok = Bar([Beat([Note(0, 0)], 2), Beat([], 4, dots=1), Beat([], 8)])      # 1/2 + 3/8 + 1/8
    short = Bar([Beat([Note(0, 0)], 2)])
    assert check_video.bars_off_meter(Score("t", 100, (4, 4), [ok, short, ok])) == [2]


def test_bars_off_meter_leaves_grace_beats_out() -> None:
    """ADR 0008: an on-beat grace takes no time: marlboro bar 3's 16th / grace 32nd / 16th still fills the bar."""
    full = Bar([Beat([Note(4, 0)], 2), Beat([Note(4, 0)], 4), Beat([Note(4, 0)], 16),
                Beat([Note(4, 1)], 32, grace=True), Beat([Note(4, 0)], 16), Beat([Note(3, 0)], 8)])
    assert check_video.bars_off_meter(Score("t", 100, (4, 4), [full])) == []


def test_summer_matches_golden(scan_result, caplog) -> None:
    """Golden identical; no WARNING repeats (F-73a); the conversion releases every page's arrays (Gate 3 M3) - run on
    page copies, the session scan is shared."""
    shared, _ = scan_result
    scan = copy.copy(shared)
    scan.pages = [copy.copy(p) for p in shared.pages]
    scan.screens = [copy.copy(s) for s in shared.screens]
    with caplog.at_level(logging.WARNING, logger="gp8tab"):
        score = pipeline.score_from_scan("Summer time", scan, lambda f, m: None, keep_pages=False)
    assert all(p.image is None and p.ink is None and p.late_image is None for p in scan.pages)
    assert all(p.image is not None for p in shared.pages)
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(said) == len(set(said)), "a WARNING (category, location, message) repeats"     # qa-glyph F-73a
    assert score_json.diff(score_json.load(GOLDEN / "summer_time.json"), score_json.score_to_dict(score)) == []
    assert check_video.bars_off_meter(score) == []
    assert check_video.pages_dict(scan) == score_json.load(GOLDEN / "summer_time_pages.json")
    assert len(score.bars) == 130


def test_bars_off_meter_unknown_dots() -> None:
    odd = Bar([Beat([], 4, dots=3), Beat([], 2), Beat([], 4)])
    assert check_video.bars_off_meter(Score("t", 100, (4, 4), [odd])) == [1]


def test_main_exits_nonzero_on_golden_mismatch(tmp_path, monkeypatch, capsys) -> None:
    score = Score("t", 100, (4, 4), [Bar([Beat([Note(0, 3)], 1)])])
    s = pipeline.Setting
    result = pipeline.ConversionResult(Path(), Path(), s(100, "page timing"), s(0, "default"), s((4, 4), "default"),
                                       0, 1, 1, 0, {}, 0, 0, 0, 0, 0, 0, [], [], SimpleNamespace(pages=[]))
    monkeypatch.setattr(pipeline, "build_score", lambda v, p, options=None, raw_out=None: (score, result))
    golden = score_json.score_to_dict(score)
    path = tmp_path / "g.json"
    score_json.save(golden, path)
    assert check_video.main(["x.mp4", "--golden", str(path)]) == 0
    assert "golden: identical (1 bars)" in capsys.readouterr().out
    golden["bars"][0][0]["notes"][0][1] = 4
    score_json.save(golden, path)
    assert check_video.main(["x.mp4", "--golden", str(path)]) == 1
    assert "1/1: expected" in capsys.readouterr().out


def test_dump_flags_uncertain_chords_and_old_goldens_still_compare() -> None:
    """chord_uncertain is dumped only when set; a golden without the key compares with a score that has it (the key
    is not written to the gp file), and a golden with it still catches its loss."""
    score = Score("t", 120, (4, 4), [Bar([Beat([Note(1, 3)], 1, chord="Dm", chord_uncertain=True)])])
    got = score_json.score_to_dict(score)
    assert got["bars"][0][0]["chord_uncertain"] is True
    old = copy.deepcopy(got)
    del old["bars"][0][0]["chord_uncertain"]
    assert score_json.diff(old, got) == []
    assert score_json.diff(got, score_json.score_to_dict(Score("t", 120, (4, 4), [Bar([Beat([Note(1, 3)], 1,
                                                                                            chord="Dm")])]))) != []
