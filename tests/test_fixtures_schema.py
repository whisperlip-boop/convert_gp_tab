"""FX: ground-truth fixtures in tests/fixtures/ follow the schema-1 of docs/architecture.md §9."""
import json
import re
from pathlib import Path

import pytest

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
FILES = sorted(FIXTURE_DIR.glob("*.json"))
pytestmark = pytest.mark.skipif(not FIXTURE_DIR.is_dir(), reason="tests/fixtures is not in this checkout")
TOKEN = re.compile(r"^(-|X|\d{1,2}|\(\d{1,2}\))$")
KINDS = {"notes", "rest", "slash", "tie"}
STROKES = {"down", "up", None}
RHYTHM_SRC = {"tab_stems", "std_staff", None}
EVENT_KEYS = {"onset", "dur", "kind", "frets", "dots", "stroke", "rhythm_src"}
BAR_KEYS = {"bar_no", "meter", "chords", "events"}
PAGE_KEYS = {"t", "frame", "text", "bars", "uncertain"}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_five_fixtures_present() -> None:
    """The five Phase 1 fixtures, plus marlboro's (Phase 2, tape video: qa-glyph's P2-5 ground truth)."""
    assert [f.stem for f in FILES] == ["chauchau", "dream", "interstellar", "marlboro", "mishiranu", "summer"]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_fixture_schema(path: Path) -> None:
    data = load(path)
    assert data["schema"] == 1
    assert {"video", "fps", "pages"} <= data.keys() and data["pages"]
    for page in data["pages"]:
        assert PAGE_KEYS <= page.keys()
        assert isinstance(page["uncertain"], list) and isinstance(page["text"], dict)
        for bar in page["bars"]:
            assert BAR_KEYS <= bar.keys()
            assert bar["meter"] is None or len(bar["meter"]) == 2
            for name, onset in bar["chords"]:
                assert isinstance(name, str) and onset >= 0
            for ev in bar["events"]:
                assert EVENT_KEYS <= ev.keys(), ev
                assert ev["kind"] in KINDS and ev["stroke"] in STROKES and ev["rhythm_src"] in RHYTHM_SRC
                assert isinstance(ev["uncertain"], str) if "uncertain" in ev else True


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_fixture_tokens(path: Path) -> None:
    problems = []
    for page in load(path)["pages"]:
        for bar in page["bars"]:
            for ev in bar["events"]:
                frets = ev["frets"]
                if len(frets) != 6 or not all(TOKEN.match(t) for t in frets):
                    problems.append(f"t={page['t']} bar {bar['bar_no']}: bad frets {frets}")
                if ev["kind"] != "notes" and ev["kind"] != "slash" and set(frets) != {"-"}:
                    problems.append(f"t={page['t']} bar {bar['bar_no']}: {ev['kind']} with frets {frets}")
    assert not problems, problems[:10]


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_fixture_bar_sums(path: Path) -> None:
    """Every bar whose rhythm is fully known (and not marked uncertain) ends exactly at its meter."""
    problems = []
    for page in load(path)["pages"]:
        for bar in page["bars"]:
            events = bar["events"]
            onsets = [e["onset"] for e in events]
            if ("uncertain" in bar or not bar["meter"] or not events or None in onsets
                    or any(e["dur"] is None or "uncertain" in e for e in events)):
                continue
            where = f"t={page['t']} bar {bar['bar_no']}"
            need = bar["meter"][0] * 16 / bar["meter"][1]
            end = max(o + e["dur"] for o, e in zip(onsets, events))
            gaps = [(a["onset"] + a["dur"], c["onset"]) for a, c in zip(events, events[1:])
                    if abs(a["onset"] + a["dur"] - c["onset"]) > 1e-9]
            if abs(end - need) > 1e-9 or gaps or onsets != sorted(onsets):
                problems.append(f"{where}: end {end} != {need} or gaps/overlaps {gaps}")
    assert not problems, problems[:10]
