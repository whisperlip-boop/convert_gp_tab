"""Score <-> JSON for the golden regression (docs/architecture.md §8.1).

Only the musical keys are dumped and compared: tempo, time_sig and, per bar, the beats
(value, dots, chord, stroke, notes [string, fret, dead, tie_origin, tie_dest]); chord_uncertain only when set (it is not
written to the gp file). Keys the expected beat lacks are ignored.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gp8tab.model import Score  # noqa: E402  (after the sys.path tweak so the tool runs from any cwd)

MAX_DIFFS = 20


def score_to_dict(score: Score) -> dict:
    """The comparable content of `score`."""
    return {
        "tempo": score.tempo_bpm,
        "time_sig": list(score.time_sig),
        "bars": [[_beat(b) for b in bar.beats] for bar in score.bars],
    }


def _beat(b) -> dict:
    out = {"value": b.value, "dots": b.dots, "chord": b.chord, "stroke": b.stroke,
           "notes": [[n.string, n.fret, n.dead, n.tie_origin, n.tie_dest] for n in b.notes]}
    if b.chord_uncertain:
        out["chord_uncertain"] = True
    return out


def save(data: object, path: Path) -> None:
    """Write `data` as UTF-8 JSON."""
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def diff(expected: dict, got: dict) -> list[str]:
    """Up to MAX_DIFFS differences as `bar/beat: expected ... got ...` (1-based); empty = identical."""
    out: list[str] = []

    def add(where: str, exp: object, act: object) -> bool:
        out.append(f"{where}: expected {exp} got {act}")
        return len(out) >= MAX_DIFFS

    for key in ("tempo", "time_sig"):
        if expected[key] != got[key] and add(key, expected[key], got[key]):
            return out
    exp_bars, got_bars = expected["bars"], got["bars"]
    if len(exp_bars) != len(got_bars) and add("bars", f"{len(exp_bars)} bars", f"{len(got_bars)} bars"):
        return out
    for bar_no, (eb, gb) in enumerate(zip(exp_bars, got_bars), 1):
        if len(eb) != len(gb) and add(f"{bar_no}", f"{len(eb)} beats", f"{len(gb)} beats"):
            return out
        for beat_no, (e, g) in enumerate(zip(eb, gb), 1):
            g = {k: g.get(k) for k in e}
            if e != g and add(f"{bar_no}/{beat_no}", e, g):
                return out
    return out
