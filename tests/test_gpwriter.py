"""WP1: gpwriter writes a structurally valid .gp from a hand-built score."""
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest

from gp8tab import gpwriter
from gp8tab.model import Bar, Beat, Note, Score

SIXTEENTHS = {"Whole": 16, "Half": 8, "Quarter": 4, "Eighth": 2, "16th": 1, "32nd": 0.5}


def _score() -> Score:
    fsm7 = [Note(1, 2), Note(2, 2), Note(3, 2), Note(5, 2)]
    bar1 = Bar([
        Beat([Note(0, 0), Note(4, 0)], 8, stroke="down"),
        Beat([Note(3, 2)], 16, stroke="up"),
        Beat([Note(2, 2)], 8, dots=1),
        Beat([], 4),
        Beat([Note(s, 0, dead=True) for s in range(6)], 4, stroke="down"),
        Beat([Note(1, 2, tie_origin=True)], 8, chord="A"),
    ])
    bar2 = Bar([Beat([Note(1, 2, tie_dest=True)] + fsm7[1:], 1, chord="F#m7", stroke="down")])
    return Score("Test ]]>Title", 132, (4, 4), [bar1, bar2])


def gpif_bar_sixteenths(root: ET.Element) -> list[float]:
    """Sum of beat durations (in 16ths) per MasterBar, resolving every id along the way."""
    bars = {b.get("id"): b for b in root.find("Bars")}
    voices = {v.get("id"): v for v in root.find("Voices")}
    beats = {b.get("id"): b for b in root.find("Beats")}
    notes = {n.get("id") for n in root.find("Notes")}
    rhythms = {r.get("id"): r for r in root.find("Rhythms")}
    sums = []
    for mb in root.find("MasterBars"):
        voice_id = bars[mb.findtext("Bars")].findtext("Voices").split()[0]
        total = 0.0
        for beat_id in voices[voice_id].findtext("Beats").split():
            beat = beats[beat_id]
            for note_id in (beat.findtext("Notes") or "").split():
                assert note_id in notes
            rhythm = rhythms[beat.find("Rhythm").get("ref")]
            dur = SIXTEENTHS[rhythm.findtext("NoteValue")]
            dot = rhythm.find("AugmentationDot")
            if dot is not None:
                dur *= {1: 1.5, 2: 1.75}[int(dot.get("count"))]
            total += dur
        sums.append(total)
    return sums


def test_write_two_bar_score(tmp_path: Path) -> None:
    out = tmp_path / "t.gp"
    gpwriter.write(_score(), out)

    with zipfile.ZipFile(gpwriter.TEMPLATE) as t, zipfile.ZipFile(out) as z:
        assert [i.filename for i in z.infolist()] == [i.filename for i in t.infolist()]
        assert [i.compress_type for i in z.infolist()] == [i.compress_type for i in t.infolist()]
        for i in t.infolist():
            if i.filename != gpwriter.GPIF_NAME:
                assert z.read(i.filename) == t.read(i)
        gpif = z.read(gpwriter.GPIF_NAME).decode("utf-8")

    root = ET.fromstring(gpif)
    assert root.findtext("Score/Title") == "Test Title"
    assert root.findtext("Score/Artist") == ""
    tempo = [a for a in root.find("MasterTrack/Automations") if a.findtext("Type") == "Tempo"]
    assert tempo[0].findtext("Value") == "132 2"
    assert gpif_bar_sixteenths(root) == [16, 16]
    assert all(mb.findtext("Time") == "4/4" for mb in root.find("MasterBars"))

    items = root.find(".//Property[@name='DiagramCollection']/Items")
    names = {i.get("id"): i.get("name") for i in items}
    assert sorted(names.values()) == ["A", "F#m7"]
    chord_refs = [b.findtext("Chord") for b in root.find("Beats") if b.find("Chord") is not None]
    assert [names[c] for c in chord_refs] == ["A", "F#m7"]

    strokes = [d.text for d in root.iter("Direction")]
    assert strokes == ["Down", "Up", "Down", "Down"]
    assert len(root.findall(".//Property[@name='Muted']")) == 6
    ties = [(t.get("origin"), t.get("destination")) for t in root.iter("Tie")]
    assert ties == [("true", "false"), ("false", "true")]
    # first note is low E open: midi 40
    note0 = root.find("Notes/Note[@id='0']")
    assert note0.findtext(".//Property[@name='Midi']/Number") == "40"


def test_unwritable_output_raises_and_leaves_no_tmp(tmp_path: Path) -> None:
    out = tmp_path / "missing_dir" / "t.gp"
    with pytest.raises(OSError):
        gpwriter.write(_score(), out)
    assert not list(tmp_path.rglob("*.tmp"))


def test_any_failure_removes_tmp(tmp_path: Path, monkeypatch) -> None:
    def broken(score: Score, template: str) -> str:
        raise ValueError("template changed")
    monkeypatch.setattr(gpwriter, "build_gpif", broken)
    with pytest.raises(ValueError):
        gpwriter.write(_score(), tmp_path / "t.gp")
    assert not list(tmp_path.iterdir())


def test_gp8_forms_match_reference(tmp_path: Path) -> None:
    """Element names/order as in sample_data/reference.gp (made in GP8)."""
    out = tmp_path / "t.gp"
    gpwriter.write(_score(), out)
    with zipfile.ZipFile(out) as z:
        root = ET.fromstring(z.read(gpwriter.GPIF_NAME))
    beats = list(root.find("Beats"))
    # stroke is a Brush property, written before the pickup properties
    props = [p.get("name") for p in beats[0].find("Properties")]
    assert props == ["Brush", "PrimaryPickupVolume", "PrimaryPickupTone"]
    assert not root.findall(".//Property[@name='PickStroke']")
    # chord ref: after the stem orientations, before Notes
    chord_beat = next(b for b in beats if b.find("Chord") is not None)
    tags = [e.tag for e in chord_beat]
    assert tags[:5] == ["Dynamic", "Rhythm", "TransposedPitchStemOrientation", "ConcertPitchStemOrientation", "Chord"]
    assert tags.index("Chord") < tags.index("Notes")
    # diagram item: Fret + Fingering (unplayed string = 4294967295) + hidden diagram
    item = root.find(".//Property[@name='DiagramCollection']/Items/Item[@name='A']")
    diagram = item.find("Diagram")
    assert diagram.get("barsStates") == "1 1 1 1 1"
    assert [(f.get("string"), f.get("fret")) for f in diagram.findall("Fret")] == [("1", "2")]
    fingering = {p.get("string"): p.get("fret") for p in diagram.find("Fingering")}
    assert fingering == {"0": "4294967295", "1": "2", "2": "4294967295", "3": "4294967295",
                         "4": "4294967295", "5": "4294967295"}
    # dotted eighth
    assert root.find("Rhythms/Rhythm/AugmentationDot").get("count") == "1"
    # rest beat has no Notes element
    assert any(b.find("Notes") is None and b.find("Rhythm") is not None for b in beats)


def test_meter_per_bar_and_32nds(tmp_path: Path) -> None:
    """Lead (WP5b, WP8w pulled forward): every MasterBar carries its own bar's time signature, and a 32nd beat is
    written as a 32nd (no KeyError); each bar's beats sum to its own meter."""
    bars = [Bar([Beat([Note(0, 3)], 1)], (4, 4)),
            Bar([Beat([Note(0, 3)], 2, dots=1)], (3, 4)),
            Bar([Beat([Note(0, k % 5)], 16) for k in range(22)] + [Beat([Note(1, 1)], 32), Beat([Note(1, 2)], 32),
                                                                   Beat([Note(1, 3)], 16)], (12, 8))]
    out = tmp_path / "m.gp"
    gpwriter.write(Score("m", 100, (4, 4), bars), out)
    with zipfile.ZipFile(out) as z:
        root = ET.fromstring(z.read(gpwriter.GPIF_NAME).decode("utf-8"))
    assert [mb.findtext("Time") for mb in root.find("MasterBars")] == ["4/4", "3/4", "12/8"]
    assert gpif_bar_sixteenths(root) == [16, 12, 24]
    assert "32nd" in [r.findtext("NoteValue") for r in root.find("Rhythms")]


def _gpif(score: Score, tmp_path: Path) -> str:
    out = tmp_path / "capo.gp"
    gpwriter.write(score, out)
    with zipfile.ZipFile(out) as z:
        return z.read("Content/score.gpif").decode("utf-8")


def test_capo_written_as_staff_property(tmp_path: Path) -> None:
    score = _score()
    score.capo = 3
    root = ET.fromstring(_gpif(score, tmp_path))
    props = {p.get("name"): p for p in root.find("Tracks/Track/Staves/Staff/Properties")}
    assert props["CapoFret"].findtext("Fret") == "3"
    assert props["PartialCapoFret"].findtext("Fret") == "0"      # partial capo untouched
    assert len(root.findall(".//Property[@name='CapoFret']")) == 1


def test_capo_zero_output_is_unchanged(tmp_path: Path) -> None:
    plain = _gpif(_score(), tmp_path)                 # Score without a capo attribute set
    zero = _score()
    zero.capo = 0
    assert _gpif(zero, tmp_path) == plain
    assert '<Property name="CapoFret">\n<Fret>0</Fret>' in plain


def test_capo_out_of_range_rejected(tmp_path: Path) -> None:
    score = _score()
    score.capo = -1
    with pytest.raises(ValueError):
        _gpif(score, tmp_path)
