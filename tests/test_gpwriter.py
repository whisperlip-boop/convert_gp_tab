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
        Beat([Note(3, 2)], 16, stroke="up", slashed=True),
        Beat([Note(2, 2, ghost=True)], 8, dots=1),
        Beat([], 4),
        Beat([Note(s, 0, dead=True) for s in range(6)], 4, stroke="down"),
        Beat([Note(1, 2, tie_origin=True)], 8, chord="A"),
    ])
    bar2 = Bar([Beat([Note(1, 2, tie_dest=True)] + fsm7[1:], 1, chord="F#m7", stroke="down")])
    return Score("Test ]]>Title", 132, (4, 4), [bar1, bar2])


def gpif_bar_sixteenths(root: ET.Element) -> list[float]:
    """Sum of beat durations (in 16ths, grace beats left out) per MasterBar, resolving every id along the way."""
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
            if beat.findtext("GraceNotes"):
                continue                        # an on-beat grace takes no time of the bar (ADR 0008)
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
    # stroke is a PickStroke property (as in the user's GP8-corrected files), written before the pickup properties
    props = [p.get("name") for p in beats[0].find("Properties")]
    assert props == ["PickStroke", "PrimaryPickupVolume", "PrimaryPickupTone"]
    assert not root.findall(".//Property[@name='Brush']")
    # strum slash: an empty <Slashed /> right before Notes (user's GP8-corrected file); other beats have none
    assert [i for i, b in enumerate(beats) if b.find("Slashed") is not None] == [1]
    tags = [e.tag for e in beats[1]]
    assert tags.index("Slashed") + 1 == tags.index("Notes") and len(beats[1].find("Slashed")) == 0
    # ghost note: <AntiAccent>Normal</AntiAccent> as the note's first child (interstellar corrected file); one only
    ghosts = [n for n in root.find("Notes") if n.find("AntiAccent") is not None]
    assert len(ghosts) == 1 and ghosts[0][0].tag == "AntiAccent" and ghosts[0][0].text == "Normal"
    assert ghosts[0].findtext(".//Property[@name='String']/String") == "2"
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


def test_a_half_step_down_tuning_shifts_the_staff_and_every_note(tmp_path: Path) -> None:
    """WP6: as in the user's GP8-corrected chauchau file - staff Tuning pitches one semitone down, the tuning name,
    and each note's Midi / concert / transposed pitch one semitone down (sharp spelling)."""
    score = _score()
    score.tuning = -1
    text = _gpif(score, tmp_path)
    root = ET.fromstring(text)
    props = {p.get("name"): p for p in root.find("Tracks/Track/Staves/Staff/Properties")}
    assert props["Tuning"].findtext("Pitches") == "39 44 49 54 58 63"
    assert root.findtext("Tracks/Track/Staves/Staff/Properties/Name") == "Tune down 1/2 step"
    assert "<Property name=\"TuningFlat\">\n<Enable />\n</Property>" in text       # template flag kept
    low_e = root.find("Notes/Note")                                                  # bar 1 beat 1: string 0, fret 0
    assert low_e.findtext(".//Property[@name='Midi']/Number") == "39"
    assert [low_e.findtext(f".//Property[@name='{p}']/Pitch/{e}") for p in ("ConcertPitch", "TransposedPitch")
            for e in ("Step", "Accidental", "Octave")] == ["D", "#", "3", "D", "#", "4"]
    standard = _score()
    plain = ET.fromstring(_gpif(standard, tmp_path))
    assert ([n.findtext(".//Property[@name='Midi']/Number") for n in plain.find("Notes")] ==
            [str(int(n.findtext(".//Property[@name='Midi']/Number")) + 1) for n in root.find("Notes")])


def test_standard_tuning_output_is_unchanged_and_unknown_shifts_are_rejected(tmp_path: Path) -> None:
    plain = _gpif(_score(), tmp_path)
    zero = _score()
    zero.tuning = 0
    assert _gpif(zero, tmp_path) == plain
    assert "<Pitches>40 45 50 55 59 64</Pitches>" in plain and "<Name><![CDATA[Standard]]></Name>" in plain
    zero.tuning = -2                    # no GP8 encoding taken from a real file yet
    with pytest.raises(ValueError):
        _gpif(zero, tmp_path)


def test_a_strum_arrow_is_a_brush_with_the_xproperties_gp8_wrote(tmp_path: Path) -> None:
    """WP7: as in the user's GP8-corrected chauchau bar 120 - Brush Down in Properties before the pickup properties,
    the two XProperties after them; a pick stroke on the same beat stays a PickStroke; other beats have neither."""
    score = _score()
    score.bars[1].beats[0].brush = "down"
    score.bars[0].beats[1].brush = "up"
    root = ET.fromstring(_gpif(score, tmp_path))
    beats = list(root.find("Beats"))
    brushed = [b for b in beats if b.find("Properties/Property[@name='Brush']") is not None]
    assert len(brushed) == 2
    chord, slash = brushed[1], brushed[0]
    assert [p.get("name") for p in chord.find("Properties")] == ["Brush", "PickStroke", "PrimaryPickupVolume",
                                                                  "PrimaryPickupTone"]
    assert chord.findtext("Properties/Property[@name='Brush']/Direction") == "Down"
    assert slash.findtext("Properties/Property[@name='Brush']/Direction") == "Up"
    assert [e.tag for e in chord][-2:] == ["Properties", "XProperties"]
    assert [(x.get("id"), x[0].tag, x[0].text) for x in chord.find("XProperties")] == [
        ("687935489", "Int", "119"), ("687935490", "Float", "1")]
    assert sum(b.find("XProperties") is not None for b in beats) == 2


def test_a_fermata_is_written_on_its_masterbar_at_the_beats_offset(tmp_path: Path) -> None:
    """WP8: as in the user's GP8-corrected chauchau bar 120 (Fermatas between Time and Bars, Type Medium, Length
    0.5, Offset 0/1 on the first beat); a later beat's offset is its start in quarter notes (cr-final M1: the
    user's "I see the light" bar 36 has 1/1 3/2 2/1 3/1 on its beats 3-6)."""
    score = _score()
    score.bars[1].beats[0].fermata = True
    score.bars[0].beats[2].fermata = True        # after an eighth and a 16th: 3/4 of a quarter
    root = ET.fromstring(_gpif(score, tmp_path))
    first, second = list(root.find("MasterBars"))
    assert [e.tag for e in second] == ["Key", "Time", "Fermatas", "Bars"]
    assert [(f.findtext("Type"), f.findtext("Offset"), f.findtext("Length")) for f in second.find("Fermatas")] == [
        ("Medium", "0/1", "0.5")]
    assert [f.findtext("Offset") for f in first.find("Fermatas")] == ["3/4"]
    assert root.find("MasterBars/MasterBar/Fermatas") is not None
    plain = ET.fromstring(_gpif(_score(), tmp_path))
    assert plain.find(".//Fermatas") is None


def test_a_hairpin_is_written_on_each_beat_before_its_notes(tmp_path: Path) -> None:
    """WP8: as in the user's GP8-corrected chauchau bar 16 - <Hairpin>Crescendo</Hairpin> right after the stem
    orientations (before Chord and Notes; the order next to Chord is not confirmed by any sample), on a rest too."""
    score = _score()
    for beat in score.bars[0].beats:
        beat.hairpin = "Crescendo"
    root = ET.fromstring(_gpif(score, tmp_path))
    beats = list(root.find("Beats"))
    assert [b.findtext("Hairpin") for b in beats] == ["Crescendo"] * 6 + [None]
    for b in beats[:6]:
        tags = [e.tag for e in b]
        assert tags.index("Hairpin") == tags.index("ConcertPitchStemOrientation") + 1


def test_a_pull_off_is_written_as_hopo_properties_between_fret_and_midi(tmp_path: Path) -> None:
    """WP8: as in the user's GP8-corrected chauchau bars 80/84 - HopoOrigin / HopoDestination (<Enable />) between
    the Fret and Midi properties."""
    score = _score()
    score.bars[0].beats[1].notes[0].hopo_origin = True
    score.bars[0].beats[2].notes[0].hopo_dest = True
    root = ET.fromstring(_gpif(score, tmp_path))
    flagged = [[p.get("name") for p in n.find("Properties")] for n in root.find("Notes")
               if n.find(".//Property[@name='HopoOrigin']") is not None
               or n.find(".//Property[@name='HopoDestination']") is not None]
    assert flagged == [["ConcertPitch", "Fret", "HopoOrigin", "Midi", "String", "TransposedPitch"],
                       ["ConcertPitch", "Fret", "HopoDestination", "Midi", "String", "TransposedPitch"]]
    assert len(root.find(".//Property[@name='HopoOrigin']/Enable")) == 0


def test_a_slide_is_written_as_slide_flags_before_string(tmp_path: Path) -> None:
    """WP8: as in the user's GP8-corrected chauchau file - <Property name="Slide"><Flags>16</Flags></Property>
    between Midi (Muted) and String."""
    score = _score()
    score.bars[0].beats[1].notes[0].slide = 16
    root = ET.fromstring(_gpif(score, tmp_path))
    slid = [n for n in root.find("Notes") if n.find(".//Property[@name='Slide']") is not None]
    assert len(slid) == 1 and slid[0].findtext(".//Property[@name='Slide']/Flags") == "16"
    assert [p.get("name") for p in slid[0].find("Properties")] == ["ConcertPitch", "Fret", "Midi", "Slide", "String",
                                                                  "TransposedPitch"]


def _grace_bar() -> Bar:
    """marlboro bar 3 beat 4 (ADR 0008): 0 [HopoOrigin] -> grace 1 [Dest+Origin] -> 0 [HopoDestination], then an 8th."""
    return Bar([Beat([Note(4, 0)], 4), Beat([Note(4, 0)], 4), Beat([Note(4, 0)], 4),
                Beat([Note(4, 0, hopo_origin=True)], 16),
                Beat([Note(4, 1, hopo_origin=True, hopo_dest=True)], 32, grace=True),
                Beat([Note(4, 0, hopo_dest=True)], 16, fermata=True), Beat([Note(3, 0)], 8)])


def test_a_grace_beat_is_an_on_beat_32nd_before_dynamic(tmp_path: Path) -> None:
    """ADR 0008, as in the user's marlboro file bar 3: <GraceNotes>OnBeat</GraceNotes> first in the Beat, a 32nd
    Rhythm, the note's HopoDestination before HopoOrigin; other beats carry no GraceNotes."""
    root = ET.fromstring(_gpif(Score("g", 100, (4, 4), [_grace_bar()]), tmp_path))
    beats = list(root.find("Beats"))
    assert [b.findtext("GraceNotes") for b in beats] == [None] * 4 + ["OnBeat"] + [None] * 2
    assert gpif_bar_sixteenths(root) == [16]
    assert [e.tag for e in beats[4]][:3] == ["GraceNotes", "Dynamic", "Rhythm"]
    rhythms = {r.get("id"): r.findtext("NoteValue") for r in root.find("Rhythms")}
    assert rhythms[beats[4].find("Rhythm").get("ref")] == "32nd"
    note = root.find(f"Notes/Note[@id='{beats[4].findtext('Notes')}']")
    assert note.findtext(".//Property[@name='Fret']/Fret") == "1"
    assert [p.get("name") for p in note.find("Properties")] == ["ConcertPitch", "Fret", "HopoDestination",
                                                               "HopoOrigin", "Midi", "String", "TransposedPitch"]


def test_a_grace_beat_adds_nothing_to_a_later_fermatas_offset(tmp_path: Path) -> None:
    """ADR 0008: the grace takes no time, so the beat after it starts 3 quarters + a 16th into the bar (13/4)."""
    root = ET.fromstring(_gpif(Score("g", 100, (4, 4), [_grace_bar()]), tmp_path))
    assert [f.findtext("Offset") for f in root.find("MasterBars/MasterBar/Fermatas")] == ["13/4"]


def test_capo_out_of_range_rejected(tmp_path: Path) -> None:
    score = _score()
    score.capo = -1
    with pytest.raises(ValueError):
        _gpif(score, tmp_path)
