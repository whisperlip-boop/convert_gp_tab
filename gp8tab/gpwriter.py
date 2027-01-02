"""Score -> Guitar Pro 8 (.gp) file.

The .gp file is a zip. Every member of resources/template.gp is copied byte-for-byte except
Content/score.gpif, which is the template gpif with title, tempo, chord diagrams and the
MasterBars..Rhythms block spliced in as text (keeps the template's CDATA/HTML intact).
"""
import logging
import os
import re
import zipfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

from .model import Bar, Beat, Note, Score
from .paths import resource

log = logging.getLogger(__name__)

TEMPLATE = resource("gp8tab", "resources", "template.gp")
GPIF_NAME = "Content/score.gpif"

OPEN_MIDI = (40, 45, 50, 55, 59, 64)  # standard tuning, GP string 0 = low E
TUNING_NAMES = {0: "Standard", -1: "Tune down 1/2 step"}    # uniform shift -> staff tuning name (as GP8 writes it)
STEPS = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NOT_PLAYED = 4294967295  # GP8 marks an unplayed string in a chord Fingering with this fret
MAX_FRET = 24  # the template staff has FretCount 24
NOTE_VALUE = {1: "Whole", 2: "Half", 4: "Quarter", 8: "Eighth", 16: "16th", 32: "32nd"}
DOT_LENGTH = {0: Fraction(1), 1: Fraction(3, 2), 2: Fraction(7, 4)}


def write(score: Score, out_path: Path) -> None:
    """Write `score` as a .gp file.

    Writes `<out>.tmp` first and renames it, so an existing output is untouched on failure.

    Args:
        score: The score to write.
        out_path: Destination .gp path.

    Raises:
        OSError: The template cannot be read or the output cannot be written.
    """
    out_path = Path(out_path)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        with zipfile.ZipFile(TEMPLATE) as zin, zipfile.ZipFile(tmp, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info)
                if info.filename == GPIF_NAME:
                    data = build_gpif(score, data.decode("utf-8")).encode("utf-8")
                else:
                    log.debug("Copied template member %s (%d bytes)", info.filename, len(data))
                zout.writestr(info, data, compress_type=info.compress_type)
        os.replace(tmp, out_path)
    except BaseException:
        tmp.unlink(missing_ok=True)     # never leave a half-written .tmp, whatever failed
        raise
    log.info("Wrote %s (%d bytes, %d bars)", out_path, out_path.stat().st_size, len(score.bars))


def build_gpif(score: Score, template: str) -> str:
    """Return the template gpif text with the score spliced in."""
    title = score.title.replace("]]>", "")
    text = _sub_once(r"<Title><!\[CDATA\[.*?\]\]></Title>",
                     lambda m: f"<Title><![CDATA[{title}]]></Title>", template)
    text = _sub_once(r"<Artist><!\[CDATA\[.*?\]\]></Artist>", lambda m: "<Artist><![CDATA[]]></Artist>", text)
    text = _sub_once(r"(<Type>Tempo</Type>.*?<Value>)[^<]*(</Value>)",
                     lambda m: f"{m[1]}{score.tempo_bpm:g} 2{m[2]}", text)

    text = _set_capo(score.capo, text)
    text = _set_tuning(score.tuning, text)

    chord_ids = _chord_ids(score)
    text = _emit_chord_diagrams(chord_ids, text)

    body = _body_xml(score, chord_ids)
    start = text.index("<MasterBars>")
    end = text.index("</Rhythms>") + len("</Rhythms>")
    return text[:start] + body + text[end:]


def _set_capo(capo: int, text: str) -> str:
    """Staff property CapoFret (form as in reference.gp / Empty.gp). Capo 0 leaves the template as is."""
    if not 0 <= capo <= MAX_FRET:
        raise ValueError(f"Capo {capo} is outside 0..{MAX_FRET}")
    if capo == 0:
        return text
    return _sub_once(r'(<Property name="CapoFret">\s*<Fret>)\d+(</Fret>)', lambda m: f"{m[1]}{capo}{m[2]}", text)


def _set_tuning(tuning: int, text: str) -> str:
    """Staff Tuning pitches and tuning name for a uniform shift (form as in the user's GP8-corrected chauchau file,
    "Tune down 1/2 step"); the notes' pitches shift with it (_note_xml). Standard leaves the template as is."""
    if tuning not in TUNING_NAMES:
        raise ValueError(f"Tuning shift {tuning} has no known GP8 encoding")
    if tuning == 0:
        return text
    pitches = " ".join(str(m + tuning) for m in OPEN_MIDI)
    text = _sub_once(r"(<Property name=\"Tuning\">\s*<Pitches>)[^<]*(</Pitches>)", lambda m: f"{m[1]}{pitches}{m[2]}",
                     text)
    return _sub_once(r"(<Property name=\"TuningFlat\">.*?</Property>\s*<Name><!\[CDATA\[)Standard(\]\]></Name>)",
                     lambda m: f"{m[1]}{TUNING_NAMES[tuning]}{m[2]}", text)


def _sub_once(pattern: str, repl: Callable[[re.Match], str], text: str) -> str:
    new, n = re.subn(pattern, repl, text, count=1, flags=re.S)
    if n != 1:
        raise ValueError(f"Template gpif does not contain {pattern!r}")
    return new


def _chord_ids(score: Score) -> dict[str, tuple[int, Beat]]:
    """Chord name -> (diagram item id, first beat carrying it); items de-duplicated by name."""
    ids: dict[str, tuple[int, Beat]] = {}
    for bar in score.bars:
        for beat in bar.beats:
            if beat.chord and beat.chord not in ids:
                ids[beat.chord] = (len(ids), beat)
    return ids


# --- Chord / dot / stroke forms. Structure taken from sample_data/reference.gp (made in GP8); the
# --- parts that could not be derived from the score are noted per function.

def _emit_chord_diagrams(chord_ids: dict[str, tuple[int, Beat]], text: str) -> str:
    """Chord-name items in the Staff DiagramCollection (name shown, diagram and fingering hidden).

    Item/Diagram/Fret/Fingering/ShowName.. follow reference.gp. Not written (needs a chord-name parser):
    the item's <Chord> element (KeyNote/BassNote/Degree); fingers are all "None".
    """
    if not chord_ids:
        return text
    items = ["<Items>"]
    for name, (item_id, beat) in chord_ids.items():
        played = {n.string: n.fret for n in beat.notes if not n.dead}
        items.append(f'<Item id="{item_id}" name="{_xml_attr(name)}">')
        items.append('<Diagram stringCount="6" fretCount="5" baseFret="0" barsStates="1 1 1 1 1">')
        for string in sorted(played):
            items.append(f'<Fret string="{string}" fret="{played[string]}"/>')
        items.append("<Fingering>")
        for string in range(len(OPEN_MIDI)):
            fret = played.get(string, NOT_PLAYED)
            items.append(f'<Position finger="None" fret="{fret}" string="{string}"/>')
        items.append("</Fingering>")
        items.append('<Property name="ShowName" type="bool" value="true" />')
        items.append('<Property name="ShowDiagram" type="bool" value="false" />')
        items.append('<Property name="ShowFingering" type="bool" value="false" />')
        items.append("</Diagram>")
        items.append("</Item>")
    items.append("</Items>")
    items_xml = "\n".join(items)
    return _sub_once(r'(<Property name="DiagramCollection">\s*)<Items/>', lambda m: m[1] + items_xml, text)


def _chord_ref_xml(beat: Beat, chord_ids: dict[str, tuple[int, Beat]]) -> list[str]:
    """Beat-level reference to a DiagramCollection item (CDATA id, after the stem orientations)."""
    return [f"<Chord><![CDATA[{chord_ids[beat.chord][0]}]]></Chord>"] if beat.chord else []


def _dot_xml(dots: int) -> list[str]:
    """Augmentation dot on a Rhythm. Only count="1" is in reference.gp; count 2 is inferred."""
    return [f'<AugmentationDot count="{dots}" />'] if dots else []


def _stroke_xml(stroke: str | None) -> list[str]:
    """Down/up pick mark as a PickStroke beat property (as in the user's GP8-corrected files; Brush would strum)."""
    if not stroke:
        return []
    return ['<Property name="PickStroke">', f"<Direction>{stroke.capitalize()}</Direction>", "</Property>"]


def _body_xml(score: Score, chord_ids: dict[str, tuple[int, Beat]]) -> str:
    """Generate <MasterBars> .. </Rhythms> (element order as in the template sample)."""
    master, bars, voices, beats, notes = [], [], [], [], []
    rhythms: dict[tuple[int, int], int] = {}
    beat_id = note_id = 0
    for bar_id, bar in enumerate(score.bars):
        master += ["<MasterBar>", "<Key>", "<AccidentalCount>0</AccidentalCount>", "<Mode>Major</Mode>",
                   "<TransposeAs>Sharps</TransposeAs>", "</Key>", f"<Time>{bar.time_sig[0]}/{bar.time_sig[1]}</Time>"]
        master += _fermatas_xml(bar)
        master += [f"<Bars>{bar_id}</Bars>", "</MasterBar>"]
        bars += [f'<Bar id="{bar_id}">', "<Clef>G2</Clef>", f"<Voices>{bar_id} -1 -1 -1</Voices>", "</Bar>"]
        voice_beats = []
        for beat in bar.beats:
            rhythm_id = rhythms.setdefault((beat.value, beat.dots), len(rhythms))
            note_ids = []
            for note in beat.notes:
                notes += _note_xml(note_id, note, score.tuning)
                note_ids.append(str(note_id))
                note_id += 1
            beats.append(f'<Beat id="{beat_id}">')
            if beat.grace:
                beats.append("<GraceNotes>OnBeat</GraceNotes>")     # before Dynamic, as in the user's marlboro file
            beats.append("<Dynamic>MF</Dynamic>")
            beats += [f'<Rhythm ref="{rhythm_id}" />',
                      "<TransposedPitchStemOrientation>Undefined</TransposedPitchStemOrientation>",
                      "<ConcertPitchStemOrientation>Undefined</ConcertPitchStemOrientation>"]
            if beat.hairpin:
                beats.append(f"<Hairpin>{beat.hairpin}</Hairpin>")   # before Notes, as in the user's GP8 file
            beats += _chord_ref_xml(beat, chord_ids)
            if beat.slashed:
                beats.append("<Slashed />")     # right before Notes, as in the user's GP8-corrected file
            if note_ids:
                beats.append(f"<Notes>{' '.join(note_ids)}</Notes>")
            beats.append("<Properties>")
            beats += _brush_xml(beat.brush)
            beats += _stroke_xml(beat.stroke)
            beats += ['<Property name="PrimaryPickupVolume">', "<Float>0.500000</Float>", "</Property>",
                      '<Property name="PrimaryPickupTone">', "<Float>0.500000</Float>", "</Property>",
                      "</Properties>"]
            beats += _brush_extra_xml(beat.brush)
            beats.append("</Beat>")
            voice_beats.append(str(beat_id))
            beat_id += 1
        voices += [f'<Voice id="{bar_id}">', f"<Beats>{' '.join(voice_beats)}</Beats>", "</Voice>"]

    rhythm_xml = []
    for (value, dots), rid in rhythms.items():
        rhythm_xml += [f'<Rhythm id="{rid}">', f"<NoteValue>{NOTE_VALUE[value]}</NoteValue>"]
        rhythm_xml += _dot_xml(dots)
        rhythm_xml.append("</Rhythm>")

    parts = (["<MasterBars>"] + master + ["</MasterBars>", "<Bars>"] + bars + ["</Bars>", "<Voices>"]
             + voices + ["</Voices>", "<Beats>"] + beats + ["</Beats>", "<Notes>"] + notes
             + ["</Notes>", "<Rhythms>"] + rhythm_xml + ["</Rhythms>"])
    return "\n".join(parts)


def _fermatas_xml(bar: Bar) -> list[str]:
    """MasterBar Fermatas (as in the user's GP8-corrected chauchau bar 120: Type Medium, Length 0.5), one per beat
    with a fermata, at the beat's offset from the bar start in quarter notes ("0/1" = the first beat; "I see the
    light" bar 36, eighths then quarters, has 1/1 3/2 2/1 3/1 on its beats 3-6)."""
    out, onset = [], Fraction(0)
    for beat in bar.beats:
        if beat.fermata:
            out += ["<Fermata>", "<Type>Medium</Type>", f"<Offset>{onset.numerator}/{onset.denominator}</Offset>",
                    "<Length>0.5</Length>", "</Fermata>"]
        if not beat.grace:                  # an on-beat grace takes no time of its own
            onset += Fraction(4, beat.value) * DOT_LENGTH[beat.dots]
    return ["<Fermatas>"] + out + ["</Fermatas>"] if out else []


def _brush_xml(brush: str | None) -> list[str]:
    """Strum / arpeggio arrow as a Brush beat property (as in the user's GP8-corrected chauchau file, bar 120)."""
    if brush is None:
        return []
    return ['<Property name="Brush">', f"<Direction>{brush.capitalize()}</Direction>", "</Property>"]


def _brush_extra_xml(brush: str | None) -> list[str]:
    """The XProperties GP8 wrote with that Brush (copied from the same file; brush duration settings)."""
    if brush is None:
        return []
    return ["<XProperties>", '<XProperty id="687935489">', "<Int>119</Int>", "</XProperty>",
            '<XProperty id="687935490">', "<Float>1</Float>", "</XProperty>", "</XProperties>"]


def _note_xml(note_id: int, note: Note, tuning: int = 0) -> list[str]:
    midi = OPEN_MIDI[note.string] + tuning + note.fret
    name = STEPS[midi % 12]
    step, acc = name[0], name[1:]
    octave = midi // 12
    out = [f'<Note id="{note_id}">']
    if note.ghost:      # first child, as in the user's GP8-corrected file (order next to Tie not confirmed in GP8)
        out.append("<AntiAccent>Normal</AntiAccent>")
    if note.tie_origin or note.tie_dest:
        out.append(f'<Tie origin="{str(note.tie_origin).lower()}" destination="{str(note.tie_dest).lower()}" />')
    out += ["<InstrumentArticulation>0</InstrumentArticulation>", "<Properties>",
            '<Property name="ConcertPitch">',
            f"<Pitch><Step>{step}</Step><Accidental>{acc}</Accidental><Octave>{octave}</Octave></Pitch></Property>",
            '<Property name="Fret">', f"<Fret>{note.fret}</Fret>", "</Property>"]
    if note.hopo_dest:      # between Fret and Midi, as in the user's GP8-corrected chauchau bars 80/84
        out += ['<Property name="HopoDestination">', "<Enable />", "</Property>"]
    if note.hopo_origin:
        out += ['<Property name="HopoOrigin">', "<Enable />", "</Property>"]
    out += ['<Property name="Midi">', f"<Number>{midi}</Number>", "</Property>"]
    if note.dead:
        out += ['<Property name="Muted">', "<Enable />", "</Property>"]
    if note.slide:          # between Midi/Muted and String, as in the user's GP8-corrected chauchau file
        out += ['<Property name="Slide">', f"<Flags>{note.slide}</Flags>", "</Property>"]
    out += ['<Property name="String">', f"<String>{note.string}</String>", "</Property>",
            '<Property name="TransposedPitch">',
            f"<Pitch><Step>{step}</Step><Accidental>{acc}</Accidental><Octave>{octave + 1}</Octave></Pitch></Property>",
            "</Properties>", "</Note>"]
    return out


def _xml_attr(text: str) -> str:
    return text.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;")
