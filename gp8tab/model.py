"""Intermediate score model shared by rhythm, pipeline and gpwriter."""
from dataclasses import dataclass, field


@dataclass
class Note:
    string: int                 # GP numbering: 0 = low E (6th) ... 5 = high e
    fret: int
    dead: bool = False
    tie_origin: bool = False
    tie_dest: bool = False
    ghost: bool = False         # a parenthesised fret that is not a tie (written as GP8's ghost note, "(n)")
    hopo_origin: bool = False   # hammer-on / pull-off from this note (GP8 HopoOrigin; H or P follows from the frets)
    hopo_dest: bool = False     # ... to this note (HopoDestination)
    slide: int = 0              # GP8 Slide flags (16 = slide in from below, 32 = from above); 0 = none


@dataclass
class Beat:
    notes: list[Note]           # empty = rest
    value: int                  # 1, 2, 4, 8, 16, 32 (whole .. 32nd)
    dots: int = 0
    chord: str | None = None    # chord name that starts on this beat
    stroke: str | None = None   # "down" | "up"
    chord_uncertain: bool = False   # chord written as read but uncertain (counted and listed; not marked in the file)
    slashed: bool = False       # a strum slash (its chord's frets, shown as a slash)
    brush: str | None = None    # "down" | "up": strum / arpeggio arrow (GP8 Brush), apart from pick strokes
    fermata: bool = False       # a fermata over this beat (written on its MasterBar at the beat's offset)
    hairpin: str | None = None  # "Crescendo" | "Decrescendo": the beat lies under a hairpin (GP8 marks every beat)
    grace: bool = False         # an on-beat grace note (GP8 OnBeat, value 32) before the next beat; takes no time (ADR 0008)


@dataclass
class Bar:
    beats: list[Beat]           # never empty; non-grace durations sum to the time signature
    time_sig: tuple[int, int] = (4, 4)
    source: str = "marks"       # how the rhythm was resolved: "marks" | "solved" | "spacing" | "empty" (WP5b)


@dataclass
class Score:
    title: str
    tempo_bpm: float
    time_sig: tuple[int, int]
    bars: list[Bar] = field(default_factory=list)
    capo: int = 0                # read from on-screen text (ADR 0005 §4); written by gpwriter in WP7 7.7
    tuning: int = 0              # all six strings shifted by this many semitones (-1 = tune down 1/2 step; WP6)
