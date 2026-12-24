"""Intermediate score model shared by rhythm, pipeline and gpwriter."""
from dataclasses import dataclass, field


@dataclass
class Note:
    string: int                 # GP numbering: 0 = low E (6th) ... 5 = high e
    fret: int
    dead: bool = False
    tie_origin: bool = False
    tie_dest: bool = False


@dataclass
class Beat:
    notes: list[Note]           # empty = rest
    value: int                  # 1, 2, 4, 8, 16, 32 (whole .. 32nd)
    dots: int = 0
    chord: str | None = None    # chord name that starts on this beat
    stroke: str | None = None   # "down" | "up"
    chord_uncertain: bool = False   # chord written as read but uncertain (counted and listed; not marked in the file)


@dataclass
class Bar:
    beats: list[Beat]           # never empty; durations sum to the time signature
    time_sig: tuple[int, int] = (4, 4)
    source: str = "marks"       # how the rhythm was resolved: "marks" | "solved" | "spacing" | "empty" (WP5b)


@dataclass
class Score:
    title: str
    tempo_bpm: float
    time_sig: tuple[int, int]
    bars: list[Bar] = field(default_factory=list)
    capo: int = 0                # read from on-screen text (ADR 0005 §4); written by gpwriter in WP7 7.7
