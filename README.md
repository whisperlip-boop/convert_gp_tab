# gp8tab

Converts a guitar TAB video (a video that shows pages of guitar tablature) into a Guitar Pro 8 file (`.gp`).
Windows only. Audio is never used: everything is read from the picture.

## Use

- **Window**: start `gp8tab.exe`, drop a video on the window (or choose it), optionally type a tempo (BPM) and a
  capo fret, and press the button. The `.gp` file and a `.log` file are written next to each other.
- **Command line** (no window): `gp8tab.exe <video> <output.gp> [--bpm N] [--capo N]`.
  The exit code is 0 on success; the `.log` next to the output says what was read and what to check.

At the end of a conversion the summary gives the tempo, capo and time signature with where each came from
(typed by you, read from the video, or estimated), the number of uncertain notes and chords, the bars whose rhythm
was estimated, and a "Notes to check" list ordered by bar.

## Run from source

Python 3.13 on Windows:

```
pip install -r requirements.txt
python -m gp8tab                                      # the window
python -m gp8tab <video> <out.gp> [--bpm N] [--capo N]  # command line
```

## Build the exe

```
pip install -r requirements-dev.txt
pyinstaller gp8tab.spec
```

This writes `dist\gp8tab.exe` (one file, about 70 MB). The exe is not in the repository.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest tests -q
```

Tests that need the sample videos or the reference transcriptions skip when those are absent; they are not
distributed.

## What is converted

- Fret numbers on the six strings, including two-digit frets, muted notes (X) and ties written as `(n)` (a tie reaches
  back at most one barline to the same fret; an `(n)` that is not a tie, or that sits under a diamond notehead on a
  standard staff, is written as a ghost note and listed to check).
- Note durations from the rhythm marks under or over the TAB (stems, beams, flags, dots, rests, strum slashes);
  without them, from a standard (5-line) staff above the TAB when there is one, else from the spacing of the notes
  (estimated, and reported).
- Chord names above the TAB (or above the standard staff over it) and pick-stroke marks (down / up); a strum arrow
  drawn in the TAB beside a chord (written as a brush stroke; an unclear one is listed to check). The arrow was
  checked on one downward arrow in one video; upward arrows are tested only on synthetic images.
- Time signatures printed on the TAB, tempo and capo written in the video's text, page repeats shown by the video.
- Videos that scroll the TAB sideways (a "tape" with a playback cursor): each still view is read, and the bars are
  joined by their positions on the tape (tape mode). A bar seen whole in two views is read twice and the readings are
  compared. Without a typed or printed tempo, the tempo is estimated from the cursor's speed (reported).
- Notes drawn inside a ring (long notes) by the ring rules.
- A slide into a note ('/' before the fret), hammer-ons and pull-offs marked with H or P over an arc (also H and P over
  one arc across a small grace fret, written as an on-beat grace note), fermatas over and hairpins
  under the TAB. Checked on three videos (slides from below, pull-offs, H-P over a grace fret, crescendos, fermatas on
  first and later beats); slides from above, single hammer-ons and decrescendos are tested only on synthetic images. A hairpin continued onto the next system, or a hammer-on / pull-off the rhythm cannot keep as a pair, is
  listed to check, not converted.

## What is not converted

- Slides between two notes or out of a note, arcs without H or P (listed to check), bends, harmonics (written as
  plain notes; one printed as `(n)` becomes a ghost note), vibrato, accents, ties drawn as arcs.
- Section markers, repeat signs, voltas, D.S., segno and coda: pages are converted in the order the video shows them.
- Lyrics, dynamic letters (p, f), swing or triplet feel, tuplets (warned), multiple voices (merged).
- Tunings other than standard. "Tune down 1/2 step" (and the same half-step-down phrases) is written as that
  tuning only when the whole phrase is recognised (checked on one video's lettering); otherwise, and for any other
  tuning text, a notice is shown and standard tuning is written. Tempo or capo changes within a song (warned),
  coloured highlights, more than one track.
- Videos with only short TAB excerpts are refused with a message. Staves filmed at an angle (camera footage of
  paper) are not supported.
- In videos that scroll the TAB sideways: technique letters (H, P), accents and arrows above the TAB are reported
  once for the whole video, not converted. Letters under the TAB such as T/B (top/bottom strings) are not read.

## Known limitations

- Without rhythm marks on the TAB, durations come from a standard staff above it when there is one (the shortest
  note above each TAB column; a longer note held in another voice ends at the next onset). Where the staff cannot be
  read - for example a rest in another voice - the bar's durations come from note spacing: bar lengths are right,
  but values inside the bar can be uneven where the print has equal notes. Each such bar is listed to check.
- A tie into a strum slash is written as a new strike.
- Held bass notes under a moving melody are written short (up to the next note).
- "D.S." or "D.C." can be read as an uncertain chord name when its period is not detected.
- Some tuning texts are not read, so the tuning notice may not appear.
- Time signatures and tempo text in unusual fonts may not be read; pick-stroke marks are only partly found on videos
  unlike the ones the tool was developed on.
- After a meter change without a printed time signature, a later bar that is short of that meter gets a rest
  instead of returning to the earlier meter.
- Memory grows with the number of pages: long or high-resolution videos (roughly 100+ pages at 1080p) may need more
  than 1.5 GB of free memory.
- When a page is shown for much less time than its bars take (the video jumps over part of it), every printed bar is
  still written and the page is listed under "Notes to check".
- On the later plays of a repeated page whose chord or stroke text changes, a parenthesised fret under a diamond
  notehead that follows the same fret is written as a tie, not as a ghost note.
