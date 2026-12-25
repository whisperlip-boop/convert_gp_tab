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

- Fret numbers on the six strings, including two-digit frets, muted notes (X) and ties written as `(n)`.
- Note durations from the rhythm marks under or over the TAB (stems, beams, flags, dots, rests, strum slashes);
  without them, from a standard (5-line) staff above the TAB when there is one, else from the spacing of the notes
  (estimated, and reported).
- Chord names above the TAB and pick-stroke marks (down / up).
- Time signatures printed on the TAB, tempo and capo written in the video's text, page repeats shown by the video.
- Videos that scroll the TAB sideways (a "tape" with a playback cursor): each still view is read, and the bars are
  joined by their positions on the tape (tape mode). A bar seen whole in two views is read twice and the readings are
  compared. Without a typed or printed tempo, the tempo is estimated from the cursor's speed (reported).
- Notes drawn inside a ring (long notes) by the ring rules.

## What is not converted

- Slides, hammer-ons, pull-offs, bends, harmonics (written as plain notes), vibrato, accents, ties drawn as arcs.
- Section markers, repeat signs, voltas, D.S., segno and coda: pages are converted in the order the video shows them.
- Lyrics, dynamics, fermatas, swing or triplet feel, tuplets (warned), multiple voices (merged).
- Tunings other than standard (a tuning text is reported; standard tuning is written), tempo or capo changes
  within a song (warned), coloured highlights, more than one track.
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
