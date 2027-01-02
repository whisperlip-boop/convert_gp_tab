# gp8tab architecture notes

No architecture doc was in the repo before; the code cites "architecture §4.x" and "ADR 0002-0007", which are not
committed. This file starts with the sections designed from now on.

## 1. H-P over a small grace fret (marlboro bars 3/7)

Evidence: `analysis/hp_marlboro/report.md` (F1-F7). Truth: `2:0` 16th [HopoOrigin] → grace OnBeat 32nd `2:1`
[HopoDestination+HopoOrigin] → `2:0` 16th [HopoDestination]. F1 (tape mode `hopos=True`) is a separate change and
a prerequisite for the end-to-end result. ADR: `docs/adr/0008-grace-note-on-its-event.md`.

### 1.1 Data model (F6, F7)

| Where | Change |
|---|---|
| `recognize.RawEvent` | `grace: RawNote \| None = None` (the fret played on-beat just before this event) and `grace_x: float \| None = None` (x of the mark it came from). Not an event of its own. |
| `model.Beat` | `grace: bool = False` (GP8 `<GraceNotes>OnBeat</GraceNotes>`). |
| `model.Bar` invariant | durations of the **non-grace** beats sum to the time signature; a grace beat is always `value=32, dots=0` and is the beat directly before the beat of its event. |

F7 trace, and why the grace is not a `RawEvent`: `stems.event_marks` (stems.py:1092-1167) gives every non-rest event
the nearest stem within STEM_EVENT_DX_S, and one stem serves one event. A stemless grace event would take one of its
neighbours' stems, so that neighbour reads "value unreadable" (stems.py:1127-1131). If it got no stem, it would read
as "no stem = fills the bar" with CONTRADICTED_CONFIDENCE (stems.py:1153-1158). Either way the 16th/16th rhythm of
the bar breaks, and today that rhythm is correct. Attaching the grace to the event leaves `event_marks`, `_resolve`
and the bar sums untouched.

### 1.2 Detection, stage by stage (call order in `pipeline._recognize`)

1. **Small fret candidate (F3)**: new `stems.read_graces(read, bars, page.ink)`, called in `pipeline._rhythm_marks`
   right after `stems.read_slides` (pipeline.py:1306). It follows the read_slides pattern, but looks at each
   `read.marks` entry whose x is in `bar.unexplained` on its own, **unmerged**: merging would join the "1" to the
   arc-end piece on line 0 (probe.log: 2137-2156 and 2154-2161). A mark is a candidate if all of these hold:
   - its height is within `GRACE_H_S` and its width is at most DIGIT_MAX_W_S;
   - it is centred on line L within LINE_DIST_S;
   - the nearest `notes` events left and right of it both hold a note on that string, and no event lies between them;
   - `glyphs.match` of its crop, taken with the staff lines removed, is confident and a single digit
     (DIGIT_LABELS).

   A candidate sets `right_event.grace = RawNote(string, fret, dead=False, tie_dest=False, match=m)` and
   `grace_x = x`, and removes x from `bar.unexplained`. Log it at DEBUG. It is not written yet.
2. **Move `recognize.warn_marks`**: take it out of the `_rhythm_marks` loop (pipeline.py:1307) and call it for every
   (read, bars) in `_recognize` right after `_annotate` (pipeline.py:874), after step 5. Only the log order changes.
3. **Arc mask (F2)**: add `text_mask(..., kind="hopos")`. It is the same as "text", except that for a TAB-only
   system (`notation is None`) the blanked band starts at the top line's own rows (`floor(string_y[0]) - 1`, the
   `_without_lines` convention) instead of `string_y[0] - TEXT_STAFF_MARGIN_S*s`. Systems with notation: no change.
   `read_hopos` reads arcs from this mask only where the normal mask has no arc component ("low arcs"). Letters
   still come from the normal mask. `_low_arcs` works on plain cv2 connected components, not `components()`: the
   dot-merge rule in `components()` joined the 0.34 s arc to its letters. A low arc must also reach into the band
   that the text mask blanks (`y1 > top - TEXT_STAFF_MARGIN_S*s`), so no arc is read twice.
4. **Arc shape and letters (F4/F5)**: in `read_hopos`:
   - **Normal-mask arcs**: today's path, unchanged.
   - **Low arcs**: `HOPO_ARC_W_S` × `HOPO_LOW_ARC_H_S`, shape test `_low_arc` (below), not overlapping a normal-mask
     arc. Each low arc goes through the chain path first, then today's single-centred-letter path. It is chain-first
     because the P sits 0.61 s off centre, at the 0.6 limit, so the single-letter path took it as a lone P over 0→0.
     Once the chain path finds its two letters, it decides the arc (flags or WARNING). A low arc with no
     letter is skipped at DEBUG, never with the "without H or P" WARNING (ties just above the line are common).
   - `_low_arc`: `_arc_down` fails on this flat, thick arc (arc_rows.txt: the bottom row has ink to 0.3 w), so it
     gets its own test. It passes when (a) the crop is one component, (b) the bottom row has ink only in the outer
     `HOPO_LOW_END`·w on each side, with both sides present, and (c) the top of the ink in the middle third is at
     least `HOPO_LOW_RISE`·h above the top of the ink in each outer tenth.
   - **Chain path**:
     - letters: exactly one letter centre in [b.x, cx) and one in (cx, b.x1], each with its bottom 0..HOPO_LETTER_GAP_S
       above the arc top (measured 0.29 s). A letter's top label must be H or P; at least one of the two must be
       `sure`, because view 1's H is sure=False (probe.log). A letter already used by another arc is not reused.
     - notes: end events a and z as today, sharing exactly one string S; `z.grace` is on string S with
       a.x < z.grace_x < z.x.
     - frets: letter 1 must fit origin→grace and letter 2 must fit grace→dest, using the same H/P rule as today.
       Equal frets are allowed at the ends (0→0 overall), but not within either step.
     - on success, set origin.hopo_origin, grace.hopo_dest, grace.hopo_origin and dest.hopo_dest, and log INFO
       `hammer-on/pull-off 0 -> 1 -> 0 on string S (grace)`.
5. **Settle (degrade)**: new `pipeline._settle_graces(finals)`, run after `_annotate` and before warn_marks. For every
   event whose `grace` is not `hopo_dest` (not confirmed): put `grace_x` back in `bar.unexplained` and set
   `grace = grace_x = None`. Output and warnings are then the same as today.
6. **Rhythm**: in `rhythm._beats` (rhythm.py:596-613), just before an event's first beat goes into `bars[k]`, add
   `Beat([Note(g.string, g.fret, hopo_origin=g.hopo_origin, hopo_dest=g.hopo_dest)], 32, grace=True)` when
   `e.grace` is set. If the grace's event is merged into another onset (`plan.merged`), drop the grace with a `[note]`
   WARNING. `pipeline.resolve_hopos` already walks origin→grace→dest along the string, with no change.
   `tape._cross_check`: `_reading` stays unchanged, so a grace never makes two views "differ" or adds a WARNING.
   - When readings differ, the tie-break `rank` counts a grace as one more note.
   - When readings are equal, keep the view with more graces (the earlier view if they tie). This gives the graces no
     other path than the rank when both views read the notes alike.

New constants in layout.py, next to `HOPO_*` (values from probe.log and arc_rows.txt; working s = 31.94 px):

| Name | Value | Evidence |
|---|---|---|
| `GRACE_H_S` | (0.45, 0.6) | small "1": 0.53 / 0.56 s. Remnants centred on a line: ≤ 0.16 s; off-line pieces up to 0.47 s. Normal digits: ≥ 0.6 (DIGIT_H_S) |
| `GRACE_VALUE` | 32 | truth `<NoteValue>32nd</NoteValue>`; no stem is printed |
| `HOPO_LOW_ARC_H_S` | (0.2, 0.6) | arc +0.35…+0.00 s; about 0.29 s once the line rows are cut (**assumption**: check both views) |
| `HOPO_LOW_END` | 0.35 | bottom-row ink of the arc reaches about 0.3 w from each end |
| `HOPO_LOW_RISE` | 0.5 | middle top +0.35 s vs end tops +0.12…+0.06 s |

### 1.3 gpwriter contract

From truth `correct/tuki. - マルボロ.gp`, bar 3 (dump_beats.py):
```xml
<Beat id="16">
<GraceNotes>OnBeat</GraceNotes><Dynamic>MF</Dynamic>
<Rhythm ref="4" />   <!-- <Rhythm id="4"><NoteValue>32nd</NoteValue></Rhythm> -->
... (rest identical to any beat) ...
<Note id="21"> ... <Property name="Fret"><Fret>1</Fret></Property>
<Property name="HopoDestination"><Enable /></Property><Property name="HopoOrigin"><Enable /></Property>
<Property name="Midi"> ...
```
- `_body_xml`: if `beat.grace`, emit `<GraceNotes>OnBeat</GraceNotes>` before `<Dynamic>`.
- `_note_xml`: no change. Its Dest-then-Origin order already matches the truth.
- `_fermatas_xml`: a grace beat adds 0 to the onset.

### 1.4 Failure behaviour (never a wrong note)

| Found | Result |
|---|---|
| small digit only, or not read confidently | settle step: today's output and today's "marks not converted" WARNING |
| low arc + 2 letters, no grace candidate | `[note] 'H'/'P' arc: no small fret between ...; not converted` + today's output |
| arc + letters + grace, but the letters don't fit the frets | `[note] ... (the letters do not fit the frets); not converted`; settle restores today's output |
| chain confirmed, rhythm merges or ties the dest | grace dropped (rhythm WARNING); resolve_hopos clears the flags with its own WARNING |

Known leftover: the arc-end pieces on line 0 (x=2134/2199) stay in that bar's "marks not converted" WARNING
(minor; warn_marks cannot see arcs).

### 1.5 Work packages (G1 → G2 → {G3 ∥ G4} → G5)

| WP | Files | Tests to add | Est. lines |
|---|---|---|---|
| G1 model + writer | model.py, gpwriter.py | test_gpwriter: grace beat XML order and 32nd Rhythm; fermata offset after a grace beat | ~15 |
| G2 rhythm | recognize.py (RawEvent fields), rhythm.py, tape.py:165 | test_rhythm: 16th / grace / 16th / 8th bar sums to 4/4, grace just before its event; merged dest drops the grace with a WARNING. test_pipeline: resolve_hopos keeps the 3-note chain | ~25 |
| G3 grace candidate + settle | stems.py (read_graces), pipeline.py (call, warn_marks move, _settle_graces), layout.py | test_stems: synthetic small "1" between two 0s → candidate; unmerged with an overlapping arc piece; no candidate without a same-string neighbour on each side; settle restores unexplained | ~55 |
| G4 low arc + chain | annotations.py (text_mask "hopos", _low_arc, read_hopos chain), layout.py | test_annotations: "hopos" mask keeps rows above the line; _low_arc on the arc_rows bar03 pattern; chain sets 4 flags; each failure row of §1.4 | ~65 |
| G5 verification | none | marlboro (with F1): bars 3/7 equal truth. gpdiff of 챠우챠우, スピッツ, INTERSTELLAR, I See The Light against HEAD: equal bars | 0 |

### 1.6 Regression risks

- **マルボロ beyond bar 21**: the single-letter path on low arcs adds a pull-off in bar 56. The developer says it is
  printed; it is accepted as a change toward truth, but truth covers only bars 1-21, so QA must check it against the
  print.
- **챠우챠우** (6 P, normal-mask arcs): the normal path runs first and is unchanged, and letters are not reused. A
  small mark between same-string notes only becomes a candidate; without a chain it is restored. Moving warn_marks
  changes only the log order.
- **INTERSTELLAR, I See The Light** (**assumption**: notation systems): the "hopos" mask equals "text" there, so no new
  arcs.
- **スピッツ**: low ties are skipped silently without 2 letters. A false chain would need two H/P letters over a low
  arc and a small confident digit between same-string notes.
- **All samples**: golden or log-comparing tests may pin the old warn_marks order (**assumption**: check
  test_golden/test_e2e).
