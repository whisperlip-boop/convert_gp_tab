"""Layout constants: recognition thresholds, mostly ratios of the line spacing s or of the frame width.

All geometry and recognition thresholds live here; no other module hardcodes them.
"""
from .paths import resource

TIME_SIG = (4, 4)
BPM_MIN, BPM_MAX = 20, 400             # a page-timing tempo is clamped to this range
DEFAULT_BPM = 120                    # tempo when neither the user, the video text nor the page timing gives one

# Page cut detection
CUT_STABLE_RATIO = 0.1
PAGE_SAMPLE_POS = (0.4, 0.5, 0.6)    # page fractions whose masks are ANDed; image from the middle one
REPEAT_GAP_RATIO = 1.75              # interior page this many medians long = repeated page
HELD_PAGE_RATIO = 1.5                # first/last page longer than this many medians -> WARNING

# Glyph recognition
SCORE_BLOCK = 256                    # crops scored per block (bounds the crops x references product)
TEMPLATE_SIZE = (16, 24)             # (w, h) glyphs are resized to before correlation
GLYPH_DIR = resource("gp8tab", "resources", "glyphs")

# --- Generic staff detection and ink (ADR 0001, architecture §4.2/§6). Ratios of the line spacing s (*_S),
# of the frame width (*_W), or dimensionless.
# Line finding runs before s is known, so its kernels scale with the frame width.
LINE_TOPHAT_W = 7 / 1920             # vertical top-hat height for line candidates (7 px at 1920; lines 1-4 px)
LINE_WEAK_RATIO = 0.5                # end-sharing test uses this x LINE_MIN_CONTRAST (faint stretches of a line)
LINE_MIN_CONTRAST = 30               # top-hat response of a line candidate pixel (40 missed the xmas top line)
LINE_CLOSE_W = 0.03                  # horizontal closing that bridges the line breaks around fret digits
LINE_MIN_W = 0.35                    # a line candidate row has a run at least this long
LINE_MERGE_W = 2 / 1920              # candidate rows this close are one line (2 px at 1920)
LINE_CORE_RATIO = 0.5                # a merged row run taller than the top-hat: its line rows weigh >= this x the peak
LINE_GAP_TOL = 0.12                  # gaps of one staff stay within this fraction of its first gap
LINE_BRIDGE_S = 2.5                  # staff extent: line breaks up to this are bridged (tie stack: 1.8 s)
NOTATION_MAX_GAP_S = 8.0             # a 5-line staff whose bottom is at most this far above the TAB belongs to it
BARLINE_COVER = 0.95                 # a barline column is ink over this fraction of [top line, bottom line]
BARLINE_END_S = 0.25                 # both ends of a barline lie within this of the outer lines (stems: 2.4 s)
BARLINE_GAP_S = 0.1                  # ink gaps tolerated while following a barline to its ends
BARLINE_MAX_W_S = 0.6                # a wider full-height column run is not a barline (thick final barline: 0.49 s)
BARLINE_DRIFT_S = 0.08               # a barline's ink centre moves at most this over the staff (ring sides: 0.16 s)
BARLINE_DRIFT_PAD_S = 0.3            # ... measured in a window this much wider than the run on each side
BARLINE_ROWS = 0.8                   # ... where at least this fraction of the staff rows holds ink
BARLINE_SEG_EXTRA_S = 0.12           # a row where the ink beside the run is wider by more (line, digit) is not bare
BARLINE_TAIL_EXTRA_S = 0.06          # ... and, for the barline's extent, wider by more than this (merged digit stroke)
BARLINE_GROUP_S = 1.0                # barlines closer than this form one group (double/final/repeat barlines)
BAR_MIN_RATIO = 0.4                  # a segment narrower than this x the median bar width is not a bar
INK_MIN = 40                         # minimum top-hat contrast of ink
INK_LINE_RATIO = 0.5                 # ink contrast >= this x the median staff-line contrast of the frame
INK_SAT_MAX = 40                     # ink is unsaturated (HSV S, OpenCV scale) ...
INK_SAT_WINDOW_S = 3.0               # ... or no more saturated than the median of this window (digit-sized marks: 0.8-1.0 s)
INK_DARK_CHROMA_MAX = 128            # dark ink (polarity dark): chroma (max - min) limit. Dark ink on a tinted page keeps
                                     # the page's chroma while its S reaches 255 (cream page: ink chroma <= 70, S 53-255);
                                     # notes recoloured by the cursor stay ink (blue: chroma <= 114)

# --- Probe and page segmentation (ADR 0003, architecture §4.2/§6). Areas in units of the probe's digit ink area
# (A_glyph), times in seconds, sizes in s or frame width.
PROBE_FRAMES = 24
PROBE_MIN_TAB = 0.25                 # fewer probe frames with a TAB system -> "No TAB staff found in this video." (D7)
REGION_S = 1.0                       # staff region = system rows +- this (cut detection, slide test). ADR: 6 s, but
                                     # live video above the staff gives persistent changes there (summer 1810: 4.6 A)
SCAN_S_PX = 10                       # staff region masks are scaled so that s ~ this (>= 8: a 0.5 s glyph >= 4 px)
CUT_GLYPHS = 0.25                    # a cut changes at least this many digit areas (grey-gated, video._change; ADR: 3).
                                     # Gated noise in the region <= 0.1 A, keyframes 0; mishiranu 5299 changes one digit
                                     # (0 -> 3) = 0.5 A ...
PERSIST_S = 0.125                    # ... and the new image holds this long (3 frames at 24 fps)
MERGE_GLYPHS = 0.25                  # adjacent segments whose 3-frame AND masks differ less are one page (<= CUT_GLYPHS)
MIN_PAGE_SECONDS = 0.4               # shorter segments (transitions) are dropped
GLYPH_FALLBACK_S2 = 0.15             # digit ink area in s^2 when the probe finds no digit (WARNING)
SLIDE_MIN_SHIFT_W = 0.2              # a slide shifts the notation by at least this fraction of the width ...
SLIDE_IOU = 0.6                      # ... and the overlap matches with this IoU (lines removed)
TAPE_SLIDES = 3                      # this many slides -> tape mode (marlboro, ADR 0007)
TAPE_SHIFT_TOL = 0.05                # each slide's shift is measured within +- this fraction of the modal shift
CONTRADICTED_CONFIDENCE = 0.5        # a no-stem 'whole' in a bar with other events: a mark the resolver may edit
MARK_EVENT_PAD_S = 0.3               # tape: a 'taller than a digit' mark within a slash's/rest's own x extent +- this is it
PAREN_TIE_DX_S = 0.6                 # tape: a parenthesis WARNING this close to a note whose tie was read is INFO
METER_CHANGE_BARS = 3                # marked bars in a row of another plain meter change a read meter (F-P24a)
TAPE_SHIFT_TIE = 0.02               # slide shift candidates within this IoU of the best tie (repeated content, cr-p2)
TAPE_DUP_S = 0.5                     # a tape bar starting before the last emitted bar's end - this (s) is a duplicate;
                                     # a gap wider than the barline group + this is a missing bar (ADR 0007 §3)
CURSOR_STEPS = 10                    # a full-height 1-px change column advancing this often in one page is a cursor
CURSOR_HEIGHT = 0.6                  # ... covering this fraction of the staff-region height (marlboro over a barline:
                                     # 0.71) in one column, ...
CURSOR_PART = 0.25                   # ... and at least this fraction in its other columns (barline, fret column) ...
CURSOR_GREY = 8                      # ... with a grey change of at least this (marlboro's faint cursor: ~28 native) ...
CURSOR_MAX_W_S = 1.0                 # ... in at most this many s of columns (old + new position; a fade moves all)
CURSOR_BG_S = 1.0                    # grey changes are measured against their mean over this many s of columns
CURSOR_SAMPLE_GAP = 0.1              # a page with a cursor: AND samples this fraction of the page apart ...
CURSOR_SAMPLE_S = 1.0                # ... but at least this long, so the cursor is elsewhere in each (ADR 0007 §5)
CURSOR_FADE_KEEP = 0.8               # ... from frames whose staff-region ink is >= this x the page's 90th percentile
AND_LINE_KEEP = 0.7                  # page AND mask keeps less of its middle frame's staff-line ink -> WARNING
TEXT_BAND_S = 6.0                    # text bands above/below the cut region, compared within a page
TEXT_CHANGE_GLYPHS = 1.0             # a page whose text bands change by this many digit areas gets Page.text_change

# --- Working resolution (ADR 0006): large notation is downscaled right after decoding (video.py only)
WORK_S_MAX = 36                      # native s above this -> frames are downscaled ...
WORK_S_TARGET = 32                   # ... by k = max(WORK_SCALE_MIN, WORK_S_TARGET / s); never upscaled
WORK_SCALE_MIN = 0.4
WORK_S_MIN = 20.5                    # native s below this -> upscaled (§5) + WARNING + end-of-run notice (§4); no refusal
WORK_MAX_PIXELS = 3840 * 2160        # an upscaled working frame holds at most this many pixels (ADR 0006 §5)

# --- Glyph matching (ADR 0002 §3/§4): confidence rule, hard floor, consensus clusters
# The fret set's 'other' stroke references (tools/render_glyphs.py) are a secondary guard against line fragments;
# the primary guard is the recognizer's geometric pre-filter (WP4).
MATCH_MIN = 0.80        # confident: best score at least this ...
MATCH_MARGIN = 0.08     # ... and this far above the best other label
MATCH_FLOOR = 0.55      # below this a fret glyph is not guessed (lead decision D1)
CLUSTER_MIN = 0.95      # consensus: crops this similar are renderings of the same glyph

# --- Fret recognition (architecture §4.3, rules 1-12): ratios of the line spacing s (*_S), of the video's digit width
# (*_W), or dimensionless
FRET_REACH_S = 2.0              # rows read above the top / below the bottom line, so components are measured un-clipped
LINE_OPEN_S = 0.8               # horizontal opening: staff lines and beams
STEM_OPEN_S = 1.2               # vertical opening: stems and barlines (taken before the lines are removed)
SLIVER_SIDE = 0.9               # a 1-px vertical run with ink beside it on this share of its rows is a stroke sliver
SLIVER_MAX_W = 2                # ... for runs at most this wide (px: the stem opening's slice of a parenthesis chain)
SLIVER_ALTERNATE = 0.05         # ... on the left only and on the right only on this share each (a scalloped chain) ...
SLIVER_THICK = 0.3              # ... and with ink 2 px out on one side on this share (a stroke thicker than 2 px)
NOISE_OPEN_S = 0.06             # opening max(2, round(NOISE_OPEN_S * s)) against thin remnants
DIGIT_H_S = (0.6, 1.05)         # pre-filter 1: height of the un-clipped component
LINE_DIST_S = 0.25              # pre-filter 2: centre to its string line; slash: centre to the mid-line
DIGIT_MAX_W_S = 1.0             # pre-filter 3: width ...
DIGIT_MAX_ASPECT = 12           # ... and height / width
DETACH_S = 0.15                 # pre-filter 3: no stem/barline ink this close above or below ...
DETACH_COVER = 0.5              # ... under at least this fraction of the glyph's columns (a stem touching a digit's foot
                                # covers 2-3 of its ~15 columns, dream t=8 s; a stem piece is covered fully)
SIDE_CONTACT = 0.3              # a piece touching stem/barline ink on its side over this fraction of its height is the
                                # rest of a larger glyph whose stroke was taken as a stem (dream clef letters) ...
STEM_FROM_S = 1.5               # ... unless that ink is a stem leaving the glyph on one side only, this far (a '1' whose
                                # stroke continues as its stem); a ring's side (dream circled '7') reaches out both ways
CLEF_REACH_S = 4.0              # TAB clef: tall marks starting this close to the staff start ...
CLEF_LINES = 4                  # ... that together cover this many string lines
TIME_SIG_REACH_S = 2.0          # time signature (ADR 0005 §5): marks starting this close after a bar start ...
TIME_SIG_LINES = 2              # ... covering at least this many string lines ...
TIME_SIG_DIGIT_H_S = (0.9, 2.2) # ... as tall as two stacked digits of this height each
BARLINE_INK_S = 0.4             # ink inside a barline centred this close to a line ...
BARLINE_INK_H_S = 0.4           # ... and at least this tall (a ring-cut digit piece; not a barline serif) is warned
BARLINE_PAD_S = 0.1             # pre-filter 4: barline group columns +- this
SPLIT_MAX_W_S = 2.2             # a component up to this wide that fails only the width rule is tried as two digits
PAIR_JOIN_W = 0.15              # two-digit fret (ADR 0002 §5): a gap below this x the video's digit width joins ...
PAIR_SPLIT_W = 0.6              # ... above this splits; in between the column cue decides (stems, other strings)
PAREN_GAP_S = 0.5               # '(' before / ')' after its digit (interstellar: 0.24-0.39 s, the line shows between)
EVENT_X_TOL_S = 0.3             # tokens on different lines in one event
STEM_X_S = 0.35                 # x tolerance between a stem and the fret token it belongs to (two-digit column cue)
MARK_MIN_S = 0.2                # other marks this big in both directions are reported as unexplained ...
ARC_ASPECT = 2.0                # ... except flat ones (width >= this x height): tie/slur arcs, not converted (§10)
ARC_LINE_S = 0.1                # rule 13 (tie/slur arc on a line): rows this close to the line ...
ARC_LINE_FILL = 0.6             # ... and this full are the line's own, removed before the tests
ARC_END_DY = 0.35               # ... end points differ in y by at most this x their x-distance
ARC_NOTE_GAP_S = 0.5            # ... and it starts this close to a confident fret on its line (chauchau p29: 0.24 s)
END_WINDOW_MIN_S = 0.4          # narrowest end window tried (a '1' is 0.18-0.4 s wide)
STEM_MAX_W_S = 0.3              # a vertical run wider than this is not a stem (barline groups are excluded separately)
MARK_BAND_S = 0.5               # unexplained marks are reported from this far above the top to below the bottom line
END_WINDOW_STABLE = 3           # a digit at one end of a wide component must read the same over this many widths
STEM_GAP_S = 0.5                # rule 1: empty rows between a stem piece and the next ink of its column (knock-outs 0.2 s)
JUNCTION_S = 0.06               # rows this close to the string line are a stem/line junction, not glyph shape
ARC_BREAK_S = 0.03              # oversized boxes are re-opened max(1, round(ARC_BREAK_S * s)) px stronger
PAREN_MAX_H_S = 1.3             # parentheses may be taller than digits (interstellar: 1.18 s); accepted only as '(' / ')'
FRET_MAX = 24                   # frets above this are impossible (two-digit rule) and warned

# --- Hidden barline (architecture §4.2/§4.4): a bar stands for m bars only with width AND a hiding fret column
SPAN_BIN = 1.02                 # bar widths are grouped in 2 % bins to find the video's modal width
SPAN_TOL = 0.15                 # the bar is m x the median of the other bars of its system +- this fraction ...
SPAN_COLUMN_STRINGS = 5         # ... and a fret column with notes on at least this many strings ...
SPAN_COLUMN_TOL = 0.15          # ... is centred within this x width/m of each expected inner barline

# --- Rings (architecture §4.3 rule 12): a fret inside a ring is a long note (RawNote.ringed)
RING_R_S = (0.05, 0.4)          # annulus around a fret: its half-size plus these (s) ...
RING_SECTORS = 6                # ... with ink in at least this many of 8 x 45 deg sectors, N and S included
RING_FRET_W_S = 0.3             # a digit-high component at least this wide, centred on a line, is never ring ink
RING_COVER = 0.15               # ring ink over this share of an empty fret window inside a ring -> located WARNING
RING_CUT_MAX = 0.1              # a fret glued to its ring that loses more than this of its ink to the cut is uncertain
RING_CLOSE_S = 0.08             # rule 12b: closing of max(1, round(RING_CLOSE_S * s)) before looking for closed rings

# --- Rhythm marks (WP5a, stems.py; ADR 0004 §1, architecture §4.4): ratios of the line spacing s (*_S) or plain
STEM_REACH_S = 3.5               # stems are searched down to this far below the bottom line (tip row 2.4-2.5 s)
STEM_MIN_S = 0.5                 # vertical opening that keeps stems (short half-note stems ~0.6 s) and drops beams
STEM_BELOW_S = 1.5               # a stem candidate ends at least this far below the bottom line
STEM_MIN_COUNT = 2               # fewer candidates: no TAB-style stems on this side
STEM_TIP_TOL_S = 0.3             # stems end within this of the common tip row
STEM_UNDER_NOTE_S = 0.3         # long stems whose median top is above bottom line + this start under their note
STEM_SHORT_TOP_S = 1.2           # a stem starting further below the bottom line is a short (half-note) stem
STEM_BARLINE_PAD_S = 0.1         # barline columns +- this are not stems
STEM_EVENT_DX_S = 0.35           # an event joins a stem within this distance in x (ADR 0004 §1)
MARK_EVENT_CLEAR_S = 0.5         # an unexplained mark this close to a slash/tie/rest event is that event
MARK_SLASH_REACH_S = 1.0         # ... up to this right of a slash's stem (glyph centre +0.57-0.66 s)
MARK_MERGE_S = 0.3               # unexplained mark pieces closer than this are one mark (line removal cuts them)
HOLLOW_H_S = (0.6, 1.4)          # hollow slash head (ADR 0004 §4): its counter this tall ...
HOLLOW_W_S = (0.4, 2.0)          # ... this wide ...
HOLLOW_OFF_LINE_S = 0.25         # ... centred at least this far from every string line ...
HOLLOW_HOLE_S = 0.1              # ... at least this many s^2 ...
HOLLOW_SLANT = 0.25              # ... its left end lower than its right by this x its height
HOLLOW_ROW_W_S = (0.15, 0.6)     # ... and its rows this wide (mishiranu p39: 0.37 s)
HOLLOW_LINE_S = 0.08             # ... string-line rows within this of a line are blanked to tell its sides' outline
LINE_REMOVE_S = 0.8              # horizontal runs this long are staff lines/beams (removed before reading heads/rests)
BEAM_REACH_S = 1.2               # beams/flags are counted within this of the stem tip
BEAM_STRIP_S = 0.35              # ... in a strip this wide on each side of the stem
BEAM_FILL = 0.6                  # ... a beam row fills this fraction of the strip
BEAM_MIN_S = 0.08                # ... and a beam is at least this thick
DOT_DX_S = (0.1, 0.6)            # dot: x range right of the stem (lower end: 2 px past the stem edge)
DOT_ABOVE_S = 1.0                # ... from this above the tip row
DOT_BELOW_S = 0.2                # ... to this below it
DOT_SIZE_S = (0.08, 0.3)         # ... blob size range (note dots 0.11-0.21 s: summer 0.14 x 0.11, dream) ...
DOT_DISC_MAX_S = 0.4             # ... or, as a filled disc, up to this (marlboro: thick glowing ink, 0.31-0.34 s dots)
DOT_STEM_W = 2.5                 # ... and up to this x the system's median stem width (thin stems keep DOT_SIZE_S)
DOT_DISC_ASPECT = 1.33           # ... a dot larger than DOT_SIZE_S must be a disc: aspect within this ...
DOT_DISC_FILL = 0.55             # ... and filling this of its box (a filled circle: 0.79; pixelated 7-11 px: 0.59-0.77)
REST_DOT_DX_S = (0.1, 1.0)       # rest dot: left edge this far right of the rest's box (summer p54: 0.65 s) ...
REST_DOT_DY_S = 0.5              # ... its centre within this of the rest's centre height (0.23 s above)
REST_DOT_SIZE_S = (0.08, 0.45)   # ... and of this size (summer p54: oval 0.37 x 0.26 s)
HEAD_ABOVE_S = 0.5               # heads are searched up to this above the top line
HEAD_MIN_PX = 2                  # a row of the head column holds at least this many ink px (noise floor, px)
HEAD_GAP_S = 0.6                 # under-note style: no mark within this above the stem top = no head (stem-only tie)
HEAD_ON_LINE_S = 0.2             # a slash middle or X centre within this of a string line is a fret (§4.3 guard)
SLASH_LEN_S = 0.8                # slash: straight stroke this long from the stem top (mishiranu 1.1 s, dream 1.0 s)
SLASH_START_S = 0.15             # ... starting within this of the stem top
HEAD_SLASH_ANGLE = (30.0, 60.0)  # ... at this angle from horizontal (measured 30-55: dream, mishiranu; §4.3: 30-70,
                                 # but a digit stack edge holds a 70 deg ray, summer t=21 s)
SLASH_FILL = 0.85                # ... inked over this fraction of its length
X_ABOVE_S = 0.4                  # muted X: centre up to this above the stem top (dream: <= 0.35 s) ...
X_BELOW_S = 0.5                  # ... or this below it (an X drawn over the stem's end)
X_DX_S = 0.5                     # ... within this of the stem in x (X centres are not on the stem, dream t=113 s)
X_ARM_S = 0.2                    # ... four diagonal arms this long
X_FILL = 0.7                     # ... each inked over this fraction
DIGIT_HEIGHT_S = (0.6, 1.05)     # ... and not inside a digit (this tall, centred on a line; §4.3 pre-filter)
REST_BAND_S = 0.5                # rests are searched in the staff +- this
REST_CLEF_ZONE_S = 2.5           # ... right of the staff start + this (TAB clef letters, survey §10.0: 1.2-1.3 s tall)
REST_STEM_GAP_S = 0.15           # ... and this far from stems
REST_STEM_TOP_S = 0.2            # ... and from stem top ends
REST_CROSS_S = 0.1               # a line pixel with ink this far above and below belongs to a crossing mark
REST_BLOCK_FILL = 0.8            # whole/half rest: a solid bar ...
REST_BLOCK_W_S = (0.5, 1.3)      # ... this wide
REST_BLOCK_H_S = (0.2, 0.6)      # ... and this tall
REST_ON_LINE_S = 0.15            # ... hanging from (whole) or sitting on (half) a line within this
REST_H_S = (1.0, 2.6)            # flag/zigzag rests: this tall (8th 1.16-1.19 s, quarter 1.79 s, 16th 1.83 s)
REST_W_S = (0.45, 1.1)           # ... this wide
REST_FILL = (0.3, 0.65)          # ... this bounding-box fill (tie arcs and slashes are <= 0.25)
REST_STROKE_S = 0.24             # ... with a stroke at least this thick (rests 0.28-0.4 s, digit fragments ~0.16 s)
REST_CENTRE_S = (1.0, 4.0)       # ... centred this far below the top line (seen: 1.64-2.47 s)
REST_WIDEN = 1.3                 # ... bottom quarter this much wider than the top one = quarter rest
REST_TAPER = 0.6                 # ... bottom quarter narrower than this x the top = flagged rest (8th/16th)
REST_16_H_S = 1.5                # ... flagged rests this tall or more are 16ths
DIGIT_OPEN_S = 0.09              # digits are found after an opening this wide (thin tie arcs fall off)

# --- Text and annotations (ADR 0005): chord names, stroke marks, time signatures, capo/tempo/tuning
CHORD_TOP_K = 3                 # labels tried per character in grammar-constrained decoding (ADR 0005 §3)
TEXT_STAFF_MARGIN_S = 0.6       # text candidates lie outside each staff +- this (TAB s; 5-line staff: its own spacing)
RHYTHM_BAND_S = 2.5             # ... and outside the rhythm band (stems and beams) this far below the bottom TAB line
TEXT_MIN_S = 0.15               # components smaller than this in both directions are specks, not characters
TEXT_X_OVERLAP = 0.5            # stacked components overlapping this much in x are one character ('i', 'j') ...
TEXT_DOT_GAP_S = 0.3            # ... when at most this far apart vertically
TEXT_Y_OVERLAP = 0.5            # boxes overlapping this much of the shorter one in y are on one text line
TEXT_WORD_GAP = 0.4             # a gap of this x the line's median character height separates words
CHORD_BAND_S = 6.0              # chord names lie within this above the top TAB line (§4.5)
NAMES_LINE_ASPECT = 8.0         # over a 5-line staff, a band component this x wider than tall is a line (volta
                                # bracket, slur), never a character (a whole touching chord name is <= 6 x)
CHAR_H_S = (0.5, 1.8)           # chord-name characters: component height range (dream's clipped bold italic: 1.1-1.3 s)
STROKE_H_S = (0.6, 1.6)         # pick-stroke marks: component height (ADR 0005 §6) ...
STROKE_ABOVE_S = 3.0            # ... centred within this above the top TAB line (mishiranu 0.96-2.4 s, marlboro 2.6) ...
STROKE_WORD_GAP_S = 0.6         # ... a candidate with another glyph this close on its line is a letter of a word
STROKE_BELOW_S = (2.5, 6.0)     # ... or this far below the bottom line, beyond the stem tips (summer 4.0-5.0 s)
CHAR_W_RATIO = 0.65             # chord-character width as a share of the line height when no narrow character gives it
CHAR_SPLIT_W = 1.3              # ... a component wider than this x that is also tried as touching characters
CHORD_JOIN_GAP = 1.0            # a non-root word within this x the character height after a chord continues it
CHORD_MAX_CHARS = 8             # a chord name has at most this many characters ('G#dim7', 'Gsus4/B'); longer words are text
SPLIT_MARGIN = 0.2              # a touching pair is cut between this and 1 - this of its width
STROKE_X_S = 0.6                # ... within this of an event x, attached to the nearest event
SHORT_PAGE_RATIO = 0.6          # a page shown < this x its bars' time: the video may jump (WARNING)
WIDE_BAR_TOL = 0.25             # a wide bar's page lasting its beats' time within this ratio: silent
SPACING_NOTICE_SHARE = 0.8      # this share of a video's bars in spacing mode: one notice, not a WARNING per bar
CHORD_LEAD_S = 0.5              # a chord name belongs to the first event at or after its left edge, or up to this
                                # (s) left of it (a name starting a little right of its note's centre)
STROKE_WARN = 0.6               # an uncertain stroke mark is WARNed when its best score reaches this
TIME_SIG_WINDOW_S = 4.0         # time signatures lie in the first this of a bar (after the TAB clef) ...
TIME_SIG_H_S = (0.9, 2.2)       # ... as two stacked digits this tall (in their own staff's spacing)
LINE_RUN_S = 1.5                # horizontal runs longer than this on a line row are the staff line
TIME_SIG_MIN_ASPECT = 0.35      # ... each at least this x as wide as tall (stems and barline pieces are thinner)
TIME_SIG_CUT = 0.2              # two touching time-signature digits are cut within this x the height of the middle
META_NUMBER_REACH = 8           # capo/tempo: the number is within this many characters after its keyword
META_DIGIT_H = 0.75                  # digits split from a tempo number are at least this x the number's tallest piece
TEMPO_MARK_MIN = 0.75           # a metronome mark '♩=N' whose note symbol is not confident counts when it and
                                # every digit score >= this (light's bold serif: 0.76-0.80) behind a confident '='
TEXT_LINE_H = (4.0, 2.0)        # ... no more than [1] x the line's median height, and the line no more than [0] x the box's
TEXT_UNJOIN_S = 2.0             # text components taller than this are opened by TEXT_OPEN_S (thin video lines)
TEXT_OPEN_S = 0.11              # ... which removes strokes thinner than this; character strokes survive
ITALIC_SHEAR = 0.2              # touching italic characters are also cut after this deskew (dream: bold italic)
TOP_CACHE_MAX = 20000           # cached crop readings (cleared when full)
SPLIT_CUTS = 6                  # ... trying the cuts at this many least-ink local column minima per level
TECHNIQUE_REACH_S = 1.5         # a rejected word this close above the top line is a technique mark (H, P), not text
NOTATION_REACH = 4.0            # a 5-line staff's ledger lines and stems reach this many of its spacings above it
BAR_NO_BAND_S = 3.0             # printed bar numbers lie within this above the top line of the system's top staff
BAR_NO_H_S = (0.25, 1.6)        # ... their digits this tall (in that staff's spacing) ...
BAR_NO_X_S = 1.5                # ... starting within this of a bar's left edge
TEXT_DOT_MAX_S = 0.35           # ... the dot (or '=' bar) is at most this tall
TIME_SIG_WARN = 0.7             # an uncertain time signature is WARNed when every digit scores at least this
META_TEXT_PAGES = 3             # capo/tempo/tuning text is read on the screens and this many first TAB pages
META_STABLE_RATIO = 0.85        # stable overlay ink: brightness >= this x its 99.5th percentile
META_RUN_PAGES = 10             # the static overlay is taken over this many first TAB pages ...
META_RUN_FRAMES = 8             # ... from this many frames spread over them
TIME_SIG_DIGIT_MIN = 1.15       # ... each time-signature digit at least this tall (frets: <= DIGIT_H_S[1]) ...
TIME_SIG_STACK_MIN = 2.4        # ... the stack at least this tall ...
TIME_SIG_CENTRE_TOL = 0.6       # ... and centred on the staff within this (all in the staff's spacing)
TUNING_LINE_MIN = 4             # a chord line of at least this many bare root letters is a tuning line
TUNING_GAP = 3.0                # ... whose words are closer than this x the line height
BRACKET_W = 1.5                 # a stroke this x the word height beyond a number above it is a bracket
BAR_NO_STYLE_TOL = 0.5          # bar numbers of a video share one offset / height within this (spacings)
BAR_NO_STYLE_MIN = 3            # ... and a video prints bar numbers only with at least this many such
CLIP_MIN = 3                    # this many marks cut at one height by the frame top: a clipped chord line
STROKE_STYLE_MIN = 10           # a video draws stroke marks with at least this many confident ones ...
STROKE_STYLE_TOL = 0.5          # ... at one side and offset (+- this, s) ...
STROKE_STYLE_PAGES = 2          # ... on at least this many pages
MASK_CACHE = 4                  # text masks kept (the images of the last pages read)
CHORD_CACHE = 512               # chord passes kept (small; per page image and system, WP7 7.5)
CLIP_BASELINE_S = 0.15          # marks cut by the frame top whose bottoms agree within this form one clipped line
DOT_MAX_ASPECT = 1.5            # a period is compact: at most this long for its width ...
DOT_MIN_FILL = 0.6              # ... and filling at least this of its box

# --- Rhythm resolution (WP5b, rhythm.py; ADR 0004 §2/§3, architecture §4.4): in 16ths, beats or ratios
METER_MIN_BARS = 5               # meter vote: at least this many fully marked bars ...
METER_AGREE = 0.6                # ... of which this share sums to the same meter
SPACING_TOL = 0.15               # a bar's px per 16th within this of the video's unit u matches it
SPACING_LINEAR = 0.75            # u is used only if this share of the summing bars matches it (linear spacing)
MAX_EDITS = 2                    # ADR 0004 §3c: at most this many single-step edits per bar
MAX_UNMARKED = 3                 # ADR 0004 §3b: at most this many unmarked events are solved for, else spacing mode
GRID_MIN_SHARE = 0.05           # spacing mode: the column grid is the smallest gap shared by this share of all gaps
GROUP_MATCH = 0.8                # 12/8 vs 6/4: a note pattern repeats when this share of its columns recur
LONG_GAP = 1.25                  # ... a gap this many times the bar's usual one accents the column after it

# --- Standard-staff durations (WP5c, architecture §4.4): in line spacings of the 5-line staff (sn), not the TAB's
NOTE_REACH_S = 4.5              # notation band: from this far above the 5-line staff down to the TAB
NOTE_TAB_GAP_S = 0.3            # ... ending this many TAB spacings above the TAB's top line
NOTE_STEM_MIN_S = 1.5           # a stem: vertical ink at least this tall (a beamed pair's head can sit near the beam)
NOTE_STEM_MAX_W_S = 0.35        # ... and at most this wide: stems print up to 0.30 (I See The Light: 5 px at 16.4);
#                                 chord-name strokes (0.36) and stacked chord heads (0.4+) stay out
NOTE_HEAD_DX_S = 0.62           # head centre this far beside its stem (left of an up-stem, right of a down-stem)
NOTE_HEAD_BOX_S = (1.3, 0.9)    # (w, h) box beside a stem end where a head is looked for
NOTE_HEAD_MIN_FILL = 0.25       # ... ink share of that box for a head to be there
NOTE_CENTRE_S = (0.22, 0.18)    # half-size (x, y) of the head's centre box
NOTE_FILLED = 0.7               # centre ink share of a filled head (a hollow one, even crossed by a line, is lower)
NOTE_BEAM_REACH_S = 1.4         # beams/flags lie within this of the stem's tip
NOTE_BEAM_STRIP_S = 0.5         # ... in a strip this wide beside the stem
NOTE_BEAM_FILL = 0.6            # ... a row is beam ink when this share of the strip is ink
NOTE_BEAM_MIN_S = 0.3           # ... in runs at least this thick (ledger lines are thinner)
NOTE_DOT_DX_S = (0.8, 1.9)      # an augmentation dot: right of the head centre by this
NOTE_DOT_DY_S = 1.1             # ... within this above or below it (a chord's dot can sit a space above the head
#                                 at its stem end: I See The Light p5)
NOTE_DOT_SIZE_S = (0.2, 0.7)    # ... a whole component this wide and tall
NOTE_RUN_REMOVE_S = 1.5        # head-end test: horizontal runs this long (staff/ledger lines, beams) removed ...
NOTE_HEAD_EXTENT_S = (0.8, 1.6)  # ... a head's ink then reaches this far beside the stem (a flag less, a beam end nothing)
NOTE_HEAD_GAP_S = 0.15          # ... contiguous from the stem (a dot after a gap this wide is not the head)
NOTE_HEAD_ROWS_S = 0.35         # ... in the rows this close to the stem end
NOTE_HEAD_RETRY_S = 0.45        # head tests failing at the stem end are retried this far towards the stem (the end
#                                 overshoots the head onto a line, where other ink - a ledger line, a neighbouring
#                                 head - reaches too far)
NOTE_HEAD_ABOVE_S = 2.25        # no head this far above the staff's top line: chord-name letters and beam corners sit
#                                 there (I See The Light: 2.5-4.6). A C6 on two ledger lines (2.0, INTERSTELLAR p21) is
#                                 kept; a real note higher (D6 up) is lost and its bar falls back to spacing
NOTE_COLUMN_S = 0.8             # a head belongs to the TAB event within this of its x

# --- Diamond noteheads over a parenthesised fret (WP5, harmonics printed "(n)"): head shape in the staff's spacing sn
SHAPE_RUN_S = 1.5               # vertical runs (stems) and horizontal runs (staff/ledger lines) this long are removed
SHAPE_HALF_S = 0.8              # the head blob is looked for within this above/below the head centre
SHAPE_ENDS = 0.2                # pointedness: mean height of the outer 20 % columns (left + right) / head height
SHAPE_SIZE_S = ((0.9, 1.6), (0.6, 1.3))  # a head's (width, height) range (interstellar diamonds 1.2 x 0.8-1.1)
DIAMOND_MAX = 0.45              # pointedness <= this: a diamond (interstellar heads: diamonds 0.33-0.41, ovals >= 0.56)
OVAL_MIN = 0.52                 # pointedness >= this: not a diamond; between the two: unsure ([note] WARNING)

# --- Tuning phrase re-read with the 'tune' glyph group (WP6; chauchau "Tune down 1/2 step"), in line heights h
TUNE_MIN_BOXES = 5              # a text line with at least this many components is tried
TUNE_CLUSTER_GAP = 2.0          # a blank of this x h ends a phrase candidate (the title beside chauchau's tuning block)
TUNE_CHAR_W = (0.2, 1.8)        # a character's ink is this wide ('l' .. 'w', touching serif letters are cut apart)
TUNE_SPACE = 2.0                # ... with at most this much blank inside its span (a word space)
TUNE_MEAN_MIN = 0.75            # accepted: mean expected-letter score >= this (chauchau held-out frames 0.91-0.96,
TUNE_CHAR_MIN = 0.5             # ... letters >= 0.71) and every letter >= this; chauchau's other lines <= 0.62 / 0.38
TUNE_EDGE = 0.3                 # a phrase's first / last letter is within this x h of its run's ends (cr-final M2)

# --- Fermata above the TAB (WP8; chauchau bar 120: an arc with a dot under it, one 1.69 x 0.92 s text box), in s
FERMATA_REACH_S = 4.0           # looked for within this above the top line
FERMATA_W_S = (1.2, 2.4)        # box width range
FERMATA_H_S = (0.6, 1.3)        # box height range
FERMATA_DOT_S = 0.45            # the dot is at most this wide and tall, centred within FERMATA_DOT_X of the box width
FERMATA_DOT_X = 0.15
FERMATA_X_S = 1.0               # the event it holds is within this of its centre (chauchau 0.0 s)

# --- Hairpin below the TAB (WP8; chauchau bars 16/40/56: one 18.8 x 1.5 s component 3.2 s under the bottom line), in s
HAIRPIN_REACH_S = 6.0           # looked for within this below the bottom line
HAIRPIN_W_S = 4.0               # at least this long (an accent '>' is about 1 s)
HAIRPIN_H_S = (0.5, 2.5)        # its opening is this tall
HAIRPIN_FIT_PX = 1.5            # each of its two lines is straight: rms distance from a fitted line <= this (ties curve)
HAIRPIN_TIP = 0.35              # the closed end is at most this x the opening tall (the lines meet)
HAIRPIN_PAD_S = 0.5             # the events within its x extent +- this get it
HAIRPIN_OPEN = 0.8              # two straight lines that diverge to this at the narrow end: a hairpin part (warned)
HAIRPIN_LINE_S = 0.25           # ... each at most this thick (a beam is thicker)

# --- Hammer-on / pull-off above the TAB (WP8; chauchau bars 80/84: 'P' 1.8 s above the top line over a 1.7 x 0.7 s arc)
HOPO_REACH_S = 3.5              # letter and arc lie within this above the top line
HOPO_ARC_W_S = (0.8, 3.5)       # arc width range
HOPO_ARC_H_S = (0.25, 1.0)      # arc height range
HOPO_LETTER_GAP_S = 1.5         # the letter's bottom is within this above the arc's top, centred within ...
HOPO_LETTER_X_S = 0.6           # ... this of the arc's centre
HOPO_END_S = 0.8                # each arc end is within this of the note it joins
# ... "H P over 0 (1) 0" (ADR 0008; marlboro bars 3/7): a flat arc whose ends touch the top line, a letter on each side
HOPO_LOW_ARC_H_S = (0.2, 0.6)   # low arc height once the line rows are cut (about 0.29 s)
HOPO_LOW_END = 0.35             # its bottom row has ink only within this x its width of each end
HOPO_LOW_RISE = 0.5             # its middle top is at least this x its height above the top of each outer tenth
GRACE_H_S = (0.45, 0.6)         # small grace fret between two same-string notes (0.53-0.56 s; a full digit >= 0.6)
GRACE_VALUE = 32                # written as an on-beat 32nd grace (no stem is printed)

# --- Slide into a note (WP8; chauchau: a 0.8 x 0.8 s '/' 1.1 s left of the fret it slides into), in s
SLIDE_LEN_S = (0.5, 1.6)        # the stroke is this long
SLIDE_ANGLE = (25.0, 70.0)      # ... at this angle to the line (degrees; a fret digit is no straight stroke)
SLIDE_FIT_S = 0.12              # ... and straight: rms distance of its ink from the fitted line <= this
SLIDE_X_S = 1.5                 # the note it slides into is within this right of it, on the nearest string

# --- Strum / arpeggio arrow drawn inside the TAB staff (WP7, chauchau bar 120), in the TAB's string spacing s
ARROW_STRINGS = 4               # its line crosses at least this many string lines (3 gaps; a '1' or a tie is shorter)
ARROW_OUT_S = 1.6               # ... ends within this of the outer lines (marlboro head tip 1.33 s; a stem runs on: 2+ s)
ARROW_LEAVE_S = 0.2             # ... and passes the top or bottom line by at least this at one end (a barline does not)
ARROW_HEAD_S = 1.2              # the head is looked for in the rows this close to an end (chauchau head 0.75 s tall)
ARROW_HEAD_W_S = (0.45, 1.0)    # a head row is this wide (chauchau 0.67 s; a beam or a digit touching it is wider)
ARROW_LINE_S = 0.08             # string-line rows this close to a line are skipped in an end (marlboro lines 0.13 s thick)
ARROW_SHAFT_W_S = 0.3           # ... and its shaft is at most this wide (marlboro 0.16-0.22 s; a wavy arpeggio line 0.36 s)
ARROW_X_S = 1.5                 # the chord it strums starts within this to its right (chauchau 0.8 s)

