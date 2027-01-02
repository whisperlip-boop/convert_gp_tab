# ADR 0008: A grace note rides on the event it precedes

Numbered 0008 because the code already cites ADRs 0002-0007 (not committed).

## Context
The marlboro figure "0 H (1) P 0" has a small stemless fret between two 16ths (truth: OnBeat 32nd grace). Rhythm
comes from stems: `stems.event_marks` gives each event the nearest stem, one stem to one event (stems.py:1092-1167).

## Decision
The grace is `RawEvent.grace` (a RawNote) on the event right after it, never its own RawEvent. `rhythm._beats` writes
it as `Beat(grace=True, value=32)` immediately before that event's beat. Bar sums exclude grace beats. The grace is
written only when the H/P chain under an arc confirms it. Otherwise the settle step restores today's output.

## Alternatives
- **Grace as its own RawEvent with a fixed value.** It would steal a neighbour's stem or read as a whole-bar
  contradiction (stems.py:1127, 1153). Every bar-sum consumer (`_resolve`, `_vote_sums`, tape `_fits`) would then
  need a grace exemption. Rejected.
- **Lower DIGIT_H_S / TEXT_STAFF_MARGIN_S globally.** This would create false frets from line remnants and break text
  reading on every sample. Rejected by the CEO.
- **Keep warn_marks before annotation and accept a false "not converted" for the confirmed grace.** Rejected: it
  would report a written note as lost.

## Consequences
The model gains one field on Beat and two on RawEvent. `warn_marks` moves after `_annotate`, so only the log order
changes. Tape mode does not add the grace to `tape._reading`, so it never raises a "read differently" WARNING.
Instead `_cross_check` keeps the view with more graces, both when the readings are equal and in the rank. Any future
figure with more than one grace, or with full-size middle notes under one arc, needs a new
design.
