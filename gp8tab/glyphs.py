"""Glyph classification by normalised cross-correlation (ADR 0002).

Frets: the multi-font reference set GLYPH_DIR/fret.npz (synthetic renders + labelled real crops, built by
tools/build_glyphs.py) with match(), match_among() and the per-video consensus(); a match is confident, uncertain but
readable, or below the floor (layout.MATCH_MIN / MATCH_MARGIN / MATCH_FLOOR).

The other groups (rest, chord, stroke, meta, meter) are reference sets of the same form. Real crops for the tools
live in folders named by label, except that single lowercase letters use 'lc_<c>' (Windows folder names are
case-insensitive, and the chord group needs both 'm' and 'M').
"""
import logging
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from . import layout

log = logging.getLogger(__name__)


class TemplateError(Exception):
    """Glyph templates are missing or unreadable."""


def label_from_folder(name: str) -> str:
    return name[3:] if name.startswith("lc_") else name


def folder_from_label(label: str) -> str:
    return f"lc_{label}" if len(label) == 1 and label.islower() else label


def normalize(crop: np.ndarray) -> np.ndarray:
    """Binary crop -> zero-mean unit-norm vector at TEMPLATE_SIZE, aspect ratio preserved by padding."""
    tw, th = layout.TEMPLATE_SIZE
    if crop.size == 0:
        return np.zeros(tw * th, np.float32)    # correlates 0 with everything -> unreadable
    h, w = crop.shape
    # pad to the template aspect so thin glyphs such as '(' stay thin
    ch, cw = max(h, int(np.ceil(w * th / tw))), max(w, int(np.ceil(h * tw / th)))
    canvas = np.zeros((ch, cw), np.float32)
    y0, x0 = (ch - h) // 2, (cw - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = crop > 0
    v = cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_AREA).ravel()
    v -= v.mean()
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def read_png(path: Path) -> np.ndarray:
    """Read a grayscale PNG from a path that may contain non-ASCII characters."""
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise TemplateError(f"Cannot read glyph template {path}")
    return img


@dataclass(frozen=True)
class Match:
    """Best and runner-up label of a crop against a reference set.

    Three cases: `confident`; uncertain but `readable` (best guess + WARNING); not `readable` (dropped + WARNING).
    `cluster` is the consensus cluster index (-1 before consensus).
    """
    label: str
    score: float
    runner_up: str
    runner_score: float
    cluster: int = -1

    @property
    def confident(self) -> bool:
        return self.score >= layout.MATCH_MIN and self.score - self.runner_score >= layout.MATCH_MARGIN

    @property
    def readable(self) -> bool:
        return self.score >= layout.MATCH_FLOOR


@dataclass(frozen=True)
class References:
    """A reference set sorted by label: `labels[i]` owns rows `starts[i]:starts[i+1]` of `vectors`."""
    labels: tuple[str, ...]
    starts: np.ndarray      # int, len(labels) + 1
    vectors: np.ndarray     # float32, one normalised vector per row
    sources: np.ndarray     # str, font family or video of each row (leave-one-out tests)


def make_references(labels: np.ndarray, vectors: np.ndarray, sources: np.ndarray) -> References:
    """Sort rows by label and index the label boundaries."""
    order = np.argsort(labels, kind="stable")
    labels, vectors, sources = labels[order], vectors[order].astype(np.float32), sources[order]
    names, starts = np.unique(labels, return_index=True)
    return References(tuple(str(n) for n in names), np.append(starts, len(labels)), vectors, sources)


def reference_path(group: str) -> Path:
    return layout.GLYPH_DIR / f"{group}.npz"


@cache
def references(group: str) -> References:
    """The multi-font reference set of a group.

    Raises:
        TemplateError: The .npz is missing, unreadable or empty.
    """
    path = reference_path(group)
    try:
        with np.load(path, allow_pickle=False) as z:
            refs = make_references(z["labels"], z["vectors"], z["sources"])
    except (OSError, KeyError, ValueError) as e:
        raise TemplateError(f"Cannot read glyph references {path}: {e}") from e
    if len(refs.vectors) == 0 or refs.vectors.shape[1] != int(np.prod(layout.TEMPLATE_SIZE)):
        raise TemplateError(f"Glyph references {path} are empty or of the wrong size {refs.vectors.shape}")
    log.info("Loaded %d '%s' references (%d labels) from %s", len(refs.vectors), group, len(refs.labels), path.name)
    return refs


def label_scores(vectors: np.ndarray, refs: References) -> np.ndarray:
    """Best correlation per label: (n crops, n labels), columns in `refs.labels` order. Scored SCORE_BLOCK crops at a
    time: the full crops x references product of a video's consensus was ~215 MB (Gate 3 M3)."""
    vectors = np.atleast_2d(vectors).astype(np.float32)
    out = np.empty((len(vectors), len(refs.labels)), np.float32)
    for a in range(0, len(vectors), layout.SCORE_BLOCK):
        sims = vectors[a:a + layout.SCORE_BLOCK] @ refs.vectors.T
        out[a:a + layout.SCORE_BLOCK] = np.maximum.reduceat(sims, refs.starts[:-1], axis=1)
    return out


def _best_two(row: np.ndarray, labels: tuple[str, ...], exclude: int = -1, cluster: int = -1) -> Match:
    """Match from one row of label scores; `exclude` forces that column to be the winner (consensus vote)."""
    order = np.argsort(row)[::-1]
    win = exclude if exclude >= 0 else int(order[0])
    others = [int(j) for j in order if j != win]
    if not others:
        return Match(labels[win], float(row[win]), "", -1.0, cluster)
    return Match(labels[win], float(row[win]), labels[others[0]], float(row[others[0]]), cluster)


def match_vectors(vectors: np.ndarray, refs: References) -> list[Match]:
    """Match normalised vectors (one per row) against a reference set."""
    return [_best_two(row, refs.labels) for row in label_scores(vectors, refs)]


def match_among(crop: np.ndarray, group: str, labels: set[str]) -> Match:
    """Best of `labels` only; the runner-up is the best label outside them if that scores higher (so the result is
    not confident), else the next of `labels`.

    Raises:
        TemplateError: The group's reference set cannot be loaded.
        ValueError: None of `labels` is in the group.
    """
    refs = references(group)
    row = label_scores(normalize(crop)[None], refs)[0]
    inside = [j for j, label in enumerate(refs.labels) if label in labels]
    if not inside:
        raise ValueError(f"none of {sorted(labels)} in group '{group}'")
    order = sorted(inside, key=lambda j: -row[j])
    win = order[0]
    outside = [j for j in range(len(refs.labels)) if j not in inside]
    rival = max(outside, key=lambda j: row[j]) if outside else -1
    if rival >= 0 and row[rival] > row[win]:
        return Match(refs.labels[win], float(row[win]), refs.labels[rival], float(row[rival]))
    if len(order) > 1:
        return Match(refs.labels[win], float(row[win]), refs.labels[order[1]], float(row[order[1]]))
    return Match(refs.labels[win], float(row[win]), "", -1.0)


def match(crop: np.ndarray, group: str) -> Match:
    """Classify one binary crop against the group's multi-font references.

    Args:
        crop: Binary glyph image (nonzero = ink), tightly cropped.
        group: Reference group, e.g. 'fret'.

    Returns:
        Best label with score and runner-up.

    Raises:
        TemplateError: The group's reference set cannot be loaded.
    """
    return match_vectors(normalize(crop)[None], references(group))[0]


def cluster(vectors: np.ndarray, threshold: float = layout.CLUSTER_MIN) -> np.ndarray:
    """Greedy clustering in input order: a row joins the most similar earlier representative if >= threshold.

    Returns:
        Cluster index per row.
    """
    ids = np.empty(len(vectors), int)
    reps: list[np.ndarray] = []
    rep_mat = np.empty((0, vectors.shape[1]), np.float32)
    for i, v in enumerate(vectors):
        sims = rep_mat @ v
        if sims.size and sims.max() >= threshold:
            ids[i] = int(np.argmax(sims))
        else:
            ids[i] = len(reps)
            reps.append(v)
            rep_mat = np.stack(reps)
    return ids


def consensus(crops: list[np.ndarray], matches: list[Match], group: str, where: list[str] | None = None,
              quiet: list[bool] | None = None) -> list[Match]:
    """Per-video font adaptation (ADR 0002 §4): every member of a cluster of near-identical crops gets one label.

    The cluster label is the score-weighted majority of the members' first-pass labels. Its score and runner-up
    are the members' mean per-label scores, so a cluster is confident only if the mean scores pass the
    confidence rule; an uncertain cluster is logged once as a WARNING listing its members' locations.

    Args:
        crops: Binary crops of one video and one group.
        matches: First-pass `match()` results of the same crops.
        group: Reference group name.
        where: Location text of each crop for the WARNING (architecture §4.3); member indices if None.
        quiet: Crops whose caller reports them itself; a cluster of only such crops logs no WARNING (DEBUG).

    Returns:
        One Match per crop, `cluster` set.

    Raises:
        ValueError: crops, matches (and where) differ in length.
        TemplateError: The group's reference set cannot be loaded.
    """
    if len(crops) != len(matches) or (where is not None and len(where) != len(crops)):
        raise ValueError(f"{len(crops)} crops but {len(matches)} matches / {len(where or [])} locations")
    if not crops:
        return []
    refs = references(group)
    vecs = np.stack([normalize(c) for c in crops])
    per_label = label_scores(vecs, refs)
    ids = cluster(vecs)
    col = {label: j for j, label in enumerate(refs.labels)}
    out: list[Match] = [matches[0]] * len(crops)
    for k in range(int(ids.max()) + 1):
        members = np.flatnonzero(ids == k)
        votes = np.zeros(len(refs.labels))
        for i in members:
            votes[col[matches[i].label]] += max(matches[i].score, 0.0)
        mean = per_label[members].mean(axis=0)
        m = _best_two(mean, refs.labels, int(np.argmax(votes)) if votes.any() else -1, k)
        for i in members:
            out[i] = m
        if m.confident:
            log.info("'%s' cluster %d: %d crops -> '%s' (%.2f, runner-up '%s' %.2f)",
                     group, k, len(members), m.label, m.score, m.runner_up, m.runner_score)
        else:
            places = members.tolist() if where is None else "; ".join(where[i] for i in members)
            level = logging.DEBUG if quiet is not None and all(quiet[i] for i in members) else logging.WARNING
            log.log(level, "'%s' cluster %d uncertain: %d crops -> '%s' (%.2f, runner-up '%s' %.2f) at %s",
                        group, k, len(members), m.label, m.score, m.runner_up, m.runner_score, places)
    return out
