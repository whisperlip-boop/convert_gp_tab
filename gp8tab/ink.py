"""Polarity-normalised grey and the ink mask (architecture §4.2): notation pixels by local contrast, any background."""
import logging

import cv2
import numpy as np

from . import layout

log = logging.getLogger(__name__)

POLARITIES = ("light", "dark")      # light = light ink on a dark background


def normalise(gray: np.ndarray, polarity: str) -> np.ndarray:
    """Grey image in which ink is bright, whatever the video's polarity."""
    if polarity not in POLARITIES:
        raise ValueError(f"unknown polarity {polarity!r}")
    return gray if polarity == "light" else 255 - gray


def odd(n: float) -> int:
    """Nearest odd integer >= 1 (morphology kernel size)."""
    k = max(1, int(round(n)))
    return k if k % 2 else k + 1


def ink_mask(image: np.ndarray, polarity: str, s: float) -> np.ndarray:
    """Notation ink of one frame.

    contrast = top-hat of the normalised grey with a square of side s; ink = contrast >= max(INK_MIN, INK_LINE_RATIO * c_line)
    and saturation <= max(INK_SAT_MAX, median saturation in a 3 s window), where c_line is the median contrast on the frame's
    staff-line rows. Smooth or wide background structures (live video, panels) have no top-hat response; coloured ones
    are more saturated than their surroundings. The background term is needed because chroma subsampling gives a
    1-px white line over coloured video the background's saturation (summer edge line: S 43-62). Dark ink is tested by
    chroma <= max(INK_DARK_CHROMA_MAX, that median) instead of saturation.

    Args:
        image: BGR frame.
        polarity: "light" or "dark".
        s: Line spacing of the TAB staff, px.

    Returns:
        Boolean mask, same height and width as the image.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = normalise(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), polarity)
    k = odd(s)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((k, k), np.uint8))
    threshold = max(layout.INK_MIN, layout.INK_LINE_RATIO * _line_contrast(contrast))
    sat = np.ascontiguousarray(hsv[..., 1])
    background = np.maximum(_background(sat, s), layout.INK_SAT_MAX)
    if polarity == "dark":
        # S = chroma / V rises to 255 as dark ink nears black although the ink adds no colour to the page: judge it by
        # its chroma (max - min) instead
        sat = cv2.subtract(hsv[..., 2], image.min(axis=2))
        background = np.maximum(background, layout.INK_DARK_CHROMA_MAX)
    return (contrast >= threshold) & (sat <= background)


def _background(sat: np.ndarray, s: float) -> np.ndarray:
    """Median saturation over an INK_SAT_WINDOW_S window, computed at a reduced scale where the window is ~5 px
    (OpenCV's fast median path); a full-size median costs 2-4 ms even on the reduced scan frames (WP2)."""
    h, w = sat.shape
    q = max(1, min(int(round(layout.INK_SAT_WINDOW_S * s / 5)), h, w))
    small = cv2.resize(sat[:h // q * q, :w // q * q], (w // q, h // q), interpolation=cv2.INTER_AREA)
    median = cv2.medianBlur(small, odd(layout.INK_SAT_WINDOW_S * s / q))
    return cv2.resize(median, (w, h), interpolation=cv2.INTER_LINEAR)


def _line_contrast(contrast: np.ndarray) -> float:
    """Median contrast on staff-line pixels: rows where the contrast is high over LINE_MIN_W of the width."""
    strong = contrast >= layout.INK_MIN
    rows = strong.sum(axis=1) >= layout.LINE_MIN_W * contrast.shape[1]
    if not rows.any():
        return 0.0
    return float(np.median(contrast[rows][strong[rows]]))
