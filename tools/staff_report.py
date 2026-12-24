"""Staff geometry per sampled frame of a video (WP1 acceptance, architecture §8).

    python tools/staff_report.py <video> [--times T ...]
    python tools/staff_report.py --all

Prints polarity, the TAB systems (top line y, s, x extent, bars) and any 5-line staff above for the 24 probe frames, and for
the survey's barline sample pages compares the barline x and the bar count with `analysis/video-survey.md`. Overlay PNGs go
to `analysis/staff_report/`. With --all the five Phase 1 videos plus marlboro and xmas are checked against the survey
values in SURVEY; the exit code is 1 if any check fails.
Frames are reduced to the engine's working scale k first (ADR 0006: video.probe decides k; k = 1 when the probe refuses
the video), so geometry is printed in working pixels, as the engine sees it.
"""
import argparse
import collections
import logging
import statistics
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gp8tab import layout, staff, video  # noqa: E402

log = logging.getLogger("staff_report")

PROBE_FRAMES = 24
OUT_DIR = ROOT / "analysis" / "staff_report"
SAMPLE = ROOT / "sample_data"

# Survey values (analysis/video-survey.md §8 and §n.2/§n.3): polarity, TAB s, 5-line staff s,
# sample pages {t: (barline x, bars)}. xmas: TAB only on the excerpt frames (t≈5 s, ≈131 s).
SURVEY = {
    "summer": dict(path=ROOT / "Summer time [サマータイム].mp4", polarity="light", s=35.2, notation=None,
                   pages={62: ([143.5, 985.0, 1809, 1826.5], 2), 123: ([144.0, 985.5, 1826.5], 2),
                          184: ([144.0, 985.0, 1826.5], 2)}),
    "interstellar": dict(path=SAMPLE / "Hans Zimmer - INTERSTELLAR.mp4", polarity="dark", s=25.4, notation=17.0,
                         pages={74: ([89, 582, 998, 1414, 1830], 4), 148: ([89, 1031, 1830], 2),
                                222: ([89, 492.5, 819, 1145, 1472, 1821], 5)}),
    "mishiranu": dict(path=SAMPLE / "スピッツ - 見知らぬ糸.mp4", polarity="light", s=34.4, notation=None,
                      pages={61: ([77.5, 944.0, 1815.0], 2), 122: ([77.5, 947.0, 1818.0], 2),
                             183: ([77.5, 944.0, 1818.0], 2)}),
    "dream": dict(path=SAMPLE / "꿈꾸던 어른이 되었나요.mp4", polarity="dark", s=28.9, notation=None,
                  pages={35: ([147, 634, 1026, 1405, 1826], 4), 63: ([147.5, 277.5, 688.5, 1073.5, 1440.5, 1827.5], 4),
                         91: ([147.5, 277.5, 688.5, 1073.5, 1440.5, 1827.5], 4)}),
    "chauchau": dict(path=SAMPLE / "델리스파이스 - 챠우챠우 (너의 목소리가 들려).mp4", polarity="light", s=20.75,
                     notation=None, pages={68: ([84.5, 572, 993, 1414, 1834.5], 4),
                                           134: ([84.5, 549, 975, 1401, 1827], 4),
                                           200: ([84.5, 549, 975, 1401, 1827], 4)}),
    "marlboro": dict(path=SAMPLE / "tuki. - マルボロ.mp4", polarity="light", s=17.08, notation=None, pages={}),
    "xmas": dict(path=next(ROOT.glob("【★★★★☆】back number*.mp4"), ROOT / "xmas.mp4"), polarity=None, s=None,
                 notation=None, pages={}),
}
S_TOL = 0.5
# xmas TAB excerpts (survey §7: t≈5 s and ≈131 s; their durations were not measured, so the windows are generous)
XMAS_EXCERPTS = ((0.0, 15.0), (121.0, 141.0))


def read_frame(cap: cv2.VideoCapture, index: int) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    return frame if ok else None


def describe(sys_: staff.System) -> str:
    nota = f" staff5 y {sys_.notation[0]}-{sys_.notation[1]} s {sys_.notation[2]:.2f}" if sys_.notation else ""
    return (f"TAB y0 {sys_.string_y[0]:.1f} s {sys_.s:.2f} x {sys_.x0}-{sys_.x1} "
            f"bars {len(sys_.bars)} {[(a, b) for a, b in sys_.bars]}{nota}")


def overlay(image: np.ndarray, systems: list[staff.System], name: str) -> None:
    out = image.copy()
    for sy in systems:
        for y in sy.string_y:
            cv2.line(out, (sy.x0, int(round(y))), (sy.x1, int(round(y))), (0, 0, 255), 1)
        y0, y5 = int(round(sy.string_y[0])), int(round(sy.string_y[-1]))
        for a, b in sy.bars:
            cv2.rectangle(out, (a, y0), (b, y5), (0, 200, 0), 1)
        if sy.notation:
            cv2.rectangle(out, (sy.x0, sy.notation[0]), (sy.x1, sy.notation[1]), (255, 0, 0), 1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{name}.png"
    ok, buf = cv2.imencode(".png", out)
    if not ok:
        log.error("Cannot encode overlay %s", path)
        return
    buf.tofile(str(path))


def barline_check(systems: list[staff.System], expected: list[float], bars: int) -> list[str]:
    """Failures of one survey sample page: one TAB system, bar count, every survey barline x within 0.25 s of an edge."""
    if len(systems) != 1:
        return [f"{len(systems)} TAB systems"]
    sy = systems[0]
    fails = []
    if len(sy.bars) != bars:
        fails.append(f"bars {len(sy.bars)} != {bars}")
    edges = [sy.x0, sy.x1] + [x for bar in sy.bars for x in bar]
    tol = layout.BARLINE_END_S * sy.s
    for x in expected:
        d = min(abs(e - x) for e in edges)
        if d > tol:
            fails.append(f"barline x {x}: nearest edge {d:.1f} px away (> {tol:.1f})")
    return fails


def report(key: str, path: Path, times: list[float], cfg: dict | None) -> bool:
    """Print the report of one video; True if every survey check passes (or no survey values are given)."""
    try:
        k = video.probe(path).work_scale
    except video.VideoError as e:
        log.info("%s: probe refused the video (%s); frames shown at native size", key, e)
        k = 1.0
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        log.error("Cannot open video: %s", path)
        print(f"{key}: cannot open {path}")
        return False
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        print(f"== {key}: {path.name} {w}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} {fps:.3f} fps {total} frames, "
              f"working scale k {k:.3f}")
        w = int(round(w * k)) if k < 1 else w
        probe = [int((k + 0.5) * total / PROBE_FRAMES) for k in range(PROBE_FRAMES)]
        pages = {int(round(t * fps)): t for t in times}
        polarities: collections.Counter[str] = collections.Counter()
        found: dict[int, tuple[float, list[staff.System]]] = {}
        for index in sorted(set(probe) | set(pages)):
            frame = read_frame(cap, index)
            if frame is None:
                print(f"  frame {index}: not decoded")
                continue
            frame = video._work(frame, k)
            pol = staff.detect_polarity(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            systems = staff.find_systems(frame, pol) if pol else []
            if index in probe and pol:
                polarities[pol] += 1
            found[index] = (index / fps, systems)
            label = "page" if index in pages else "probe"
            print(f"  {label} frame {index} t {index / fps:6.1f}: {pol or '-'} "
                  + ("; ".join(describe(sy) for sy in systems) if systems else "no TAB system"))
            overlay(frame, systems, f"{key}_{index:05d}")
    finally:
        cap.release()

    tab = [found[i][1] for i in probe if i in found and found[i][1]]
    # survey values are native pixels: compare s / k and survey x * k (k = working scale, ADR 0006)
    s_med = statistics.median(sy.s / k for systems in tab for sy in systems) if tab else None
    multi = sum(len(systems) != 1 for systems in tab)
    pol = polarities.most_common(1)[0][0] if polarities else None
    bars = collections.Counter(len(systems[0].bars) for systems in tab if len(systems) == 1)
    print(f"  SUMMARY {key}: probe {len(probe)}, TAB found {len(tab)}, multi-system {multi}, polarity {pol}, "
          f"s {s_med if s_med is None else round(s_med, 2)}, bars/page {dict(sorted(bars.items()))}")
    if cfg is None:
        return True
    fails = []
    if cfg["s"] is None:                    # xmas: no system (all are >= LINE_MIN_W wide) except on the excerpts
        for i, (t, systems) in found.items():
            for sy in systems:
                print(f"    xmas system at t {t:.1f}: width {(sy.x1 - sy.x0) / w:.2f} W")
                if not any(a <= t <= b for a, b in XMAS_EXCERPTS):
                    fails.append(f"system at t {t:.1f} outside the TAB excerpts")
    else:
        if multi:
            fails.append(f"{multi} probe frames with more than one TAB system")
        if pol != cfg["polarity"]:
            fails.append(f"polarity {pol} != {cfg['polarity']}")
        if s_med is None or abs(s_med - cfg["s"]) > S_TOL:
            fails.append(f"s {s_med} != {cfg['s']} ±{S_TOL}")
        spread = [sy.s / k for systems in tab for sy in systems]
        if spread and (max(spread) - cfg["s"] > S_TOL or cfg["s"] - min(spread) > S_TOL):
            fails.append(f"s range {min(spread):.2f}-{max(spread):.2f} outside {cfg['s']} ±{S_TOL}")
        if cfg["notation"] is not None:
            nota = [sy.notation[2] / k for systems in tab for sy in systems if sy.notation]
            if len(nota) != len(tab) or any(abs(n - cfg["notation"]) > S_TOL for n in nota):
                fails.append(f"5-line staff on {len(nota)}/{len(tab)} TAB frames, s {sorted(set(round(n, 1) for n in nota))}")
        for index, t in pages.items():
            if t in cfg["pages"] and index in found:
                xs, n_bars = cfg["pages"][t]
                for f in barline_check(found[index][1], [x * k for x in xs], n_bars):
                    fails.append(f"t {t}: {f}")
    print(f"  CHECK {key}: " + ("ok" if not fails else "FAIL\n    " + "\n    ".join(fails)))
    return not fails


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Staff geometry per sampled frame")
    ap.add_argument("video", type=Path, nargs="?")
    ap.add_argument("--times", type=float, nargs="*", default=[], help="extra frame times (s) to report")
    ap.add_argument("--all", action="store_true", help="all survey videos, checked against the survey")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(errors="backslashreplace")
    logging.basicConfig(level=logging.WARNING)
    if args.all:
        ok = True
        for key, cfg in SURVEY.items():
            ok &= report(key, cfg["path"], list(cfg["pages"]), cfg)
        return 0 if ok else 1
    if args.video is None:
        ap.error("give a video or --all")
    return 0 if report(args.video.stem, args.video, args.times, None) else 1


if __name__ == "__main__":
    sys.exit(main())
