"""End-to-end (WP7, WP9): GUI and headless runs on the in-scope videos, refusals of the out-of-scope ones, errors for a
non-video and a missing file, and the built exe writing the same gpif as the source tree. Every test skips when its
video (or dist/gp8tab.exe) is not in the checkout."""
import subprocess
import sys
import time
import tkinter as tk
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pytest
from conftest import ROOT, VIDEO, load_fixture
from test_gpwriter import gpif_bar_sixteenths

from gp8tab import app

needs_summer = pytest.mark.skipif(not VIDEO.exists(), reason="in-scope video not found")
VIDEOS = {key: ROOT / fx["video"] if (fx := load_fixture(key)) else ROOT / f"{key}.mp4"
          for key in ("summer", "mishiranu", "dream", "chauchau", "interstellar")}     # a missing one skips
XMAS = next(iter(sorted(ROOT.glob("*back number*.mp4"))), ROOT / "xmas.mp4")
MARLBORO = ROOT / "sample_data" / "tuki. - マルボロ.mp4"
EXE = ROOT / "dist" / "gp8tab.exe"


def headless(video: Path, out: Path, exe: Path | None = None) -> subprocess.CompletedProcess:
    cmd = [str(exe)] if exe else [sys.executable, "-m", "gp8tab"]
    return subprocess.run(cmd + [str(video), str(out)], cwd=ROOT, capture_output=True, timeout=900)


def meters_filled(root: ET.Element) -> bool:
    """Every bar sums to its own time signature (MasterBar Time), 16ths."""
    sums = gpif_bar_sixteenths(root)
    times = [mb.findtext("Time") for mb in root.find("MasterBars")]
    return all(abs(s - 16 * int(n) / int(d)) < 1e-9 for s, (n, d) in zip(sums, (x.split("/") for x in times)))


def check_gp(path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        root = ET.fromstring(z.read("Content/score.gpif"))
    sums = gpif_bar_sixteenths(root)
    assert len(sums) == 130
    assert all(s == 16 for s in sums)
    assert all(mb.findtext("Time") == "4/4" for mb in root.find("MasterBars"))
    tempo = [a for a in root.find("MasterTrack/Automations") if a.findtext("Type") == "Tempo"]
    assert tempo[0].findtext("Value") == "132 2"



def run_gui(tk_root: tk.Tk, video: Path, out: Path, monkeypatch) -> tuple[list[str], list[float], float]:
    """Drive the real window: returns (dialogs shown, progress values seen, largest gap between polls)."""
    dialogs: list[str] = []
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, msg: dialogs.append(f"error: {msg}"))
    monkeypatch.setattr(app.messagebox, "showinfo", lambda title, msg: dialogs.append(f"info: {msg}"))
    root = tk.Toplevel(tk_root)
    window = app.App(root)
    window.video_var.set(str(video))
    window.out_var.set(str(out))
    values: list[float] = []
    polls: list[float] = []
    original_poll = window.poll

    def poll() -> None:
        polls.append(time.perf_counter())
        original_poll()
        values.append(float(window.progress["value"]))

    window.poll = poll
    window.generate()
    deadline = time.perf_counter() + 600
    while not dialogs and time.perf_counter() < deadline:
        root.update()
        time.sleep(0.01)
    assert "disabled" not in window.generate_btn.state()
    root.destroy()
    gaps = [b - a for a, b in zip(polls, polls[1:])]
    return dialogs, values, max(gaps, default=0.0)


@needs_summer
def test_gui_conversion(tk_root: tk.Tk, tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "gui.gp"
    dialogs, values, max_gap = run_gui(tk_root, VIDEO, out, monkeypatch)
    assert dialogs == [f"info: Guitar Pro file saved:\n{out}"]
    assert values == sorted(values) and values[-1] == 100      # monotonic to 100 %
    assert max_gap < 1.0, max_gap                               # event loop kept running during conversion
    assert out.exists() and out.with_suffix(".log").exists()
    check_gp(out)


def test_gui_error_for_non_video(tk_root: tk.Tk, tmp_path: Path, monkeypatch) -> None:
    fake = tmp_path / "not_a_video.mp4"
    fake.write_text("this is not a video", encoding="utf-8")
    dialogs, _, _ = run_gui(tk_root, fake, tmp_path / "x.gp", monkeypatch)
    assert len(dialogs) == 1 and dialogs[0].startswith("error: Cannot open video")
    assert not (tmp_path / "x.gp").exists()


@needs_summer
def test_headless_run(tmp_path: Path) -> None:
    out = tmp_path / "headless.gp"
    proc = subprocess.run([sys.executable, "-m", "gp8tab", str(VIDEO), str(out)], cwd=ROOT,
                          capture_output=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    check_gp(out)


@needs_summer
def test_gui_rejects_missing_output_folder(tk_root: tk.Tk, tmp_path: Path, monkeypatch) -> None:
    dialogs: list[str] = []
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, msg: dialogs.append(msg))
    root = tk.Toplevel(tk_root)
    window = app.App(root)
    window.video_var.set(str(VIDEO))
    window.out_var.set(str(tmp_path / "no_such_dir" / "x.gp"))
    window.generate()
    root.destroy()
    assert window.worker is None
    assert len(dialogs) == 1 and dialogs[0].startswith("The output folder does not exist")


@pytest.mark.parametrize("key", list(VIDEOS))
def test_headless_converts_every_video(key: str, tmp_path: Path) -> None:
    """WP9: each Phase 1 video converts headless: exit 0, the .gp and its .log, every bar filling its meter."""
    video = VIDEOS[key]
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    out = tmp_path / f"{key}.gp"
    proc = headless(video, out)
    assert proc.returncode == 0, proc.stdout[-2000:]
    assert out.exists() and "Summary: Tempo" in out.with_suffix(".log").read_text(encoding="utf-8")
    with zipfile.ZipFile(out) as z:
        assert meters_filled(ET.fromstring(z.read("Content/score.gpif")))


@pytest.mark.parametrize("video, message", [(XMAS, "No TAB staff found in this video."),
                                            (MARLBORO, "This video moves the TAB sideways instead of turning pages")])
def test_out_of_scope_videos_are_refused(video: Path, message: str, tmp_path: Path) -> None:
    """WP9: only short TAB excerpts (refused as no staff), a sideways tape video (Phase 2): English message, exit 1, no
    .gp written."""
    if not video.exists():
        pytest.skip(f"video not found: {video}")
    out = tmp_path / "refused.gp"
    proc = headless(video, out)
    assert proc.returncode == 1 and message in proc.stdout.decode("utf-8", "replace")
    assert not out.exists() and message in out.with_suffix(".log").read_text(encoding="utf-8")


def test_non_video_and_missing_file_are_errors(tmp_path: Path) -> None:
    fake = tmp_path / "not_a_video.mp4"
    fake.write_text("this is not a video", encoding="utf-8")
    cases = ((fake, "Error: Cannot open video: "), (tmp_path / "missing.mp4", "Error: Video file not found: "))
    for video, message in cases:
        out = tmp_path / "x.gp"
        proc = headless(video, out)
        assert proc.returncode == 1 and message in proc.stdout.decode("utf-8", "replace") and not out.exists()


@needs_summer
@pytest.mark.skipif(not EXE.exists(), reason="dist/gp8tab.exe not built")
def test_built_exe_writes_the_same_gpif_as_the_source(tmp_path: Path) -> None:
    """WP9: the onefile exe (headless) and the source tree write the same score.gpif; the exe also logs next to it."""
    a, b = tmp_path / "exe.gp", tmp_path / "src.gp"
    assert headless(VIDEO, a, EXE).returncode == 0 and headless(VIDEO, b).returncode == 0
    with zipfile.ZipFile(a) as za, zipfile.ZipFile(b) as zb:
        assert za.read("Content/score.gpif") == zb.read("Content/score.gpif")
    assert a.with_suffix(".log").exists()
