"""WP-B: drag-and-drop loading goes through the same state change as the file dialog."""
import threading
import tkinter as tk
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import ROOT

from gp8tab import app

VIDEOS = sorted((ROOT / "sample_data").glob("*.mp4")) + sorted(ROOT.glob("*.mp4"))


needs_videos = pytest.mark.skipif(not VIDEOS, reason="no sample videos in this checkout")


@pytest.fixture()
def gui(tk_root):
    top = tk.Toplevel(tk_root)
    yield app.App(top)
    top.destroy()


def tkdnd_data(path: Path) -> str:
    """Drop payload as tkdnd delivers it: a Tcl list, names with spaces braced."""
    text = str(path)
    return "{" + text + "}" if " " in text else text


def test_root_accepts_drops(tk_root) -> None:
    assert hasattr(tk_root, "drop_target_register")
    app.App(tk_root)        # registers the drop target on the main window without error


@pytest.mark.parametrize("video", VIDEOS, ids=lambda p: p.name)
def test_drop_sets_video_and_default_output(gui, video: Path) -> None:
    gui.on_drop(SimpleNamespace(data=tkdnd_data(video)))
    assert Path(gui.video_var.get()) == video
    assert Path(gui.out_var.get()) == video.with_suffix(".gp")


@needs_videos
def test_drop_matches_dialog_loading(gui, tk_root) -> None:
    video = VIDEOS[0]
    gui.load_video(str(video))
    dialog_state = (gui.video_var.get(), gui.out_var.get())
    gui.video_var.set("")
    gui.out_var.set("")
    gui.on_drop(SimpleNamespace(data=tkdnd_data(video)))
    assert (gui.video_var.get(), gui.out_var.get()) == dialog_state


def test_output_follows_the_video_unless_the_user_set_it(gui) -> None:
    """Gate 3 M1: empty output -> derived from the video; a derived output follows the next video (no silent
    overwrite of the previous video's .gp); an output the user typed or chose is kept."""
    one, two, three = Path("C:/v/one.mp4"), Path("C:/v/two.mp4"), Path("C:/v/three.mp4")
    gui.load_video(str(one))
    assert gui.out_var.get() == str(one.with_suffix(".gp"))
    gui.load_video(str(two))
    assert gui.out_var.get() == str(two.with_suffix(".gp"))
    gui.out_var.set("C:/keep/me.gp")
    gui.load_video(str(three))
    assert gui.out_var.get() == "C:/keep/me.gp"


@needs_videos
def test_drop_of_several_files_takes_first(gui) -> None:
    gui.on_drop(SimpleNamespace(data=" ".join(tkdnd_data(v) for v in VIDEOS[:3])))
    assert Path(gui.video_var.get()) == VIDEOS[0]


@needs_videos
def test_drop_ignored_while_converting(gui) -> None:
    release = threading.Event()
    gui.worker = threading.Thread(target=release.wait, daemon=True)
    gui.worker.start()
    try:
        gui.on_drop(SimpleNamespace(data=tkdnd_data(VIDEOS[0])))
        assert gui.video_var.get() == ""
    finally:
        release.set()
        gui.worker.join()


def test_dropped_non_video_reports_existing_error(gui, monkeypatch, tmp_path: Path) -> None:
    text = tmp_path / "notes [1].txt"
    text.write_text("not a video")
    gui.on_drop(SimpleNamespace(data=tkdnd_data(text)))
    assert Path(gui.video_var.get()) == text
    gui.out_var.set(str(tmp_path / "o.gp"))
    shown = []
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, msg: shown.append(msg))
    monkeypatch.setattr(gui.root, "after", lambda *a, **k: None)
    gui.generate()
    gui.worker.join(timeout=30)
    gui.poll()
    assert shown and "Unexpected" not in shown[0]
