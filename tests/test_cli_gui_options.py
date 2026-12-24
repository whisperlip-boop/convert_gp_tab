"""WP8 / 7.6: BPM and capo inputs (CLI flags, GUI fields) and the result summary. No video is decoded."""
import subprocess
import sys
import tkinter as tk
from pathlib import Path

import pytest
from conftest import ROOT

from gp8tab import app, pipeline


@pytest.fixture()
def gui(tk_root):                       # conftest's session root: one Tcl interpreter per test process (F-8a)
    top = tk.Toplevel(tk_root)
    yield app.App(top)
    top.destroy()


def result_stub(**over):
    base = dict(out_path=Path("o.gp"), log_path=Path("o.log"),
                tempo=pipeline.Setting(132, "user"), capo=pipeline.Setting(3, "video text"),
                meter=pipeline.Setting((3, 4), "time signature"), pages=2, bars=40, notes=312,
                warnings=5, warnings_by_category={"note": 3, "rhythm": 2}, uncertain_notes=3, uncertain_chords=0,
                staff_confirmed=0, dropped_marks=2, technique_marks=0, estimated_bars=2,
                notes_to_check=["bar 4: 5th string"], notices=["Tuning text found"])
    base.update(over)
    return pipeline.ConversionResult(**base)


# --- parsing -----------------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [("", None), ("  ", None), ("20", 20.0), (" 400 ", 400.0), ("132", 132.0)])
def test_parse_bpm_ok(text, expected) -> None:
    assert app.parse_bpm(text) == expected


@pytest.mark.parametrize("text", ["19", "401", "abc", "12.5", "-5", "0", "1e2"])
def test_parse_bpm_rejects(text) -> None:
    with pytest.raises(ValueError, match="BPM"):
        app.parse_bpm(text)


@pytest.mark.parametrize("text,expected", [("", None), ("0", 0), ("12", 12), (" 3 ", 3)])
def test_parse_capo_ok(text, expected) -> None:
    assert app.parse_capo(text) == expected


@pytest.mark.parametrize("text", ["13", "-1", "x", "2.5"])
def test_parse_capo_rejects(text) -> None:
    with pytest.raises(ValueError, match="[Cc]apo"):
        app.parse_capo(text)


# --- CLI ---------------------------------------------------------------------------------------

def cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "gp8tab", *args], cwd=ROOT, capture_output=True, text=True,
                          timeout=60)


def test_help_exits_zero_with_usage() -> None:
    proc = cli("--help")
    assert proc.returncode == 0
    assert "usage" in proc.stdout.lower() and "--bpm" in proc.stdout and "--capo" in proc.stdout


@pytest.mark.parametrize("args", [["v.mp4", "o.gp", "--bpm", "19"], ["v.mp4", "o.gp", "--bpm", "x"],
                                  ["v.mp4", "o.gp", "--capo", "13"], ["v.mp4", "o.gp", "--capo", "1.5"],
                                  ["v.mp4", "o.gp", "--capo", "-1"], ["v.mp4"], ["--bpm", "100"]])
def test_bad_arguments_exit_2(args) -> None:
    proc = cli(*args)
    assert proc.returncode == 2
    assert "usage" in proc.stderr.lower() and "error" in proc.stderr.lower()


def test_flags_reach_the_conversion(monkeypatch, tmp_path: Path, capsys) -> None:
    calls = []
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(app, "convert", lambda v, o, progress, bpm, capo: calls.append((v, o, bpm, capo)) or result_stub())
    with pytest.raises(SystemExit) as exit_info:
        app.main(["v.mp4", str(tmp_path / "o.gp"), "--bpm", "100", "--capo", "2"])
    assert exit_info.value.code == 0
    assert calls == [(Path("v.mp4"), tmp_path / "o.gp", 100.0, 2)]
    assert "Tempo 132" in capsys.readouterr().out


def test_headless_without_flags_passes_none(monkeypatch, tmp_path: Path) -> None:
    calls = []
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(app, "convert", lambda v, o, progress, bpm, capo: calls.append((bpm, capo)) or tmp_path / "o.gp")
    with pytest.raises(SystemExit) as exit_info:
        app.main(["v.mp4", str(tmp_path / "o.gp")])
    assert exit_info.value.code == 0 and calls == [(None, None)]


def test_headless_error_exits_1(monkeypatch, tmp_path: Path, capsys) -> None:
    def boom(*a):
        raise app.pipeline.ConversionError("Cannot open video")
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(app, "convert", boom)
    with pytest.raises(SystemExit) as exit_info:
        app.main(["v.mp4", str(tmp_path / "o.gp")])
    assert exit_info.value.code == 1 and "Error: Cannot open video" in capsys.readouterr().out


# --- GUI ---------------------------------------------------------------------------------------

def start(gui, monkeypatch, tmp_path: Path, bpm: str, capo: str):
    """Press Generate with a stubbed conversion; returns the arguments the conversion received."""
    video = tmp_path / "v.mp4"
    video.write_text("x")
    gui.video_var.set(str(video))
    gui.out_var.set(str(tmp_path / "o.gp"))
    gui.bpm_var.set(bpm)
    gui.capo_var.set(capo)
    calls = []
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(app, "convert", lambda v, o, progress, b, c: calls.append((b, c)) or result_stub(out_path=o))
    monkeypatch.setattr(gui.root, "after", lambda *a, **k: None)
    monkeypatch.setattr(app.messagebox, "showinfo", lambda *a: None)
    monkeypatch.setattr(app.messagebox, "showerror", lambda *a: calls.append(("error", a[1])))
    gui.worker = None
    gui.generate()
    if gui.worker:
        gui.worker.join(timeout=10)
        gui.poll()
    return calls


def test_gui_passes_typed_values(gui, monkeypatch, tmp_path) -> None:
    assert start(gui, monkeypatch, tmp_path, "100", "2") == [(100.0, 2)]


def test_gui_empty_fields_pass_none(gui, monkeypatch, tmp_path) -> None:
    assert start(gui, monkeypatch, tmp_path, "", "") == [(None, None)]


@pytest.mark.parametrize("bpm,capo,field", [("500", "", "bpm"), ("", "13", "capo"), ("abc", "", "bpm"),
                                            ("", "x", "capo")])
def test_gui_rejects_invalid_input(gui, monkeypatch, tmp_path, bpm, capo, field) -> None:
    calls = start(gui, monkeypatch, tmp_path, bpm, capo)
    assert calls == [] and gui.worker is None
    shown = gui.bpm_error["text"] if field == "bpm" else gui.capo_error["text"]
    other = gui.capo_error["text"] if field == "bpm" else gui.bpm_error["text"]
    assert shown and other == ""


def test_gui_error_cleared_after_valid_input(gui, monkeypatch, tmp_path) -> None:
    start(gui, monkeypatch, tmp_path, "500", "")
    assert gui.bpm_error["text"]
    start(gui, monkeypatch, tmp_path, "120", "")
    assert gui.bpm_error["text"] == ""


def test_gui_shows_summary(gui, monkeypatch, tmp_path) -> None:
    start(gui, monkeypatch, tmp_path, "", "")
    text = gui.summary["text"]
    assert "Tempo 132 (user)" in text and "Capo 3 (video text)" in text and "3/4 (time signature)" in text
    assert "note 3" in text and "rhythm 2" in text
    assert "Tuning text found" in text and "Notes to check" in text and "bar 4: 5th string" in text


def test_summary_sources_and_missing_fields() -> None:
    text = app.format_summary(result_stub(tempo=pipeline.Setting(71.0, "page timing"),
                                          capo=pipeline.Setting(0, "default"),
                                          warnings_by_category={}, warnings=0, notices=[], notes_to_check=[]))
    assert "Tempo 71 (page timing)" in text and "Capo 0 (default)" in text and "Notes to check" not in text
    assert app.format_summary(Path("o.gp")) == ""       # a bare path (no result object) gives no summary


def test_summary_caps_notes_to_check() -> None:
    many = [f"n{i}" for i in range(30)]
    text = app.format_summary(result_stub(notes_to_check=many), max_check=10)
    assert "n9" in text and "n10" not in text and "20 more" in text
    assert "n29" in app.format_summary(result_stub(notes_to_check=many))


def test_cli_adds_the_gp_extension_and_rejects_an_empty_output(monkeypatch, tmp_path: Path) -> None:
    """Gate 3 M2 / (b): an output without .gp gets it (as in the GUI); '.' or '' is a usage error (exit 2)."""
    outs = []
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(app, "convert", lambda v, o, progress, bpm, capo: outs.append(o) or o)
    with pytest.raises(SystemExit) as exit_info:
        app.main(["v.mp4", str(tmp_path / "song")])
    assert exit_info.value.code == 0 and outs == [tmp_path / "song.gp"]
    for bad in (".", ""):
        with pytest.raises(SystemExit) as exit_info:
            app.main(["v.mp4", bad])
        assert exit_info.value.code == 2


def test_gui_rejects_an_output_without_a_name(gui, monkeypatch, tmp_path) -> None:
    shown = []
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, msg: shown.append(msg))
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    gui.video_var.set(str(video))
    gui.out_var.set(".")
    gui.generate()
    assert gui.worker is None and shown and "output" in shown[0].lower()


def test_memory_error_has_an_english_message(monkeypatch, tmp_path: Path) -> None:
    """Gate 3 M3: running out of memory is reported as such, not as 'Unexpected error'."""
    monkeypatch.setattr(app, "setup_logging", lambda out: None)

    def boom(*a):
        raise MemoryError

    monkeypatch.setattr(app, "convert", boom)
    events = __import__("queue").Queue()
    app.run_conversion(tmp_path / "v.mp4", tmp_path / "o.gp", events)
    assert list(events.queue)[-1] == ("error", "Not enough memory to convert this video.")


def test_windowed_usage_error_is_written_to_a_log(monkeypatch, tmp_path: Path) -> None:
    """Gate 3 (g): the windowed exe has no console; a usage error is written to gp8tab_usage.log (exit 2)."""
    log_file = tmp_path / "gp8tab_usage.log"
    monkeypatch.setattr(app, "_usage_logs", lambda: [log_file])
    monkeypatch.setattr(app.sys, "stdout", None)
    monkeypatch.setattr(app.sys, "stderr", None)
    with pytest.raises(SystemExit) as exit_info:
        app.main(["--bpm", "9999", "v.mp4", "o.gp"])
    assert exit_info.value.code == 2 and "--bpm" in log_file.read_text(encoding="utf-8")


def test_out_of_memory_from_opencv_has_the_english_message(monkeypatch, tmp_path: Path) -> None:
    """cr-final: OpenCV's 'Insufficient memory' error ends like a MemoryError; another cv2.error does not."""
    import cv2
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    for err, want in ((cv2.error("OpenCV(4.12) alloc.cpp:73: error: (-4:Insufficient memory) Failed to allocate"),
                       "Not enough memory to convert this video."),
                      (cv2.error("OpenCV(4.12): error: (-215:Assertion failed)"), "Unexpected error. See log: ")):
        def boom(*a, err=err):
            raise err
        monkeypatch.setattr(app, "convert", boom)
        events = __import__("queue").Queue()
        app.run_conversion(tmp_path / "v.mp4", tmp_path / "o.gp", events)
        assert list(events.queue)[-1][1].startswith(want)


def test_usage_log_falls_back_to_the_temp_folder(monkeypatch, tmp_path: Path) -> None:
    """cr-final: the exe folder may be read-only (os.access says nothing on Windows): try it, else the temp folder."""
    blocked = tmp_path / "no_such_dir" / "gp8tab_usage.log"
    fallback = tmp_path / "gp8tab_usage.log"
    monkeypatch.setattr(app, "_usage_logs", lambda: [blocked, fallback])
    app._write_usage("usage: gp8tab ...")
    assert fallback.read_text(encoding="utf-8") == "usage: gp8tab ..."


def test_bpm_range_is_the_engines() -> None:
    from gp8tab import layout
    assert app.BPM_RANGE == (layout.BPM_MIN, layout.BPM_MAX)


def test_an_existing_folder_as_output_means_into_that_folder(monkeypatch, tmp_path: Path) -> None:
    """qa-glyph F-9a: `gp8tab v.mp4 D:/out/` writes D:/out/v.gp (not D:/out.gp beside the folder), CLI and GUI."""
    folder = tmp_path / "out"
    folder.mkdir()
    outs = []
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(app, "convert", lambda v, o, progress, bpm, capo: outs.append(o) or o)
    with pytest.raises(SystemExit) as exit_info:
        app.main([str(tmp_path / "song.mp4"), str(folder) + "/"])
    assert exit_info.value.code == 0 and outs == [folder / "song.gp"]


def test_gui_output_folder_means_into_that_folder(gui, monkeypatch, tmp_path) -> None:
    folder = tmp_path / "out"
    folder.mkdir()
    video = tmp_path / "song.mp4"
    video.write_bytes(b"x")
    outs = []
    monkeypatch.setattr(app, "convert", lambda v, o, progress, b, c: outs.append(o) or result_stub(out_path=o))
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(gui.root, "after", lambda *a, **k: None)
    monkeypatch.setattr(app.messagebox, "showinfo", lambda *a: None)
    gui.video_var.set(str(video))
    gui.out_var.set(str(folder))
    gui.generate()
    gui.worker.join(timeout=10)
    assert outs == [folder / "song.gp"] and gui.out_var.get() == str(folder / "song.gp")


def test_gui_output_folder_follows_the_next_video(gui, monkeypatch, tmp_path) -> None:
    """cr-final (F-9a meets M1): a folder typed as the output becomes <folder>/A.gp on Generate; loading video B makes
    it <folder>/B.gp, so A's result is not overwritten. A typed file path is still kept."""
    folder = tmp_path / "out"
    folder.mkdir()
    a = tmp_path / "A.mp4"
    a.write_bytes(b"x")
    monkeypatch.setattr(app, "convert", lambda v, o, progress, b, c: result_stub(out_path=o))
    monkeypatch.setattr(app, "setup_logging", lambda out: None)
    monkeypatch.setattr(gui.root, "after", lambda *a, **k: None)
    monkeypatch.setattr(app.messagebox, "showinfo", lambda *a: None)
    gui.video_var.set(str(a))
    gui.out_var.set(str(folder))
    gui.generate()
    gui.worker.join(timeout=10)
    assert gui.out_var.get() == str(folder / "A.gp")
    gui.load_video(str(tmp_path / "B.mp4"))
    assert gui.out_var.get() == str(folder / "B.gp")
    gui.out_var.set(str(tmp_path / "mine.gp"))
    gui.load_video(str(tmp_path / "C.mp4"))
    assert gui.out_var.get() == str(tmp_path / "mine.gp")
