"""tkinter front end: pick a video and an output .gp path, convert on a worker thread."""
import argparse
import ctypes
import logging
import os
import queue
import sys
import tempfile
import threading
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from tkinterdnd2 import DND_FILES, TkinterDnD

from . import layout, pipeline
from .paths import resource

log = logging.getLogger(__name__)

POLL_MS = 100
ICON = resource("guitar.ico")
APP_ID = "gp8tab.TabVideoToGuitarPro"
BPM_RANGE = (layout.BPM_MIN, layout.BPM_MAX)
CAPO_RANGE = (0, 12)
MAX_CHECK_GUI = 10      # "Notes to check" lines shown in the window (all of them are in the log)


def _parse_int(text: str, label: str, low: int, high: int) -> int | None:
    """Empty -> None (automatic); otherwise a whole number in [low, high] or ValueError (English message)."""
    text = text.strip()
    if not text:
        return None
    try:
        value = int(text)
    except ValueError:
        value = None
    if value is None or not low <= value <= high:
        raise ValueError(f"{label} must be a whole number from {low} to {high}.")
    return value


def parse_bpm(text: str) -> float | None:
    """BPM input -> float for `Options.bpm`, None when empty."""
    value = _parse_int(text, "BPM", *BPM_RANGE)
    return None if value is None else float(value)


def parse_capo(text: str) -> int | None:
    """Capo input -> int for `Options.capo`, None when empty."""
    return _parse_int(text, "Capo", *CAPO_RANGE)


def convert(video: Path, out: Path, progress, bpm: float | None, capo: int | None):
    """Adapter to `pipeline.convert` (typed values in, None = automatic)."""
    return pipeline.convert(video, out, progress, pipeline.Options(bpm=bpm, capo=capo))


def format_summary(result, max_check: int | None = None) -> str:
    """Summary of a `ConversionResult` (`pipeline.summary_lines`) plus its notes to check; empty for anything else."""
    if not isinstance(result, pipeline.ConversionResult):
        return ""
    lines = pipeline.summary_lines(result)
    if result.notes_to_check:
        shown = result.notes_to_check if max_check is None else result.notes_to_check[:max_check]
        lines.append("Notes to check:")
        lines += [f"  {item}" for item in shown]
        if len(shown) < len(result.notes_to_check):
            lines.append(f"  … {len(result.notes_to_check) - len(shown)} more (see the log)")
    return "\n".join(lines)


def setup_logging(out_path: Path) -> Path:
    """Log to `<output stem>.log` next to the output (overwritten each run) and to stderr.

    Returns:
        The log file path.
    """
    log_path = Path(out_path).with_suffix(".log")
    root = logging.getLogger()
    for h in root.handlers[:]:
        root.removeHandler(h)
        h.close()
    level = logging.DEBUG if os.environ.get("GP8TAB_DEBUG") == "1" else logging.INFO
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    # pythonw has no stderr
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)] if sys.stderr else []
    file_error = None
    try:
        handlers.append(logging.FileHandler(log_path, mode="w", encoding="utf-8"))
    except OSError as e:
        file_error = e     # the conversion itself reports the unwritable output
    for h in handlers:
        h.setFormatter(fmt)
        root.addHandler(h)
    root.setLevel(level)
    if file_error:
        log.warning("Cannot write log file %s: %s", log_path, file_error)
    return log_path


NO_MEMORY = "Not enough memory to convert this video."


def _out_of_memory(e: Exception) -> bool:
    """OpenCV's allocation failure (cv2.error "Insufficient memory"); numpy's is a MemoryError already."""
    return type(e).__name__ == "error" and type(e).__module__.startswith("cv2") and "Insufficient memory" in str(e)


def run_conversion(video: Path, out: Path, events: "queue.Queue[tuple]",
                   bpm: float | None = None, capo: int | None = None) -> None:
    """Worker-thread body: convert and report ('progress', f, msg) / ('done', path, result) / ('error', msg)."""
    log_path = Path(out).with_suffix(".log")
    try:
        setup_logging(out)
        result = convert(video, out, lambda f, m: events.put(("progress", f, m)), bpm, capo)
        events.put(("done", str(result), result))
    except pipeline.ConversionError as e:
        log.error("Conversion failed: %s", e)
        events.put(("error", str(e)))
    except MemoryError:
        log.exception("Out of memory")
        events.put(("error", NO_MEMORY))
    except Exception as e:
        if _out_of_memory(e):
            log.exception("Out of memory")
            events.put(("error", NO_MEMORY))
            return
        log.exception("Unexpected error")
        events.put(("error", f"Unexpected error. See log: {log_path}"))


class App:
    """Main window. Only the main thread touches widgets; the worker talks through a queue."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.events: queue.Queue[tuple] = queue.Queue()
        self.worker: threading.Thread | None = None
        root.title("TAB video to Guitar Pro 8")
        root.resizable(True, False)
        frame = ttk.Frame(root, padding=10)
        frame.grid(sticky="nsew")
        root.columnconfigure(0, weight=1)
        frame.columnconfigure(1, weight=1)

        self.video_var = tk.StringVar()
        self.out_var = tk.StringVar()
        self.derived_out = ""           # the output last derived from a video (it follows the next one)
        self.derived_dir: Path | None = None    # the folder it was derived into (typed as the output, F-9a)
        ttk.Label(frame, text="Video:").grid(row=0, column=0, sticky="w")
        ttk.Entry(frame, textvariable=self.video_var, width=60).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(frame, text="Browse…", command=self.browse_video).grid(row=0, column=2)
        ttk.Label(frame, text="Output:").grid(row=1, column=0, sticky="w", pady=5)
        ttk.Entry(frame, textvariable=self.out_var, width=60).grid(row=1, column=1, sticky="ew", padx=5)
        ttk.Button(frame, text="Browse…", command=self.browse_output).grid(row=1, column=2)

        # optional settings; empty = automatic
        self.bpm_var = tk.StringVar()
        self.capo_var = tk.StringVar()
        opts = ttk.Frame(frame)
        opts.grid(row=2, column=0, columnspan=3, sticky="w", pady=(0, 3))
        ttk.Label(opts, text="BPM:").grid(row=0, column=0, sticky="w")
        ttk.Entry(opts, textvariable=self.bpm_var, width=6).grid(row=0, column=1, padx=5)
        self.bpm_error = ttk.Label(opts, foreground="red", width=40)
        self.bpm_error.grid(row=0, column=2, sticky="w")
        ttk.Label(opts, text="Capo:").grid(row=1, column=0, sticky="w", pady=(3, 0))
        ttk.Entry(opts, textvariable=self.capo_var, width=6).grid(row=1, column=1, padx=5, pady=(3, 0))
        self.capo_error = ttk.Label(opts, foreground="red", width=40)
        self.capo_error.grid(row=1, column=2, sticky="w", pady=(3, 0))
        ttk.Label(opts, text="(empty = automatic)").grid(row=0, column=3, rowspan=2, padx=5)

        self.generate_btn = ttk.Button(frame, text="Generate", command=self.generate)
        self.generate_btn.grid(row=3, column=0, columnspan=3, pady=5)
        self.progress = ttk.Progressbar(frame, mode="determinate", maximum=100)
        self.progress.grid(row=4, column=0, columnspan=3, sticky="ew")
        self.status = ttk.Label(frame, text="Select a video.")
        self.status.grid(row=5, column=0, columnspan=3, sticky="w", pady=(5, 0))
        self.summary = ttk.Label(frame, text="", justify="left")
        self.summary.grid(row=6, column=0, columnspan=3, sticky="w")

        try:
            root.drop_target_register(DND_FILES)
            root.dnd_bind("<<Drop>>", self.on_drop)
        except tk.TclError as e:        # root was created without tkdnd (see main)
            log.warning("Drag-and-drop is unavailable: %s", e)

    def browse_video(self) -> None:
        path = filedialog.askopenfilename(title="Select TAB video",
                                          filetypes=[("MP4 video", "*.mp4"), ("All files", "*.*")])
        if path:
            self.load_video(path)

    def load_video(self, path: str) -> None:
        """Take `path` as the input video (file dialog and drag-and-drop share this)."""
        log.info("Video selected: %s", path)
        self.video_var.set(path)
        # an output derived from the previous video follows the new one (Gate 3 M1: no silent overwrite of the
        # previous .gp); one the user typed or chose is kept
        if not self.out_var.get() or self.out_var.get() == self.derived_out:
            new = Path(path).with_suffix(".gp")
            if self.derived_dir is not None and self.out_var.get():
                new = self.derived_dir / new.name       # a folder typed as the output stays the folder
            else:
                self.derived_dir = None
            self.derived_out = str(new)
            self.out_var.set(self.derived_out)

    def on_drop(self, event: tk.Event) -> None:
        """Handle files dropped on the window: first file only, ignored while converting."""
        if self.worker is not None and self.worker.is_alive():
            log.info("Drop ignored: a conversion is running")
            return
        paths = self.root.tk.splitlist(event.data)      # tkdnd braces names that contain spaces
        if paths:
            self.load_video(paths[0])

    def browse_output(self) -> None:
        video = self.video_var.get()
        initial = Path(video).with_suffix(".gp") if video else None
        path = filedialog.asksaveasfilename(
            title="Save Guitar Pro file", defaultextension=".gp", filetypes=[("Guitar Pro 8", "*.gp")],
            initialdir=str(initial.parent) if initial else None, initialfile=initial.name if initial else None)
        if path:
            self.out_var.set(path)

    def generate(self) -> None:
        video, out = self.video_var.get().strip(), self.out_var.get().strip()
        if not video or not Path(video).is_file():
            messagebox.showerror("Error", "Please select an existing video file.")
            return
        if not out:
            messagebox.showerror("Error", "Please choose an output .gp file.")
            return
        out_path = Path(out)
        if out in (".", ".."):
            messagebox.showerror("Error", "Please choose an output .gp file name.")
            return
        if out_path.is_dir():                   # an existing folder: into it (qa-glyph F-9a)
            self.derived_dir = out_path         # ... and the next video's output goes there too (cr-final)
            out_path = out_path / (Path(video).stem + ".gp")
            self.derived_out = str(out_path)
            self.out_var.set(self.derived_out)
        if out_path.name in ("", ".", ".."):
            messagebox.showerror("Error", "Please choose an output .gp file name.")
            return
        if out_path.suffix.lower() != ".gp":
            out_path = out_path.with_name(out_path.name + ".gp")
            self.out_var.set(str(out_path))
        if not out_path.parent.is_dir():
            messagebox.showerror("Error", f"The output folder does not exist:\n{out_path.parent}")
            return
        values, invalid = [], False
        for var, parse, label in ((self.bpm_var, parse_bpm, self.bpm_error),
                                  (self.capo_var, parse_capo, self.capo_error)):
            label["text"] = ""
            try:
                values.append(parse(var.get()))
            except ValueError as e:
                label["text"] = str(e)
                invalid = True
        if invalid:
            return
        bpm, capo = values
        self.generate_btn.state(["disabled"])
        self.progress["value"] = 0
        self.status["text"] = "Starting…"
        self.summary["text"] = ""
        self.worker = threading.Thread(target=run_conversion, args=(Path(video), out_path, self.events, bpm, capo),
                                       daemon=True)
        self.worker.start()
        self.root.after(POLL_MS, self.poll)

    def poll(self) -> None:
        finished = False
        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            if event[0] == "progress":
                self.progress["value"] = 100 * event[1]
                self.status["text"] = event[2]
            elif event[0] == "done":
                finished = True
                self.progress["value"] = 100
                self.status["text"] = f"Saved: {event[1]}"
                self.summary["text"] = format_summary(event[2], MAX_CHECK_GUI)
                messagebox.showinfo("Done", f"Guitar Pro file saved:\n{event[1]}")
            elif event[0] == "error":
                finished = True
                self.status["text"] = "Failed."
                messagebox.showerror("Error", event[1])
        if finished:
            self.generate_btn.state(["!disabled"])
        else:
            self.root.after(POLL_MS, self.poll)


def _cli_value(parse):
    """argparse `type=` from a parse function: a bad value becomes a usage error (exit 2)."""
    def convert_arg(text: str):
        try:
            value = parse(text)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
        if value is None:
            raise argparse.ArgumentTypeError("a value is required")
        return value
    return convert_arg


def _usage_logs() -> list[Path]:
    """Where the windowed exe (no console) writes a command-line usage error, in order: next to the exe, the temp
    folder (os.access on a folder says nothing on Windows: the write itself decides)."""
    temp = Path(tempfile.gettempdir()) / "gp8tab_usage.log"
    return ([Path(sys.executable).with_name("gp8tab_usage.log")] if getattr(sys, "frozen", False) else []) + [temp]


def _write_usage(text: str) -> None:
    *first, last = _usage_logs()
    for path in first:
        try:
            path.write_text(text, encoding="utf-8")
            return
        except OSError:
            continue
    last.write_text(text, encoding="utf-8")         # the last place may fail visibly, never silently


class _Parser(argparse.ArgumentParser):
    def error(self, message: str):
        if sys.stdout is None and sys.stderr is None:       # the windowed exe: the message would be lost
            _write_usage(f"{self.format_usage()}{self.prog}: error: {message}\n")
        super().error(message)


def _parser() -> argparse.ArgumentParser:
    p = _Parser(
        prog="gp8tab", description="Convert a guitar TAB video into a Guitar Pro 8 file. "
        "Without arguments the window opens.")
    p.add_argument("video", nargs="?", type=Path, help="input video (.mp4)")
    p.add_argument("output", nargs="?", type=Path,
                   help="output .gp file (.gp is added when missing); an existing folder means <folder>/<video>.gp")
    p.add_argument("--bpm", type=_cli_value(parse_bpm), metavar="N",
                   help=f"tempo, whole number {BPM_RANGE[0]}-{BPM_RANGE[1]} (default: read from the video or estimated)")
    p.add_argument("--capo", type=_cli_value(parse_capo), metavar="N",
                   help=f"capo fret, whole number {CAPO_RANGE[0]}-{CAPO_RANGE[1]} (default: read from the video)")
    return p


def main(argv: list[str] | None = None) -> None:
    """Run the GUI, or convert headlessly: `python -m gp8tab <video> <out.gp> [--bpm N] [--capo N]`."""
    parser = _parser()
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    if (args.video is None) != (args.output is None):
        parser.error("the video and the output .gp file must be given together")
    if args.video is None and (args.bpm is not None or args.capo is not None):
        parser.error("--bpm and --capo need a video and an output file")
    if args.output is not None:
        if str(args.output) in (".", ".."):
            parser.error("the output must be a .gp file name")
        if args.video is not None and args.output.is_dir():     # an existing folder: into it (qa-glyph F-9a)
            args.output = args.output / (args.video.stem + ".gp")
        if args.output.name in ("", ".", ".."):
            parser.error("the output must be a .gp file name")
        if args.output.suffix.lower() != ".gp":             # as the GUI does (Gate 3 M2)
            args.output = args.output.with_name(args.output.name + ".gp")
    if args.video is not None:
        events: queue.Queue[tuple] = queue.Queue()
        run_conversion(args.video, args.output, events, args.bpm, args.capo)
        kind, *rest = list(events.queue)[-1]
        if sys.stdout:      # the windowed exe has no console; the exit code and the log still report
            sys.stdout.reconfigure(errors="backslashreplace")   # console code page may lack the path's characters
            print(rest[0] if kind == "done" else f"Error: {rest[0]}")
            if kind == "done" and (summary := format_summary(rest[1])):
                print(summary)
        sys.exit(0 if kind == "done" else 1)
    if sys.platform == "win32":
        # own taskbar identity, so Windows shows our icon instead of python's/the exe host's
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    try:
        root = TkinterDnD.Tk()
    except (RuntimeError, tk.TclError) as e:
        log.warning("Drag-and-drop is unavailable: %s", e)
        root = tk.Tk()
    try:
        root.iconbitmap(default=str(ICON))      # title bar, taskbar and dialogs
    except tk.TclError:
        log.warning("Cannot load window icon %s", ICON)
    root.report_callback_exception = _report_ui_error
    App(root)
    root.mainloop()


def _report_ui_error(exc: type[BaseException], value: BaseException, tb: object) -> None:
    """A bug in a UI callback: log it and tell the user (the windowed exe has no console)."""
    log.error("Unexpected UI error:\n%s", "".join(traceback.format_exception(exc, value, tb)))
    messagebox.showerror("Error", f"Unexpected error: {value}")
