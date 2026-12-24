"""Shared fixtures: the in-scope video is scanned once per test session (~1 min)."""
import json
import logging
from pathlib import Path

import pytest

from gp8tab import video

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "Summer time [サマータイム].mp4"


@pytest.fixture(scope="session")
def scan_result() -> tuple[video.VideoScan, list[logging.LogRecord]]:
    """VideoScan of the in-scope video plus the log records emitted while scanning."""
    if not VIDEO.exists():
        pytest.skip(f"in-scope video not found: {VIDEO}")
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    handler = _Collect(logging.INFO)
    logger = logging.getLogger("gp8tab")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        result = video.scan(VIDEO, lambda f, m: None)
    finally:
        logger.removeHandler(handler)
    return result, records


@pytest.fixture(scope="session")
def tk_root():
    """The one Tcl interpreter of the test process, tkdnd-enabled as main() creates it; tests use Toplevels of it.
    A second Tk() in one process intermittently fails to read Tcl's own files ("Can't find a usable tk.tcl",
    "couldn't read file ...tkdnd_generic.tcl": seen when test_e2e and test_gui_drop each made a root, WP7 7.5)."""
    from gp8tab import app
    root = app.TkinterDnD.Tk()
    root.withdraw()
    yield root
    root.destroy()


# tests/golden and tests/fixtures are transcriptions of third-party arrangements and are not published: a checkout
# without them must give skips, not failures (Gate 3 (i))
PRIVATE_DATA = (ROOT / "tests" / "golden", ROOT / "tests" / "fixtures")


def load_fixture(key: str) -> dict | None:
    """tests/fixtures/<key>.json, or None when this checkout does not have it."""
    path = ROOT / "tests" / "fixtures" / f"{key}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def private_data_missing(path: Path) -> bool:
    """`path` lies in tests/golden or tests/fixtures and that folder is not in this checkout (cr-final R2-1: a file
    missing from a folder that exists is a failure, never a skip)."""
    path = Path(path).resolve()
    return any(path.is_relative_to(d.resolve()) and not d.is_dir() for d in PRIVATE_DATA)


def _private_missing(excinfo) -> str | None:
    if excinfo is None or not issubclass(excinfo[0], FileNotFoundError) or not excinfo[1].filename:
        return None
    return str(excinfo[1].filename) if private_data_missing(Path(excinfo[1].filename)) else None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_setup(item):
    outcome = yield
    missing = _private_missing(outcome.excinfo)
    if missing:
        outcome.force_exception(pytest.skip.Exception(f"not in this checkout: {missing}", _use_item_location=True))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    outcome = yield
    missing = _private_missing(outcome.excinfo)
    if missing:
        outcome.force_exception(pytest.skip.Exception(f"not in this checkout: {missing}", _use_item_location=True))

