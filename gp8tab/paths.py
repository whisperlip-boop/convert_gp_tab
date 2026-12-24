"""Locating bundled read-only files both from source and from the PyInstaller onefile exe."""
import sys
from pathlib import Path


def resource(*parts: str) -> Path:
    """Path of a bundled file, given relative to the project root (e.g. 'gp8tab', 'resources', 'template.gp').

    The frozen exe unpacks its data into sys._MEIPASS with the same relative layout (see gp8tab.spec).
    """
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    return base.joinpath(*parts)
