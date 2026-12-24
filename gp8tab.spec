# Rebuild the onefile exe (with icon) from the project root:
#   C:\Python313\python.exe -m PyInstaller --noconfirm --clean gp8tab.spec      -> dist\gp8tab.exe
# All inputs are resolved from this spec's directory (SPECPATH), so the folder can be built from any cwd/PC.
# Bundled data keeps the project-relative layout that gp8tab.paths.resource() expects.
import os

root = SPECPATH

a = Analysis(
    [os.path.join(root, "gp8tab_app.py")],
    pathex=[root],
    hiddenimports=["gp8tab.app", "tkinterdnd2"],
    datas=[(os.path.join(root, "gp8tab", "resources"), os.path.join("gp8tab", "resources")),
           (os.path.join(root, "guitar.ico"), ".")],
    # not used by the app: ssl/_ssl come in through asyncio (OpenSSL DLLs, ~6 MB), yaml is numpy.__config__'s optional
    # import; tools/, tests/, tools/glyph_sources and the videos are never imported, so never bundled
    excludes=["matplotlib", "pandas", "scipy", "PyQt5", "PySide6", "IPython", "pytest", "ssl", "_ssl", "yaml"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="gp8tab",
    console=False,
    icon=os.path.join(root, "guitar.ico"),
    upx=False,
)
