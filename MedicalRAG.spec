# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_all

o_data, o_bin, o_hidden = collect_all("ollama")
f_data, f_bin, f_hidden = collect_all("faiss")

analysis = Analysis(
    ["desktop_app.py"],
    pathex=[],
    binaries=o_bin + f_bin,
    datas=o_data + f_data,
    hiddenimports=o_hidden + f_hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="MedicalRAG",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    name="MedicalRAG",
)
