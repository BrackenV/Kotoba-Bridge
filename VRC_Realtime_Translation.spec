# -*- mode: python ; coding: utf-8 -*-
#
# One-folder build (onedir): faster cold start than one-file, because the bootloader
# does not unpack the whole bundle to %TEMP% on every launch.
#
# Build from this directory:
#   pyinstaller --noconfirm VRC_Realtime_Translation.spec
# Output: dist/VRC_Realtime_Translation/VRC_Realtime_Translation.exe (+ DLLs folder)

a = Analysis(
    ["VRC_Realtime_Translation.py"],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VRC_Realtime_Translation",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="VRC_Realtime_Translation",
)
