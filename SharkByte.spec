# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['ui\\SharkByte.py'],
    pathex=[],
    binaries=[],
    datas=[('model/sharktrack.pt', 'model'), ('scripts/process_video.py', 'scripts'), ('assets/SharkByte_.png', 'assets'), ('assets/sp_pulse.gif', 'assets'), ('model/flat_label.json', 'model'), ('model/flat_model.pt', 'model'), ('model/taxonomy_tree.json', 'model'), ('model/taxonomy.csv', 'model')],
    hiddenimports=['cv2', 'torch', 'torchvision', 'ultralytics', 'numpy', 'pandas', 'PyQt5'],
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
    a.binaries,
    a.datas,
    [],
    name='SharkByte',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['assets\\SharkByte.ico'],
)
