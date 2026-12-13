# -*- mode: python ; coding: utf-8 -*-

from importlib.metadata import distribution
from pathlib import Path
import sys

from PyInstaller.utils.hooks import get_package_paths


packaging_dir = Path(SPECPATH).resolve()
project_dir = packaging_dir.parent
_, openocr_dir_string = get_package_paths('openocr')
_, tkinterdnd_dir_string = get_package_paths('tkinterdnd2')
_, cv2_dir_string = get_package_paths('cv2')
openocr_dir = Path(openocr_dir_string)
headless_cv2_dir = Path(distribution('opencv-python-headless').locate_file('cv2')).resolve()
if Path(cv2_dir_string).resolve() != headless_cv2_dir:
    raise RuntimeError('Build with build_portable.ps1 to resolve the staged headless OpenCV wheel.')
tkdnd_dir = Path(tkinterdnd_dir_string) / 'tkdnd' / 'win-x64'
tkdnd_dest = 'tkinterdnd2/tkdnd/win-x64'
model_path = project_dir / 'packaging-cache' / 'openocr_det_model.onnx'

datas = [
    (str(model_path), 'models'),
    # Frozen OpenOCR loads tools.infer_det by its top-level name, so its
    # ../configs lookup starts from the bundle root rather than openocr/.
    (str(openocr_dir / 'configs/det/dbnet/repvit_db.yml'), 'configs/det/dbnet'),
    (str(packaging_dir / 'pdfscanfix.ico'), '.'),
    (str(packaging_dir / 'THIRD-PARTY-NOTICES.md'), 'licenses'),
    (str(packaging_dir / 'AGPL-3.0.txt'), 'licenses/pymupdf'),
    (str(packaging_dir / 'Tcl-LICENSE.txt'), 'licenses/tcl'),
]
datas += [(str(path), tkdnd_dest) for path in sorted(tkdnd_dir.glob('*.tcl'))]
binaries = [(str(path), tkdnd_dest) for path in sorted(tkdnd_dir.glob('*.dll'))]

license_distributions = (
    'openocr-python', 'onnxruntime', 'pymupdf', 'numpy', 'opencv-python-headless',
    'pillow', 'tkinterdnd2', 'pyyaml', 'shapely', 'pyclipper', 'protobuf',
    'packaging', 'flatbuffers', 'sympy', 'mpmath', 'tqdm', 'colorama',
)
for package_name in license_distributions:
    package = distribution(package_name)
    for package_file in package.files or ():
        if not any(word in package_file.name.upper() for word in ('LICENSE', 'NOTICE', 'COPYING', 'CREDITS')):
            continue
        path = package_file.locate()
        if path.is_file():
            datas.append((str(path), f'licenses/{package_name}'))

python_location = Path(sys.base_prefix)
datas.append((str(python_location / 'LICENSE.txt'), 'licenses/python'))
datas.append((str(python_location / 'tcl/tk8.6/license.terms'), 'licenses/tk'))

analysis = Analysis(
    [str(project_dir / 'pdfscanfix_app.py')],
    # OpenOCR 0.1.5 inserts its own directory on sys.path and imports these
    # with top-level names. Use the same names in the frozen module graph.
    pathex=[str(headless_cv2_dir.parent), str(project_dir), str(openocr_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        'tkinterdnd2', 'tools.infer_det', 'tools.infer.onnx_engine',
        'opendet.postprocess', 'opendet.preprocess',
        'opendet.preprocess.db_resize_for_test',
    ],
    excludes=['modelscope', 'huggingface_hub', 'torch', 'torchvision', 'gradio'],
    noarchive=False,
)
collected_cv2 = [Path(source).resolve() for target, source, _ in analysis.binaries if Path(target).name == 'cv2.pyd']
if collected_cv2 != [headless_cv2_dir / 'cv2.pyd']:
    raise RuntimeError('The Windows executable must contain only the staged headless cv2 binary.')

pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    analysis.binaries,
    analysis.datas,
    [],
    name='PDFScanFix',
    debug=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    icon=str(packaging_dir / 'pdfscanfix.ico'),
    version=str(packaging_dir / 'version_info.txt'),
)
