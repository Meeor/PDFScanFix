"""Load the pinned OpenOCR text detector without accessing a model service."""

import logging
from pathlib import Path
import sys


MODEL_FILENAME = "openocr_det_model.onnx"


def create_detector():
    resource_root = Path(__file__).resolve().parent
    model_path = resource_root / "models" / MODEL_FILENAME
    if not model_path.is_file() and not getattr(sys, "frozen", False):
        developer_model = resource_root / "packaging-cache" / MODEL_FILENAME
        legacy_model = Path.home() / ".cache" / "openocr" / MODEL_FILENAME
        model_path = next(
            (path for path in (developer_model, legacy_model) if path.is_file()),
            model_path,
        )
    if not model_path.is_file():
        raise RuntimeError("글자 보호 모델 파일을 찾을 수 없습니다.")

    # Dependency diagnostics may include cache paths and are kept off the UI.
    for logger_name in ("openocr_unified", "openrec"):
        logging.getLogger(logger_name).disabled = True

    from openocr import OpenOCR

    return OpenOCR(
        task="det",
        mode="mobile",
        backend="onnx",
        use_gpu="false",
        onnx_det_model_path=str(model_path),
    )
