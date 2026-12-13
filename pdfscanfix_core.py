"""Shared input, settings and output contracts for every PDFScanFix workflow."""

import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, fields, replace
from decimal import Decimal
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageOps, UnidentifiedImageError


class AppError(Exception):
    """A Korean message suitable for display without diagnostic details."""


QUALITY = {
    220: ("빠른 저장", "화면에서 확인하거나 간단한 서류를 공유할 때 적합해요."),
    300: ("일반 화질 (기본값)", "일반 사무 문서의 인쇄와 보관에 적합해요."),
    600: ("고화질", "작은 글씨나 세밀한 그림에 적합해요. 처리 시간이 늘어날 수 있어요."),
}

# Existing engine ranges. Percentages are stored as whole percentage points in the UI model.
NUMBER_OPTIONS = {
    "ocr_dpi": (120, 400, 10),
    "x_max": (1, 30, 1),
    "x_min": (0, 30, 1),
    "y_max": (1, 15, 1),
    "y_min": (0, 40, 1),
    "angle_max": (0.5, 15, 0.5),
    "angle_min": (0.05, 2, 0.05),
    "edge_top": (1, 10, 0.01),
    "edge_bottom": (1, 10, 0.01),
    "edge_left": (1, 5, 0.01),
    "edge_right": (1, 5, 0.01),
}

EDGE_DIRECTIONS = ("edge_top", "edge_bottom", "edge_left", "edge_right")

CHOICE_OPTIONS = {
    "output_dpi": tuple(QUALITY),
    "sharpness": ("약하게", "중간", "강하게"),
    "edge_strength": ("보수적", "중간", "강하게"),
}


@dataclass(frozen=True)
class Settings:
    deskew: bool = True
    horizontal: bool = True
    vertical: bool = True
    sharpen: bool = True
    edge: bool = True
    photo: bool = True
    background: bool = True
    perspective: bool = True
    shadows: bool = True
    output_dpi: int = 300
    ocr_dpi: int = 220
    x_max: float = 12
    x_min: int = 4
    y_max: float = 6
    y_min: int = 4
    angle_max: float = 5.0
    angle_min: float = 0.15
    sharpness: str = "중간"
    edge_top: float = 10
    edge_bottom: float = 10
    edge_left: float = 5
    edge_right: float = 5
    edge_use_limit: bool = True
    edge_strength: str = "보수적"
    edge_boundary: bool = True

    def regularized(self):
        options = asdict(self)
        for field in fields(self):
            value = options[field.name]
            if isinstance(field.default, bool):
                if not isinstance(value, bool):
                    raise AppError("기능 선택값을 다시 확인해 주세요.")
            elif field.name in NUMBER_OPTIONS:
                lower, upper, _ = NUMBER_OPTIONS[field.name]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or not lower <= value <= upper):
                    raise AppError(f"설정 숫자를 {lower:g}~{upper:g} 범위로 입력해 주세요.")
                if field.name in {"ocr_dpi", "x_min", "y_min"}:
                    if int(value) != value:
                        raise AppError("OCR 분석과 최소 이동값에는 정수를 입력해 주세요.")
                    options[field.name] = int(value)
                elif field.name in EDGE_DIRECTIONS:
                    decimal = Decimal(str(value))
                    if decimal != decimal.quantize(Decimal("0.01")):
                        raise AppError("가장자리 최대 비율은 소수점 둘째 자리까지 입력해 주세요.")
            elif field.name in CHOICE_OPTIONS and value not in CHOICE_OPTIONS[field.name]:
                raise AppError("목록에 표시된 설정 중에서 선택해 주세요.")
        if self.deskew and self.angle_min > self.angle_max:
            raise AppError("최소 보정 각도는 최대 각도 이하여야 합니다.")
        options["output_dpi"] = int(self.output_dpi)
        return Settings(**options)

    @property
    def photo_active(self):
        return self.photo and (self.background or self.perspective or self.shadows)

    @property
    def raster_active(self):
        return self.deskew or self.sharpen or self.edge or self.photo_active


def data_directory():
    configured = os.environ.get("LOCALAPPDATA")
    return (Path(configured) if configured else Path.home() / ".local" / "share") / "PDFScanFix"


def load_settings():
    try:
        content = json.loads((data_directory() / "settings.json").read_text(encoding="utf-8"))
        for previous, directions in (("edge_tb", EDGE_DIRECTIONS[:2]), ("edge_lr", EDGE_DIRECTIONS[2:])):
            if previous in content:
                for direction in directions:
                    content.setdefault(direction, content[previous])
                content.setdefault("edge_use_limit", False)
        known = {field.name for field in fields(Settings)}
        return replace(Settings(), **{key: value for key, value in content.items() if key in known}).regularized()
    except (OSError, ValueError, TypeError, AttributeError, AppError):
        return None


def save_settings(settings):
    folder = data_directory()
    folder.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix="settings-", suffix=".tmp", dir=folder)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(asdict(settings.regularized()), stream, ensure_ascii=False, indent=2)
        os.replace(path, folder / "settings.json")
    finally:
        Path(path).unlink(missing_ok=True)


WINDOWS_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])$", re.I)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def safe_pdf_name(value):
    if value.endswith((" ", ".")):
        raise AppError("파일 이름 마지막의 공백이나 점을 지워 주세요.")
    while value.lower().endswith(".pdf"):
        value = value[:-4]
    if not value.strip() or value.endswith((" ", ".")):
        raise AppError("저장할 파일 이름을 입력해 주세요.")
    if any(char in '<>:"/\\|?*' or ord(char) < 32 for char in value):
        raise AppError('파일 이름에 다음 문자는 사용할 수 없어요. < > : " / \\ | ? *')
    if WINDOWS_RESERVED.fullmatch(value.split(".")[0].rstrip()):
        raise AppError("Windows에서 예약한 파일 이름입니다. 다른 이름을 입력해 주세요.")
    try:
        length = len(value.encode("utf-16-le")) // 2
    except UnicodeError as exc:
        raise AppError("Windows에서 사용할 수 있는 글자로 파일 이름을 입력해 주세요.") from exc
    if length > 220:
        raise AppError("파일 이름이 너무 깁니다. 220자 이하로 줄여 주세요.")
    return value + ".pdf"


def publish_output(staging, directory, name):
    """Atomically claim a fresh filename. Windows rename fails if it already exists."""
    safe_name = safe_pdf_name(name)
    stem = safe_name[:-4]
    for number in range(1_000_000):
        target = Path(directory) / (safe_name if number == 0 else f"{stem} ({number}).pdf")
        try:
            if os.name == "nt":
                os.rename(staging, target)
            else:
                os.link(staging, target)
            return target
        except FileExistsError:
            continue
    raise AppError("같은 이름의 파일이 너무 많습니다. 저장 이름을 바꿔 주세요.")


def io_message(error, saving=False):
    if isinstance(error, AppError):
        return str(error)
    if isinstance(error, (MemoryError, Image.DecompressionBombError)):
        return "문서가 너무 크거나 메모리가 부족합니다. 화질을 낮추거나 문서를 여러 파일로 나눠 주세요."
    if isinstance(error, PermissionError):
        if saving:
            return "이 폴더에 파일을 저장할 권한이 없거나 파일이 잠겨 있습니다. 쓰기 권한을 확인해 주세요."
        return "파일을 읽을 권한이 없거나 다른 프로그램에서 사용 중입니다. 파일을 닫고 다시 선택해 주세요."
    if isinstance(error, FileNotFoundError):
        return "파일 또는 폴더를 찾을 수 없습니다. 위치를 확인하고 다시 선택해 주세요."
    if isinstance(error, OSError) and (error.errno == 28 or getattr(error, "winerror", None) in {39, 112}):
        return "저장 공간이 부족합니다. 원본 폴더가 있는 드라이브의 공간을 확보해 주세요."
    if saving:
        return "PDF를 저장하지 못했습니다. 원본 폴더의 권한과 여유 공간을 확인해 주세요."
    return "파일을 열 수 없습니다. PDF 또는 JPG·PNG 파일이 정상적으로 열리는지 확인해 주세요."


def open_pdf(path):
    try:
        with open(path, "rb"):
            pass
        doc = fitz.open(path)
    except (fitz.FileDataError, fitz.EmptyFileError) as exc:
        raise AppError("PDF가 손상되었거나 내용이 비어 있습니다. 원본을 확인해 주세요.") from exc
    # PDFs with an owner password and an empty viewing password may be opened
    # automatically by MuPDF. The encryption metadata still denotes protection.
    password_protected = (doc.needs_pass or doc.is_encrypted
                          or bool((doc.metadata or {}).get("encryption")))
    if not doc.is_pdf or password_protected or not len(doc):
        doc.close()
        if password_protected:
            raise AppError("암호로 보호된 PDF입니다. 편집할 수 있는 PDF를 선택해 주세요.")
        raise AppError("페이지가 들어 있는 정상 PDF 파일을 선택해 주세요.")
    return doc


def close_pdf_preview(path, page_index):
    with open_pdf(path) as doc:
        page = doc[page_index]
        scale = min(1.8, 1400 / max(page.rect.width, page.rect.height))
        return pixmap_image(page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False))


def pixmap_image(pix):
    # Pillow copies into its own image while decoding this borrowed view.
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples_mv)


def open_image(path, preview=False):
    try:
        with Image.open(path, formats=["JPEG", "PNG"]) as raw:
            if preview:
                raw.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
            image = ImageOps.exif_transpose(raw)
            # Transparent PNG pixels should be treated as white paper.
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                paper = Image.new("RGB", rgba.size, "white")
                paper.paste(rgba, mask=rgba.getchannel("A"))
                return paper
            return image.convert("RGB")
    except (UnidentifiedImageError, SyntaxError) as exc:
        raise AppError("사진 파일을 읽을 수 없습니다. 정상적인 JPG 또는 PNG를 선택해 주세요.") from exc
    except OSError as exc:
        if type(exc) is OSError and exc.errno is None:
            raise AppError("사진 파일을 읽을 수 없습니다. 파일이 손상되었는지 확인해 주세요.") from exc
        raise


@dataclass(frozen=True)
class InputSource:
    paths: tuple[str, ...]
    count: int
    is_pdf: bool

    @classmethod
    def inspect(cls, paths):
        files = tuple(str(Path(path).absolute()) for path in paths)
        if not files:
            raise AppError("보정할 파일을 선택해 주세요.")
        suffixes = [Path(path).suffix.lower() for path in files]
        if suffixes == [".pdf"]:
            with open_pdf(files[0]) as doc:
                return cls(files, len(doc), True)
        if not all(suffix in IMAGE_SUFFIXES for suffix in suffixes):
            raise AppError("PDF 한 개나 JPG·PNG 사진을 선택해 주세요.")
        for file in files:
            try:
                with Image.open(file, formats=["JPEG", "PNG"]) as image:
                    image.verify()
            except (UnidentifiedImageError, SyntaxError, ValueError) as exc:
                raise AppError("사진 파일을 읽을 수 없습니다. 정상적인 JPG 또는 PNG를 선택해 주세요.") from exc
            except OSError as exc:
                if type(exc) is OSError and exc.errno is None:
                    raise AppError("사진 파일이 손상되었는지 확인해 주세요.") from exc
                raise
        return cls(files, len(files), False)

    @property
    def directory(self):
        return Path(self.paths[0]).parent

    @property
    def default_name(self):
        stem = Path(self.paths[0]).stem.rstrip(" .")
        while len(stem.encode("utf-16-le")) // 2 > 200:
            stem = stem[:-1]
        return stem + "_보정완료"

    @property
    def saving_hint(self):
        if any(Path(path).parent != self.directory for path in self.paths[1:]):
            return "완성된 파일은 순서 목록의 첫 번째 사진과 같은 폴더에 저장됩니다."
        return "완성된 파일은 원본과 같은 폴더에 저장됩니다."

    def preview(self, index):
        if self.is_pdf:
            return close_pdf_preview(self.paths[0], index)
        return open_image(self.paths[index], preview=True)

