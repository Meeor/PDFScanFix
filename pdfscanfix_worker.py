"""Isolated processing flow. The UI owns cancellation and the final filename."""

import io
import logging
import math
import os
import queue
import time
import traceback
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pymupdf as fitz
import numpy as np
from PIL import Image

import pdf_openocr_margin_center_v11_0 as engine
from pdfscanfix_core import (
    AppError, EDGE_DIRECTIONS, InputSource, Settings, data_directory, io_message, open_image, open_pdf, pixmap_image,
)


LABELS = {
    "load": "문서 불러오는 중",
    "photo": "사진 문서 보정 중",
    "deskew": "기울기 보정 중",
    "center": "문서 중앙정렬 중",
    "sharpen": "선명도 개선 중",
    "edge": "가장자리 분석 및 정리 중",
    "recenter": "가장자리 정리 후 중앙정렬 중",
    "validate": "페이지 확인 중",
    "write": "페이지를 결과에 반영 중",
}
WEIGHTS = {"load": 10, "photo": 15, "deskew": 15, "center": 20, "sharpen": 15,
           "edge": 12, "recenter": 12, "validate": 3, "write": 10}


@dataclass(frozen=True)
class ProcessingJob:
    paths: tuple[str, ...]
    settings: Settings
    staging: str


class Cancelled(Exception):
    pass


def stages_for(settings):
    enabled = {"load", "validate", "write"}
    if settings.horizontal or settings.vertical:
        enabled.add("center")
        if settings.edge:
            enabled.add("recenter")
    for stage, active in (
        ("photo", settings.photo_active), ("deskew", settings.deskew),
        ("sharpen", settings.sharpen), ("edge", settings.edge),
    ):
        if active:
            enabled.add(stage)
    return tuple(stage for stage in WEIGHTS if stage in enabled)


def diagnostic_log(token):
    logger = logging.getLogger(f"pdfscanfix.{token}")
    logger.setLevel(logging.INFO)
    try:
        location = data_directory() / "diagnostics"
        location.mkdir(parents=True, exist_ok=True)
        for path in location.glob("job-*.log*"):
            try:
                if path.stat().st_mtime < time.time() - 14 * 86400:
                    path.unlink()
            except OSError:
                pass
        handler = RotatingFileHandler(location / f"job-{token}.log", maxBytes=384_000,
                                      backupCount=1, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        # A diagnostic write failure must not print paths or interrupt processing.
        handler.handleError = lambda record: None
        logger.addHandler(handler)
    except OSError:
        logger.addHandler(logging.NullHandler())
    return logger


def exception_details(error):
    # Exception strings can embed full paths, OCR arguments or image content.
    frames = traceback.extract_tb(error.__traceback__)
    trace = ", ".join(f"{Path(frame.filename).name}:{frame.lineno}:{frame.name}" for frame in frames)
    return f"{type(error).__name__} errno={getattr(error, 'errno', None)} frames={trace}"


def resize_photo(image, dpi, rect=None):
    """Fit to a PDF page without stretching, or size direct photos by their long edge."""
    if rect is None:
        scale = 297 * dpi / (25.4 * max(image.size))
        return image.resize((max(1, round(image.width * scale)),
                             max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    size = (max(1, round(rect.width * dpi / 72)), max(1, round(rect.height * dpi / 72)))
    scale = min(size[0] / image.width, size[1] / image.height)
    fitted = image.resize((max(1, round(image.width * scale)),
                           max(1, round(image.height * scale))), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(fitted, ((size[0] - fitted.width) // 2, (size[1] - fitted.height) // 2))
    return canvas


def safe_center_shift(image, envelope, layout, settings, dpi):
    width, height = image.size
    scale = dpi / settings.ocr_dpi
    reliable_envelope = envelope if envelope and envelope["boxes"] >= 2 else None
    shift_x = engine.calculate_combined_shift(
        reliable_envelope, layout, width, settings.x_max / 100, settings.x_min * scale,
    ) if settings.horizontal else 0
    shift_y, reason = engine.calculate_vertical_shift(
        layout, height, settings.vertical, settings.y_max / 100, settings.y_min * scale,
        ocr_box_count=envelope["boxes"] if envelope else 0, page_width=width,
    )
    bounds = list(envelope["text_rects"] if envelope else ())
    if layout:
        bounds.append(layout["protected_bounds"])
    if bounds:
        x0, y0 = min(b[0] for b in bounds), min(b[1] for b in bounds)
        x1, y1 = max(b[2] for b in bounds), max(b[3] for b in bounds)
        shift_x = max(min(0, -x0), min(max(0, width - x1), shift_x))
        shift_y = max(min(0, -y0), min(max(0, height - y1), shift_y))
    return round(shift_x), round(shift_y), reason


def safe_recenter_shift(image, envelope, layout, settings, dpi, first_shift):
    """Re-measure after cleanup; clamp total movement and never discard ink."""
    dx, dy, reason = safe_center_shift(image, envelope, layout, settings, dpi)
    width, height = image.size
    result = []
    for delta, initial, size, pct, enabled in zip(
            (dx, dy), first_shift, (width, height), (settings.x_max, settings.y_max),
            (settings.horizontal, settings.vertical), strict=True):
        cap = int(size * pct / 100)
        result.append(max(-cap-initial, min(cap-initial, delta)) if enabled else 0)
    dx, dy = result
    # Unlike layout bounds alone, this checks the actual pixels which would be
    # lost (including faint graphics/colored content at the canvas boundary).
    rgb = np.asarray(image)
    for axis, delta in enumerate((dx, dy)):
        if not delta:
            continue
        view = rgb.transpose(1, 0, 2) if axis == 0 else rgb
        if delta > 0:
            view = view[::-1]
        strip = view[:abs(delta)]
        low, high = strip.min(axis=2), strip.max(axis=2)
        occupied = np.any((low < 245) | (high-low > 8), axis=1)
        hits = np.flatnonzero(occupied)
        if len(hits):
            result[axis] = int(hits[0]) * (1 if delta > 0 else -1)
    return *result, reason


def edge_safe(image, angle, settings):
    safe, residual, reason = engine.check_edge_cleanup_safety(image, max_residual_angle=0.35)
    if settings.deskew and abs(angle) > 1e-6:
        return residual is None or abs(residual) <= 1.0, residual, "기울기 보정 적용 완료"
    return bool(safe and (residual is None or abs(residual) <= 0.35)), residual, reason


def insert_staged_page(output, image, rect, input_pdf, index, shift, dpi, raster):
    # Save incrementally to an isolated file so earlier pages' images are not held
    # in process memory, and so cancellation cannot expose a partial final PDF.
    exists = output.exists()
    with fitz.open(output) if exists else fitz.open() as document:
        if raster:
            engine.add_png_page(document, image, rect)
        elif shift == (0, 0):
            document.insert_pdf(input_pdf, from_page=index, to_page=index)
        else:
            dx, dy = (shift[0] * 72 / dpi, shift[1] * 72 / dpi)
            page = document.new_page(width=rect.width, height=rect.height)
            target = fitz.Rect(dx, dy, rect.width + dx, rect.height + dy)
            page.show_pdf_page(target, input_pdf, index)
        if exists:
            document.save(str(output), incremental=True, encryption=fitz.PDF_ENCRYPT_KEEP, deflate=True)
        else:
            document.save(str(output), deflate=True)


def process_document(job, report, cancelled=None, logger=None):
    settings = job.settings.regularized()
    source = InputSource.inspect(job.paths)
    output = Path(job.staging)
    steps = stages_for(settings)
    weights = sum(WEIGHTS[stage] for stage in steps)
    logger = logger or logging.getLogger(__name__)
    logger.info("가장자리 엔진 패치=V4 출력DPI=%d OCR_DPI=%d 정리강도=%s 선명도=%s 사진보정=%s",
                settings.output_dpi, settings.ocr_dpi, settings.edge_strength,
                settings.sharpness if settings.sharpen else "미사용", settings.photo_active)
    detector = None
    if cancelled and cancelled():
        raise Cancelled
    if "center" in steps or "edge" in steps:
        report("status", "글자 위치 분석 준비 중")
        try:
            detector = engine.create_detector()
        except Exception as exc:
            logger.error("OCR 초기화 실패 %s", exception_details(exc))
            raise AppError("글자 위치 분석을 시작할 수 없습니다. 프로그램 파일을 다시 확인해 주세요.") from exc
    source_doc = open_pdf(source.paths[0]) if source.is_pdf else None
    try:
        for index in range(source.count):
            number = index + 1
            raster = not source.is_pdf or settings.raster_active
            work_dpi = settings.output_dpi if raster else settings.ocr_dpi
            progressed = 0
            sequence = 0

            def start(stage):
                if cancelled and cancelled():
                    raise Cancelled
                report("status", f"{number}페이지 · {LABELS[stage]}")

            def advance(stage):
                nonlocal progressed
                progressed += WEIGHTS[stage]
                report("advance", number, 100 * progressed // weights)

            def preview(image, *, mask=None, candidate=None, applied=None, reliable=False):
                nonlocal sequence
                sequence += 1
                report("frame", number, sequence, image, mask, candidate, applied, reliable)

            report("begin", number, source.count)
            start("load")
            rect = None
            if source.is_pdf:
                page = source_doc[index]
                rect = page.rect
                if raster or "center" in steps:
                    scale = work_dpi / 72
                else:
                    scale = min(1.8, 1400 / max(rect.width, rect.height))
                image = pixmap_image(page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False))
            else:
                image = open_image(source.paths[index])
            report("original", number, image)
            advance("load")

            photo_changed = False
            if settings.photo_active:
                from pdfscanfix_photo import correct_photo

                start("photo")
                try:
                    photo = correct_photo(np.asarray(image), remove_background=settings.background,
                                          perspective=settings.perspective, shadows=settings.shadows,
                                          dpi=work_dpi)
                    logger.info("페이지 %d 사진 분석 %s", number, photo.diagnostics)
                    corrected = Image.fromarray(photo.image)
                    if photo.review_required:
                        report("review", number, photo.reason)
                    elif photo.reason:
                        report("photo_skipped", number)
                    photo_changed = corrected.size != image.size
                    image = corrected
                    preview(image, candidate=photo.candidate, applied=photo.applied_quad, reliable=True)
                except (MemoryError, Image.DecompressionBombError):
                    raise
                except Exception as exc:
                    logger.warning("페이지 %d 사진 보정 생략 %s", number, exception_details(exc))
                    report("review", number, "사진 보정 중 문제가 생겨 마지막으로 보존한 상태를 사용했습니다.")
                advance("photo")
            if not source.is_pdf:
                image = resize_photo(image, work_dpi)
                page_scale = 297 * 72 / (25.4 * max(image.size))
                rect = fitz.Rect(0, 0, image.width * page_scale, image.height * page_scale)
            elif photo_changed:
                image = resize_photo(image, work_dpi, rect)

            angle = 0.0
            if settings.deskew:
                start("deskew")
                image, angle, meta = engine.pdfscanfix_deskew_analysis(
                    image, min_angle=settings.angle_min, max_angle=settings.angle_max, max_passes=5,
                )
                logger.info(
                    "페이지 %d 기울기 최초=%s 누적=%+.3f 잔존=%s 시도=%d 적용=%d 측정재시도=%d "
                    "신뢰도=%s→%s 방식=%s→%s 종료=%s",
                    number, meta.get("initial_angle"), angle, meta.get("residual_angle"),
                    len(meta["passes"]), sum(bool(p.get("accepted")) for p in meta["passes"]),
                    meta["measurement_retries"], meta["initial_confidence"], meta["residual_confidence"],
                    meta["initial_reason"], meta["residual_reason"], meta["stop_reason"],
                )
                preview(image)
                advance("deskew")

            shift_x = shift_y = 0
            if "center" in steps:
                start("center")
                envelope = engine.detect_text_envelope(detector, image, preserve_single=True)
                layout = engine.detect_layout_envelope(image)
                shift_x, shift_y, reason = safe_center_shift(image, envelope, layout, settings, work_dpi)
                image = engine.shift_image_xy(image, shift_x, shift_y)
                logger.info("페이지 %d 중앙 정렬 x=%d y=%d 상하=%s OCR=%d",
                            number, shift_x, shift_y, reason, envelope["boxes"] if envelope else 0)
                preview(image)
                advance("center")

            if settings.sharpen:
                start("sharpen")
                if settings.edge and (shift_x or shift_y):
                    # Do not sharpen the seam made by translation into a new
                    # ink-like edge that will be protected during cleanup.
                    bounds = (max(0, shift_x), max(0, shift_y), image.width + min(0, shift_x),
                              image.height + min(0, shift_y))
                    content = engine.sharpen_document(image.crop(bounds), settings.sharpness)
                    image.paste(content, bounds[:2])
                else:
                    image = engine.sharpen_document(image, settings.sharpness)
                preview(image)
                advance("sharpen")

            edge_changed = False
            if settings.edge:
                start("edge")
                permitted, residual, reason = edge_safe(image, angle, settings)
                logger.info("페이지 %d 가장자리 기울기 잔존=%s 사용=%s 사유=%s",
                            number, residual, permitted, reason)
                if permitted:
                    # Use fresh geometry after centering and sharpening for text protection.
                    edge_text = engine.detect_text_envelope(detector, image, preserve_single=True)
                    cleaned, stats, mask, _ = engine.cleanup_edge_scan_noise(
                        image, side_ratios=tuple(getattr(settings, key) / 100 for key in EDGE_DIRECTIONS),
                        strength=settings.edge_strength, use_user_limit_on_excess=settings.edge_use_limit,
                        detect_boundary=settings.edge_boundary, text_rects=(edge_text or {}).get("text_rects", ()),
                        padding_px=max(3, int(min(image.size) * 0.0015)),
                        translated_by=(shift_x, shift_y), analysis_dpi=work_dpi,
                    )
                    logger.info("페이지 %d 가장자리 검증 결과 %s", number, stats)
                    edge_changed = bool(mask is not None and stats and stats.get("cleaned_pixels", 0))
                    if edge_changed:
                        report("status", f"{number}페이지 · 가장자리 정리 영역 표시 중")
                        preview(image, mask=mask, reliable=True)
                    else:
                        report("status", f"{number}페이지 · 안전하게 정리할 가장자리 없음")
                    image = cleaned
                    preview(image)
                else:
                    report("status", f"{number}페이지 · 기울기 안전 조건으로 가장자리 정리 생략")
                advance("edge")

            if "recenter" in steps:
                start("recenter")
                if edge_changed:
                    envelope = engine.detect_text_envelope(detector, image, preserve_single=True)
                    layout = engine.detect_layout_envelope(image)
                    dx, dy, reason = safe_recenter_shift(image, envelope, layout, settings, work_dpi, (shift_x, shift_y))
                    if dx or dy:
                        image = engine.shift_image_xy(image, dx, dy)
                        shift_x += dx
                        shift_y += dy
                        preview(image)
                    logger.info("페이지 %d 2차 중앙정렬 x=%d y=%d 누적=(%d,%d) %s", number, dx, dy, shift_x, shift_y, reason)
                advance("recenter")

            start("validate")
            if not (image.width and image.height and rect.width > 0 and rect.height > 0):
                raise AppError("출력할 페이지의 크기를 확인할 수 없습니다.")
            advance("validate")

            start("write")
            try:
                insert_staged_page(output, image, rect, source_doc, index, (shift_x, shift_y), work_dpi, raster)
            except (OSError, RuntimeError) as exc:
                logger.error("페이지 %d 출력 실패 %s", number, exception_details(exc))
                if isinstance(exc, OSError):
                    raise AppError(io_message(exc, saving=True)) from exc
                raise AppError("페이지를 저장하지 못했습니다. 저장 공간과 폴더 권한을 확인해 주세요.") from exc
            preview(image, reliable=True)
            advance("write")
            report("complete_page", number, source.count)

        if cancelled and cancelled():
            raise Cancelled
        report("saving", source.count)
        try:
            with open(output, "rb+") as stream:
                os.fsync(stream.fileno())
            with fitz.open(output) as result:
                if not result.is_pdf or result.page_count != source.count or result.is_repaired:
                    raise AppError("저장된 PDF의 페이지를 확인하지 못했습니다. 다시 시도해 주세요.")
                for page in result:
                    if cancelled and cancelled():
                        raise Cancelled
                    if page.rect.is_empty:
                        raise AppError("저장된 PDF에서 빈 크기의 페이지를 발견했습니다.")
        except (fitz.FileDataError, fitz.EmptyFileError) as exc:
            raise AppError("저장된 PDF를 다시 열 수 없습니다. 저장 공간을 확인해 주세요.") from exc
        except OSError as exc:
            logger.error("최종 PDF 확인 실패 %s", exception_details(exc))
            raise AppError(io_message(exc, saving=True)) from exc
    finally:
        if source_doc is not None:
            source_doc.close()


def preview_copy(image, mask=None):
    limit = 960
    small = image
    if max(image.size) > limit:
        aspect = image.width / image.height
        if image.width > image.height:
            height = limit / aspect
            options = (max(1, math.floor(height)), math.ceil(height))
            size = (limit, min(options, key=lambda value: abs(aspect - limit / value)))
        else:
            width = limit * aspect
            options = (max(1, math.floor(width)), math.ceil(width))
            size = (min(options, key=lambda value: abs(aspect - value / limit)), limit)
        small = image.resize(size, Image.Resampling.LANCZOS, reducing_gap=2)
    if mask is not None:
        mask = mask if isinstance(mask, Image.Image) else Image.fromarray(mask)
        if mask.mode != "L":
            mask = mask.convert("L")
        # BOX retains sparse noise in a reduced preview. This is display-only;
        # the full-size deletion mask is unchanged.
        mask = mask.resize(small.size, Image.Resampling.BOX).point(lambda v: 255 if v else 0)
    return small, mask


def encode_preview(image, mask=None):
    small, mask = preview_copy(image, mask)
    pixels = io.BytesIO()
    small.save(pixels, format="JPEG", quality=87, subsampling=0)
    if mask is None:
        return pixels.getvalue(), None
    overlay = io.BytesIO()
    mask.save(overlay, format="PNG")
    return pixels.getvalue(), overlay.getvalue()


def run_worker(job, events, previews, stop, token):
    log = diagnostic_log(token)
    previews.cancel_join_thread()
    saving = False

    def report(kind, *args):
        nonlocal saving
        if kind == "frame":
            page, sequence, image, mask, candidate, applied, reliable = args
            small, mask = encode_preview(image, mask)
            packet = ("frame", page, sequence, small, mask, candidate, applied)
            if reliable:
                events.send(packet)
            else:
                try:
                    previews.put_nowait(packet)
                except queue.Full:
                    pass
        elif kind == "original":
            events.send(("original", args[0], encode_preview(args[1])[0]))
        else:
            if kind == "saving":
                saving = True
            events.send((kind, *args))

    try:
        process_document(job, report, stop.is_set, log)
        events.send(("ready",))
    except Cancelled:
        events.send(("cancelled",))
    except (BrokenPipeError, EOFError):
        pass
    except BaseException as exc:
        log.error("작업 실패 %s", exception_details(exc))
        try:
            events.send(("error", io_message(exc, saving=saving)))
        except (BrokenPipeError, EOFError):
            pass
    finally:
        events.close()

