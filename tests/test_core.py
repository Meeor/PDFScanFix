import json
import threading
from dataclasses import asdict

import fitz
import pytest
from PIL import Image

from pdfscanfix_core import (
    AppError, InputSource, Settings, load_settings, publish_output, safe_pdf_name,
)
from pdfscanfix_worker import ProcessingJob, process_document, stages_for


def test_new_settings_enable_every_boolean_option():
    options = asdict(Settings())
    assert all(value for value in options.values() if isinstance(value, bool))
    assert stages_for(Settings()) == ("load", "photo", "deskew", "center", "sharpen", "edge", "validate", "write")


@pytest.mark.parametrize("name", ["", "..", r"..\outside", "C:a", "CON", "LPT1.txt", "a?", "name. "])
def test_reject_windows_filename(name):
    with pytest.raises(AppError):
        safe_pdf_name(name)


def test_readable_owner_protected_pdf_cannot_enter_correction(tmp_path):
    source = tmp_path / "읽기 전용.pdf"
    with fitz.open() as doc:
        doc.new_page()
        doc.save(source, encryption=fitz.PDF_ENCRYPT_AES_256,
                 owner_pw="synthetic-owner", user_pw="", permissions=fitz.PDF_PERM_PRINT)
    with pytest.raises(AppError, match="암호로 보호된 PDF"):
        InputSource.inspect((str(source),))


def test_previous_combined_edge_settings_migrate_to_each_side(tmp_path, monkeypatch):
    monkeypatch.setattr("pdfscanfix_core.data_directory", lambda: tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"edge_tb": 9.25, "edge_lr": 3.75, "edge_top": 7}), encoding="utf-8")
    settings = load_settings()
    assert (settings.edge_top, settings.edge_bottom, settings.edge_left, settings.edge_right) == (7, 9.25, 3.75, 3.75)
    assert settings.edge_use_limit is False


def test_edge_percent_accepts_two_digits_but_rejects_three():
    assert Settings(edge=True, edge_top=8.37).regularized().edge_top == 8.37
    with pytest.raises(AppError, match="소수점 둘째 자리"):
        Settings(edge=True, edge_top=8.375).regularized()


def test_case_insensitive_extension_and_concurrent_no_overwrite(tmp_path):
    assert safe_pdf_name("거래명세서.PDF.pdf") == "거래명세서.pdf"
    (tmp_path / "원본.pdf").write_bytes(b"original")
    first = tmp_path / "first.tmp"
    second = tmp_path / "second.tmp"
    first.write_bytes(b"first")
    second.write_bytes(b"second")
    results = []
    workers = [threading.Thread(target=lambda p=p: results.append(publish_output(p, tmp_path, "원본.pdf")))
               for p in (first, second)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert {p.name for p in results} == {"원본 (1).pdf", "원본 (2).pdf"}
    assert (tmp_path / "원본.pdf").read_bytes() == b"original"


@pytest.mark.parametrize("dpi", [220, 300, 600])
def test_dpi_pdf_dimensions_and_active_progress(tmp_path, dpi):
    original = tmp_path / "스캔.pdf"
    with fitz.open() as doc:
        for _ in range(2):
            page = doc.new_page(width=144, height=216)
            page.insert_text((20, 40), "Test page")
        doc.save(original)
    settings = Settings(horizontal=False, vertical=False, photo=False, edge=False, sharpen=True,
                        deskew=False, output_dpi=dpi)
    output = tmp_path / "stage.pdf"
    events = []
    process_document(ProcessingJob((str(original),), settings, str(output)), lambda *e: events.append(e))
    with fitz.open(output) as doc:
        assert len(doc) == 2
        assert doc[0].rect == fitz.Rect(0, 0, 144, 216)
        image = doc[0].get_images(full=True)[0]
        assert image[2:4] == (2 * dpi, 3 * dpi)
        assert image[8] == "FlateDecode"
    assert stages_for(settings) == ("load", "sharpen", "validate", "write")
    progress = [e[2] for e in events if e[0] == "advance" and e[1] == 2]
    assert progress == sorted(set(progress)) and progress[-1] == 100
    assert events[-1] == ("saving", 2)


def test_images_order_exif_and_photo_physical_size(tmp_path):
    files = (tmp_path / "첫 사진.png", tmp_path / "둘째 사진.jpg")
    Image.new("RGB", (80, 120), "red").save(files[0])
    Image.new("RGB", (120, 80), "blue").save(files[1])
    source = InputSource.inspect(tuple(map(str, files)))
    assert source.count == 2
    stage = tmp_path / "out.pdf"
    options = Settings(horizontal=False, vertical=False, photo=False, edge=False, deskew=False,
                       sharpen=False, output_dpi=220)
    process_document(ProcessingJob(tuple(map(str, files[::-1])), options, str(stage)), lambda *e: None)
    with fitz.open(stage) as doc:
        assert doc[0].rect.width > doc[0].rect.height
        assert doc[1].rect.height > doc[1].rect.width
        assert doc[0].rect.width == pytest.approx(297 * 72 / 25.4, abs=0.01)
        assert doc[0].get_pixmap().samples[:3] == bytes([0, 0, 254])


def test_vector_retains_text_when_no_raster_operations_enabled(tmp_path):
    original = tmp_path / "source.pdf"
    with fitz.open() as doc:
        doc.new_page().insert_text((30, 40), "Keep text")
        doc.save(original)
    stage = tmp_path / "out.pdf"
    options = Settings(horizontal=False, vertical=False, photo=False, edge=False, deskew=False, sharpen=False)
    process_document(ProcessingJob((str(original),), options, str(stage)), lambda *e: None)
    with fitz.open(stage) as doc:
        assert "Keep text" in doc[0].get_text()

