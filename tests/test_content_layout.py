from PIL import Image, ImageDraw

from pdf_openocr_margin_center_v11_0 import detect_layout_envelope, shift_image_xy
from pdfscanfix_core import Settings
from pdfscanfix_worker import safe_center_shift


def test_light_colored_drawing_can_drive_horizontal_centering_without_ocr():
    original = Image.new("RGB", (800, 600), "white")
    ImageDraw.Draw(original).polygon(((70, 160), (275, 205), (160, 400)), fill="#fff65b")
    layout = detect_layout_envelope(original)
    assert layout is not None and layout["right"] <= 280
    x, y, _ = safe_center_shift(original, None, layout, Settings(), 300)
    assert (x, y) == (96, 0)


def test_bright_figure_at_outer_edge_is_protected_when_text_would_shift_toward_it():
    original = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(original)
    for y in range(120, 380, 25):
        draw.line((80, y, 270, y), fill="black", width=3)
    draw.ellipse((775, 130, 799, 215), fill="#fff65b")
    ocr = {"left": 80, "right": 270, "boxes": 12, "text_rects": [(80, 120, 270, 380)]}
    layout = detect_layout_envelope(original)
    x, y, _ = safe_center_shift(original, ocr, layout, Settings(), 300)
    assert (x, y) == (0, 0)
    assert shift_image_xy(original, x, y).getpixel((799, 174)) == original.getpixel((799, 174))


def test_sparse_colored_scanner_pixels_do_not_establish_an_envelope():
    original = Image.new("RGB", (800, 600), "white")
    for position in ((40, 40), (200, 100), (799, 450)):
        original.putpixel(position, (255, 246, 91))
    assert detect_layout_envelope(original) is None
