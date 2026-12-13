"""Generate one PDF containing synthetic, controlled document correction cases."""

from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont


W, H = 1488, 2105
WHITE = "#ffffff"
INK = "#172535"
MUTED = "#46576b"
BLUE = "#195895"
RULE = "#7890a6"
FONT_DIR = Path("C:/Windows/Fonts")
OUT = Path(__file__).resolve().parents[1] / "PDFScanFix_보정_테스트_10페이지.pdf"


def face(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("malgunbd.ttf" if bold else "malgun.ttf")), size)


FONT = {name: face(size, bold) for (name, size, bold) in (
    ("title", 68, True), ("subtitle", 32, False), ("section", 37, True),
    ("body", 32, False), ("bold", 32, True), ("note", 25, False),
)}


def write(draw, xy, text, font="body", ink=INK):
    draw.text(xy, text, font=FONT[font], fill=ink, anchor="lt")


def form(number, title, context, *, layout="table"):
    image = Image.new("RGB", (W, H), WHITE)
    pen = ImageDraw.Draw(image)
    left, right = 158, W - 158
    write(pen, (left, 155), title, "title")
    write(pen, (left, 259), context, "subtitle", MUTED)
    pen.line((left, 331, right, 331), fill=BLUE, width=7)
    write(pen, (left, 390), "예시 문서  ·  문서번호 SAMPLE-2406", "bold")
    write(pen, (left, 460), "부서  문서관리팀                    검토자  예시 담당자", "body")
    write(pen, (left, 530), "작성일  2026-12-14                  구분  검증용 합성 데이터", "body")
    write(pen, (left, 639), "검토 항목", "section")

    if layout == "text":
        paragraphs = (
            "이 문서는 문서 보정을 검증하기 위해 만든 가상의 업무 기록입니다.",
            "원본과 결과를 나란히 놓고 제목, 본문, 하단 서식을 확인합니다.",
            "글줄의 기울기가 줄어들고 작은 글자와 문서번호가 유지되어야 합니다.",
            "중앙정렬을 켠 경우 내용이 잘리지 않는 범위에서 위치가 이동합니다.",
            "인쇄 설정이나 스캔 습관에 따라 글줄의 각도가 미세하게 달라집니다.",
            "검토가 끝나면 보정 결과를 열어서 실제 페이지의 테두리를 살펴봅니다.",
            "하단의 긴 확인선은 화면을 확대해 기울기 변화를 보기 좋습니다.",
            "문서 보정 중에도 원본 파일은 그대로 보존되어야 합니다.",
        )
        for index, paragraph in enumerate(paragraphs):
            write(pen, (left, 729 + index * 74), paragraph)
    else:
        xs = (left, 372, 780, 1030, right)
        top, cell = 721, 99
        values = (
            ("번호", "항목", "수량", "확인"),
            ("01", "본문 글자", "12 줄", "확인"),
            ("02", "표와 세로 구분선", "4 칸", "검토"),
            ("03", "도형 및 그림", "2 개", "검토"),
            ("04", "하단 확인란", "1 개", "확인"),
            ("05", "첨부 안내", "1 장", "확인"),
        )
        pen.rectangle((left, top, right, top + cell), fill="#eaf2fa")
        for index in range(len(values) + 1):
            y = top + index * cell
            pen.line((left, y, right, y), fill=RULE, width=5 if index in (0, len(values)) else 3)
        for x in xs:
            pen.line((x, top, x, top + cell * len(values)), fill=RULE, width=4)
        for row, contents in enumerate(values):
            for col, text in enumerate(contents):
                write(pen, (xs[col] + 21, top + cell * row + 28), text,
                      "bold" if row == 0 else "body")

    pen.line((left, 1402, right, 1402), fill=INK, width=7)
    write(pen, (left, 1442), "원본과 결과에서 비교할 기준선", "note", MUTED)
    pen.rounded_rectangle((left, 1550, right, 1740), radius=18, outline=RULE, width=4)
    write(pen, (left + 30, 1583), "확인란", "bold")
    write(pen, (left + 30, 1645), "글자, 표, 도형이 잘리거나 사라지지 않았는지 확인합니다.", "note", MUTED)
    pen.line((left, 1886, right, 1886), fill=RULE, width=3)
    write(pen, (left, 1918), "PDFScanFix  ·  실제 정보가 없는 테스트 문서", "note", MUTED)
    write(pen, (right - 75, 1918), f"{number:02}", "note", BLUE)
    return image


def tilted(number, title, angle, layout):
    side = "반시계" if angle > 0 else "시계"
    return form(number, title, f"{side} 방향 {abs(angle):g}° 기울기", layout=layout).rotate(
        angle, resample=Image.Resampling.BICUBIC, fillcolor=WHITE
    )


def oversized_border():
    image = Image.new("RGB", (W, H), WHITE)
    pen = ImageDraw.Draw(image)
    shade = "#494949"
    pen.rectangle((0, 0, W - 1, round(H * 0.15) - 1), fill=shade)
    pen.rectangle((0, 0, round(W * 0.03) - 1, H - 1), fill=shade)
    # A faint artificial page mark within the upper scan stripe.
    pen.polygon(((980, 84), (1040, 131), (987, 183), (927, 136)), outline="#5b5b5b", width=7)
    inner = form(6, "가장자리 과다검출", "상단 15% 얼룩 · 왼쪽 3% 얼룩 · 상단 옅은 도형")
    base = inner.crop((0, 120, W, H)).resize((W - 50, H - 324), Image.Resampling.LANCZOS)
    image.paste(base, (50, 324))
    # Keep the left scan strip continuous to its exact threshold.
    pen.rectangle((0, 0, round(W * 0.03) - 1, H - 1), fill=shade)
    return image


def bright_figure():
    image = form(7, "컬러 도형 보존", "오른쪽 모서리에 닿는 노란 도형 · 기울기 0°", layout="text")
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle((W - 139, 897, W + 16, 1113), radius=30, fill="#fff65b")
    pen.ellipse((958, 1517, 1074, 1628), outline="#b53153", width=7)
    pen.line(((772, 1753), (829, 1726), (890, 1758), (970, 1718)), fill="#2263a6", width=8)
    return image


def perspective_photo():
    paper = form(8, "촬영 문서 예시", "원근과 그림자가 있는 합성 사진", layout="table").resize(
        (760, 1075), Image.Resampling.LANCZOS
    )
    pen = ImageDraw.Draw(paper)
    pen.ellipse((566, 783, 669, 886), outline="#af2944", width=7)
    pen.line(((112, 891), (165, 869), (218, 897), (278, 870)), fill="#2f3eab", width=7)
    material = np.asarray(paper).astype(np.float32)
    shadow = (0.94 - 0.18 * np.exp(-((np.arange(760) - 225) / 170) ** 2)).astype(np.float32)
    material = np.uint8(np.round(material * shadow[None, :, None]))
    original = np.float32(((0, 0), (759, 0), (759, 1074), (0, 1074)))
    quad = np.float32(((292, 228), (1187, 366), (1319, 1716), (188, 1634)))
    matrix = cv2.getPerspectiveTransform(original, quad)
    projected = cv2.warpPerspective(material, matrix, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full((1075, 760), 255, np.uint8), matrix, (W, H))
    x = np.linspace(-1, 1, W, dtype=np.float32)
    y = np.linspace(-1, 1, H, dtype=np.float32)
    surface = (1 - 0.10 * (x[None, :] ** 2 + y[:, None] ** 2))[:, :, None]
    desk = np.uint8(surface * np.asarray((76, 94, 114), dtype=np.float32))
    field = mask >= 254
    desk[field] = projected[field]
    return Image.fromarray(desk)


def scan_debris():
    image = form(9, "네 방향 스캔 찌꺼기", "네 변에 붙은 검은 띠와 짙은 얼룩을 확인하세요.", layout="table")
    pixels = np.array(image)
    xs = np.arange(W)[None, :]
    ys = np.arange(H)[:, None]
    upper = 33 + np.rint(3 * np.sin(xs / 43) + 2 * np.sin(xs / 18))
    lower = 50 + np.rint(4 * np.sin(xs / 76) + 2 * np.cos(xs / 23))
    left = 24 + np.rint(4 * np.sin(ys / 54))
    right = 40 + np.rint(3 * np.cos(ys / 69) + 2 * np.sin(ys / 21))
    affected = (ys < upper) | (ys >= H - lower) | (xs < left) | (xs >= W - right)
    tone = np.uint8(62 + np.rint(4 * np.sin(xs / 27) + 3 * np.cos(ys / 36)))
    pixels[affected] = tone[affected, None]
    image = Image.fromarray(pixels)
    pen = ImageDraw.Draw(image)
    for x, y, radius in (
        (125, 15, 3), (581, 22, 5), (1140, 16, 4),
        (203, H - 25, 5), (839, H - 20, 4), (1300, H - 29, 4),
        (11, 251, 4), (15, 1091, 3), (10, 1719, 4),
        (W - 20, 338, 6), (W - 16, 1250, 5), (W - 17, 2020, 4),
    ):
        pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#343434")
    return image


def detached_debris():
    image = form(10, "먼지와 실제 내용 비교", "가장자리에서 떨어진 점과 보호해야 할 글자·도형의 예시", layout="text")
    pen = ImageDraw.Draw(image)
    for x, y, radius in (
        (283, 58, 5), (633, 92, 4), (1190, 75, 5),
        (35, 378, 4), (52, 518, 6), (30, 1110, 3),
        (W - 38, 184, 5), (W - 60, 748, 4), (W - 27, 1240, 4),
        (279, H - 42, 5), (726, H - 58, 4), (1083, H - 34, 5),
    ):
        pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill="#3f3f3f")
    pen.rounded_rectangle((678, 31, 1121, 115), radius=18, outline="#3079a3", width=4, fill="#f0f7fc")
    write(pen, (703, 54), "상단 관리표시 · 보존 대상", "note", BLUE)
    pen.polygon(((W - 83, 964), (W - 34, 1006), (W - 67, 1069), (W - 128, 1029)),
                fill="#fff079", outline="#bd830a", width=4)
    write(pen, (980, H - 98), "하단 인쇄 번호  010", "note", MUTED)
    return image


def main():
    samples = [
        ("정상 스캔 0°", form(1, "정상 스캔 비교 기준", "기울기 0° · 정상 문서의 전후를 비교하세요")),
        ("텍스트 시계 2.2°", tilted(2, "업무 검토 기록", -2.2, "text")),
        ("표 반시계 1.4°", tilted(3, "업무 체크리스트", 1.4, "table")),
        ("표 시계 3.6°", tilted(4, "거래 정산표", -3.6, "table")),
        ("미세 반시계 0.35°", tilted(5, "미세 기울기 기록", 0.35, "text")),
        ("가장자리 과다검출과 옅은 도형", oversized_border()),
        ("가장자리에 닿는 컬러 도형", bright_figure()),
        ("사진 원근 보정과 그림자", perspective_photo()),
        ("네 방향에 붙은 스캔 찌꺼기", scan_debris()),
        ("떨어진 먼지와 보호할 글자·도형", detached_debris()),
    ]
    pending = OUT.with_suffix(".pdf.tmp")
    with pymupdf.open() as doc:
        for title, image in samples:
            page = doc.new_page(width=210 / 25.4 * 72, height=297 / 25.4 * 72)
            buffer = BytesIO()
            image.save(buffer, format="PNG", compress_level=6)
            page.insert_image(page.rect, stream=buffer.getvalue(), keep_proportion=False)
        doc.set_toc([[1, title, index] for index, (title, _) in enumerate(samples, 1)])
        doc.set_metadata({"title": "PDFScanFix 보정 테스트 문서", "subject": "기울기, 과다검출, 시각 요소 보존, 원근",
                          "keywords": "synthetic QA, PDFScanFix"})
        doc.save(pending, deflate=True, garbage=3)
    with pymupdf.open(pending) as doc:
        assert len(doc) == len(samples)
        assert len(doc.get_toc()) == len(samples)
        for page in doc:
            assert abs(page.rect.width - 210 / 25.4 * 72) < 0.001
            assert abs(page.rect.height - 297 / 25.4 * 72) < 0.001
            assert page.get_images()[0][2:4] == (W, H)
    pending.replace(OUT)
    print(f"{OUT.name}: {len(samples)} A4 pages, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
