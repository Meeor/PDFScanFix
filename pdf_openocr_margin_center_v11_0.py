import io

import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

from pdfscanfix_deskew_engine import detect_skew_angle as pdfscanfix_detect_skew_angle, retry_deskew
from pdfscanfix_edges import cleanup_edge_scan_noise
from pdfscanfix_ocr import create_detector


def percentile(values, p):
    if not values:
        return None

    values = sorted(float(v) for v in values)

    if len(values) == 1:
        return values[0]

    pos = (len(values) - 1) * (p / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    frac = pos - lo

    return values[lo] * (1.0 - frac) + values[hi] * frac


def normalize_boxes(result):
    if isinstance(result, tuple):
        result = result[0]

    if isinstance(result, dict):
        return result.get("boxes", [])

    if isinstance(result, list):
        if not result:
            return []

        first = result[0]

        if isinstance(first, dict):
            return first.get("boxes", [])

        return result

    return []


def box_x_bounds(box):
    try:
        points = box.tolist() if hasattr(box, "tolist") else box
        xs = []

        for pt in points:
            if hasattr(pt, "tolist"):
                pt = pt.tolist()

            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                xs.append(float(pt[0]))

        if len(xs) >= 2:
            return min(xs), max(xs)

    except Exception:
        pass

    return None


def box_bounds(box):
    """
    OpenOCR polygon box -> (left, top, right, bottom)
    """
    try:
        points = (
            box.tolist()
            if hasattr(box, "tolist")
            else box
        )

        xs = []
        ys = []

        for pt in points:
            if hasattr(
                pt,
                "tolist"
            ):
                pt = pt.tolist()

            if (
                isinstance(
                    pt,
                    (list, tuple)
                )
                and len(pt) >= 2
            ):
                xs.append(
                    float(pt[0])
                )
                ys.append(
                    float(pt[1])
                )

        if (
            len(xs) >= 2
            and len(ys) >= 2
        ):
            return (
                min(xs),
                min(ys),
                max(xs),
                max(ys)
            )

    except Exception:
        pass

    return None


def detect_text_envelope(detector, image, *, preserve_single=False):
    bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    result = detector(img_numpy=bgr)

    boxes = normalize_boxes(
        result
    )

    left_edges = []
    right_edges = []
    text_rects = []

    for box in boxes:
        bounds = box_bounds(
            box
        )

        if not bounds:
            continue

        left, top, right, bottom = bounds

        if (
            right <= left
            or bottom <= top
        ):
            continue

        if (
            right - left
        ) < 3:
            continue

        left_edges.append(
            left
        )

        right_edges.append(
            right
        )

        text_rects.append(
            (
                float(left),
                float(top),
                float(right),
                float(bottom)
            )
        )

    if len(
        left_edges
    ) < (1 if preserve_single else 2):
        return None

    if len(
        left_edges
    ) < 10:
        left = min(
            left_edges
        )
        right = max(
            right_edges
        )
    else:
        left = percentile(
            left_edges,
            6
        )

        right = percentile(
            right_edges,
            94
        )

    if right <= left:
        return None

    return {
        "left": float(left),
        "right": float(right),
        "boxes": len(left_edges),
        "text_rects": text_rects,
    }


def detect_layout_envelope(img):
    """
    OCR 글자뿐 아니라 표선, 박스, 구분선 등 실제 인쇄 레이아웃을 함께 본다.
    시험지처럼 한쪽 칼럼에만 글자가 있어도 전체 구조가 정상이라면
    페이지를 과도하게 밀지 않도록 하기 위한 보조 분석이다.
    """
    gray = np.asarray(img.convert("L"), dtype=np.uint8)
    h, w = gray.shape

    # 연한 뒷면 비침은 레이아웃으로 오인하지 않도록 다소 진한 픽셀만 사용
    mask = gray < 218

    # 스캔 가장자리 잡음 제외
    bx = max(2, int(w * 0.015))
    by = max(2, int(h * 0.015))
    mask[:by, :] = False
    mask[-by:, :] = False
    mask[:, :bx] = False
    mask[:, -bx:] = False

    col_score = mask.sum(axis=0)
    row_score = mask.sum(axis=1)

    xs = np.where(col_score >= max(2, int(h * 0.0015)))[0]
    ys = np.where(row_score >= max(2, int(w * 0.0015)))[0]

    bounds = []
    protected = []
    if len(xs) >= 5 and len(ys) >= 5:
        bounds.append((np.percentile(xs, 1.5), np.percentile(ys, 1.5),
                       np.percentile(xs, 98.5), np.percentile(ys, 98.5)))
        protected.append((xs[0], ys[0], xs[-1] + 1, ys[-1] + 1))
    chromatic = chromatic_content_bounds(img)
    if chromatic is not None:
        bounds.append(chromatic)
        protected.append(chromatic)
    if not bounds:
        return None
    left, top, right, bottom = combined_bounds(bounds)

    # 세로 구분선 감지
    dark = gray < 170
    col_ratio = dark.sum(axis=0) / max(1, h)
    vertical = np.where(col_ratio > 0.22)[0]
    vertical = vertical[
        (vertical > int(w * 0.07)) &
        (vertical < int(w * 0.93))
    ]

    return {
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "protected_bounds": combined_bounds(protected),
        "vertical_structure": len(vertical) > 0
    }


def combined_bounds(rectangles):
    return (min(rect[0] for rect in rectangles), min(rect[1] for rect in rectangles),
            max(rect[2] for rect in rectangles), max(rect[3] for rect in rectangles))


def chromatic_content_bounds(image):
    """Find coherent print that is lighter than the grayscale ink threshold."""
    width, height = image.size
    scale = min(1, 1600 / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    sample = image if size == image.size else image.resize(size, Image.Resampling.LANCZOS, reducing_gap=2)
    if sample.mode != "RGB":
        sample = sample.convert("RGB")
    rgb = np.asarray(sample)
    low, high = np.min(rgb, axis=2), np.max(rgb, axis=2)
    chroma = ((high - low >= 26) & (low <= 225)).astype(np.uint8)
    if not np.any(chroma):
        return None
    _, _, components, _ = cv2.connectedComponentsWithStats(chroma, connectivity=8)
    min_area = max(10, round(size[0] * size[1] * 0.000015))
    regions = []
    for x, y, w, h, area in components[1:]:
        if area >= min_area and (min(w, h) >= 3 or max(w, h) >= 22):
            regions.append((x, y, x + w, y + h))
    if not regions:
        return None
    x0, y0, x1, y1 = combined_bounds(regions)
    return (int(np.floor(x0 * width / size[0])), int(np.floor(y0 * height / size[1])),
            int(np.ceil(x1 * width / size[0])), int(np.ceil(y1 * height / size[1])))


def calculate_combined_shift(envelope, layout, page_width, max_shift_ratio, min_shift_px):
    """
    OCR 중심보다 레이아웃 중심을 우선한다.
    세로 구분선/박스가 있는 문서는 OCR 가중치를 더 낮춰
    '글자가 왼쪽에 적다'는 이유만으로 크게 이동하지 않게 한다.
    """
    page_center = page_width / 2.0

    ocr_center = None
    if envelope:
        ocr_center = (envelope["left"] + envelope["right"]) / 2.0

    layout_center = None
    if layout:
        layout_center = (layout["left"] + layout["right"]) / 2.0

    if layout_center is not None:
        if ocr_center is not None:
            ocr_weight = 0.08 if layout.get("vertical_structure") else 0.20
            center = layout_center * (1.0 - ocr_weight) + ocr_center * ocr_weight
        else:
            center = layout_center
    elif ocr_center is not None:
        center = ocr_center
    else:
        return 0.0

    shift_px = page_center - center

    if abs(shift_px) < min_shift_px:
        shift_px = 0.0

    max_shift_px = page_width * max_shift_ratio
    return max(-max_shift_px, min(max_shift_px, shift_px))


def rotate_document_pdfscanfix(img, detected_angle):
    """
    PDFScanFix deskew 각도 규칙을 그대로 사용하되,
    현재 프로그램의 페이지 크기는 유지한다.

    PDFScanFix:
      detected_angle > 0 = 화면상 CCW 기울기
      보정 회전 = -detected_angle
    """
    if abs(detected_angle) < 1e-8:
        return img

    rgb = np.asarray(
        img.convert("RGB"),
        dtype=np.uint8
    )

    h, w, _ = rgb.shape
    center = (
        w / 2.0,
        h / 2.0
    )

    matrix = cv2.getRotationMatrix2D(
        center,
        -float(detected_angle),
        1.0
    )

    corrected = cv2.warpAffine(
        rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return Image.fromarray(
        corrected,
        "RGB"
    )


def pdfscanfix_deskew_analysis(img, min_angle=0.15, max_angle=5.0, max_passes=5):
    """Retry either direction, accepting only measurable improvements."""
    min_angle = float(min_angle)
    if not 0 < min_angle <= max_angle:
        raise ValueError("Invalid deskew angle range")
    def detect(image):
        bgr = cv2.cvtColor(np.asarray(image.convert("RGB"), dtype=np.uint8), cv2.COLOR_RGB2BGR)
        return pdfscanfix_detect_skew_angle(bgr, min_angle=min_angle)

    current, total_angle, initial, detected, passes, stop_reason, measurement_retries = retry_deskew(
        img, detect, rotate_document_pdfscanfix, min_angle, max_angle,
        max_retries=min(5, max(0, int(max_passes))), max_measurement_retries=3)
    return current, float(total_angle), {
        "passes": passes, "confidence": float(detected.confidence),
        "initial_reason": initial.reason, "initial_angle": initial.angle,
        "initial_confidence": float(initial.confidence), "residual_reason": detected.reason, "stop_reason": stop_reason,
        "residual_angle": detected.angle, "residual_confidence": float(detected.confidence),
        "measurement_retries": measurement_retries,
    }


def estimate_skew_angle(img, max_angle=5.0):
    """
    문서 기울기 추정 v2 - 이중 검증 방식.

    1차: 긴 수평선 / 텍스트 행의 Hough 각도 군집
    2차: 텍스트성 성분의 수평 투영(projection profile)이
         가장 또렷해지는 회전 각도

    두 결과가 서로 동의할 때만 보정한다.
    표/박스/삽화 하나가 잘못된 기준선으로 선택되는 문제를 줄인다.
    """
    gray = np.asarray(
        img.convert("L"),
        dtype=np.uint8
    )

    h, w = gray.shape

    # 너무 큰 이미지에서는 projection 탐색 비용 절감
    scale = 1.0
    max_width = 1500

    if w > max_width:
        scale = max_width / float(w)

        small_gray = cv2.resize(
            gray,
            (
                int(round(w * scale)),
                int(round(h * scale))
            ),
            interpolation=cv2.INTER_AREA
        )
    else:
        small_gray = gray

    sh, sw = small_gray.shape

    blur = cv2.GaussianBlur(
        small_gray,
        (3, 3),
        0
    )

    _, binary = cv2.threshold(
        blur,
        0,
        255,
        cv2.THRESH_BINARY_INV
        + cv2.THRESH_OTSU
    )

    # ========================================================
    # A. Hough 기반 추정
    # ========================================================

    kernel_w = max(
        20,
        int(sw * 0.03)
    )

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_w, 1)
    )

    horizontal = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        horizontal_kernel
    )

    text_row_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (
            max(
                8,
                int(sw * 0.010)
            ),
            1
        )
    )

    text_rows = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        text_row_kernel
    )

    combined = cv2.bitwise_or(
        horizontal,
        text_rows
    )

    edges = cv2.Canny(
        combined,
        50,
        150,
        apertureSize=3
    )

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 1800.0,
        threshold=max(
            30,
            int(sw * 0.03)
        ),
        minLineLength=max(
            60,
            int(sw * 0.10)
        ),
        maxLineGap=max(
            10,
            int(sw * 0.018)
        )
    )

    hough_angle = None
    hough_dominance = 0.0
    hough_spread = 999.0

    if lines is not None:
        flat_lines = np.asarray(
            lines
        ).reshape(
            -1,
            4
        )

        angles = []
        weights = []

        for line in flat_lines:
            x1, y1, x2, y2 = map(
                float,
                line.tolist()
            )

            dx = x2 - x1
            dy = y2 - y1

            if abs(dx) < 1:
                continue

            angle = np.degrees(
                np.arctan2(
                    dy,
                    dx
                )
            )

            while angle > 90:
                angle -= 180

            while angle < -90:
                angle += 180

            if abs(angle) > max_angle:
                continue

            length = (
                dx * dx
                + dy * dy
            ) ** 0.5

            if length < sw * 0.10:
                continue

            angles.append(
                float(angle)
            )

            weights.append(
                float(length)
            )

        if len(angles) >= 5:
            angles_np = np.asarray(
                angles,
                dtype=np.float32
            )

            weights_np = np.asarray(
                weights,
                dtype=np.float32
            )

            bin_size = 0.10

            bins = np.round(
                angles_np
                / bin_size
            ).astype(int)

            best_bin = None
            best_weight = -1.0

            for b in np.unique(
                bins
            ):
                bmask = (
                    bins == b
                )

                total = float(
                    weights_np[
                        bmask
                    ].sum()
                )

                if total > best_weight:
                    best_weight = total
                    best_bin = b

            cluster_mask = (
                np.abs(
                    angles_np
                    - best_bin
                    * bin_size
                )
                <= 0.25
            )

            cluster_angles = (
                angles_np[
                    cluster_mask
                ]
            )

            cluster_weights = (
                weights_np[
                    cluster_mask
                ]
            )

            if len(
                cluster_angles
            ) >= 4:

                hough_dominance = float(
                    cluster_weights.sum()
                    / max(
                        1.0,
                        weights_np.sum()
                    )
                )

                candidate = float(
                    np.average(
                        cluster_angles,
                        weights=cluster_weights
                    )
                )

                hough_spread = float(
                    np.sqrt(
                        np.average(
                            (
                                cluster_angles
                                - candidate
                            ) ** 2,
                            weights=cluster_weights
                        )
                    )
                )

                if (
                    hough_dominance
                    >= 0.48
                    and hough_spread
                    <= 0.16
                ):
                    hough_angle = candidate

    # ========================================================
    # B. 텍스트성 성분 Projection Profile 기반 추정
    # ========================================================

    # 큰 그림/박스/표선의 영향을 줄이기 위해
    # connected component 중 텍스트 크기에 가까운 성분만 남긴다.
    num_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary,
            connectivity=8
        )
    )

    text_mask = np.zeros_like(
        binary
    )

    page_area = float(
        sw * sh
    )

    for label in range(
        1,
        num_labels
    ):
        x, y, cw, ch, area = stats[
            label
        ]

        if area < 4:
            continue

        # 너무 큰 그림/박스 제외
        if area > page_area * 0.008:
            continue

        if ch > sh * 0.055:
            continue

        if cw > sw * 0.18:
            continue

        # 너무 가느다란 긴 선 제외
        if (
            cw > ch * 18
            or ch > cw * 18
        ):
            continue

        text_mask[
            labels == label
        ] = 255

    text_pixels = int(
        (
            text_mask > 0
        ).sum()
    )

    projection_angle = None
    projection_gain = 0.0

    # 텍스트가 충분한 페이지만 projection 사용
    if text_pixels >= max(
        250,
        int(sw * sh * 0.00025)
    ):

        # 가장자리 장식/페이지 테두리 영향 줄이기
        crop_x = int(
            sw * 0.05
        )

        crop_y = int(
            sh * 0.04
        )

        work = text_mask[
            crop_y:sh - crop_y,
            crop_x:sw - crop_x
        ]

        wh, ww = work.shape

        center = (
            ww / 2.0,
            wh / 2.0
        )

        def projection_score(angle):
            matrix = cv2.getRotationMatrix2D(
                center,
                angle,
                1.0
            )

            rotated = cv2.warpAffine(
                work,
                matrix,
                (ww, wh),
                flags=cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0
            )

            rows = rotated.sum(
                axis=1,
                dtype=np.float64
            )

            # 텍스트 행이 수평에 가까울수록 행별 밀도 차이가 커진다.
            return float(
                np.var(
                    rows
                )
            )

        score_zero = projection_score(
            0.0
        )

        # Hough 후보가 있으면 그 주변만 정밀 탐색.
        # 없으면 ±2도 범위에서 보수적으로 탐색.
        if hough_angle is not None:
            search_min = max(
                -max_angle,
                hough_angle - 0.45
            )

            search_max = min(
                max_angle,
                hough_angle + 0.45
            )
        else:
            search_min = max(
                -2.0,
                -max_angle
            )

            search_max = min(
                2.0,
                max_angle
            )

        best_angle = 0.0
        best_score = score_zero

        # 0.05도 해상도
        steps = int(
            round(
                (
                    search_max
                    - search_min
                )
                / 0.05
            )
        ) + 1

        for angle in np.linspace(
            search_min,
            search_max,
            max(
                2,
                steps
            )
        ):
            score = projection_score(
                float(angle)
            )

            if score > best_score:
                best_score = score
                best_angle = float(
                    angle
                )

        projection_gain = (
            (
                best_score
                - score_zero
            )
            / max(
                1.0,
                score_zero
            )
        )

        # 미세한 score 차이는 우연일 수 있어 무시.
        if (
            abs(best_angle)
            >= 0.05
            and projection_gain
            >= 0.018
        ):
            # cv2.getRotationMatrix2D에 넣은 각도는
            # "보정 회전량"이므로 원본 기울기 부호와 반대.
            projection_angle = -best_angle

    # ========================================================
    # C. 두 추정기의 합의
    # ========================================================

    if (
        hough_angle is not None
        and projection_angle is not None
    ):
        disagreement = abs(
            hough_angle
            - projection_angle
        )

        # 서로 0.20도 이내로 동의해야 적용.
        if disagreement <= 0.20:
            # Hough를 조금 더 신뢰하되 두 값을 평균.
            return float(
                hough_angle * 0.65
                + projection_angle * 0.35
            )

        return 0.0

    # Hough만 있는 경우:
    # 매우 강한 군집일 때만 단독 허용.
    if hough_angle is not None:
        if (
            hough_dominance >= 0.68
            and hough_spread <= 0.10
        ):
            return float(
                hough_angle
            )

        return 0.0

    # Projection만 있는 경우:
    # 개선 폭이 상당히 클 때만 단독 허용.
    if projection_angle is not None:
        if projection_gain >= 0.055:
            return float(
                projection_angle
            )

    return 0.0


def rotate_document(img, skew_angle):
    if abs(skew_angle) < 1e-6:
        return img

    # OpenCV 좌표계에서 측정한 선 각도는 화면상의 시각적 회전 방향과 부호가 반대다.
    # 따라서 측정값 자체를 PIL rotate에 전달해야 기울기가 0도로 돌아온다.
    return img.rotate(
        skew_angle,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor="white",
    )


def shift_image_horizontally(img, shift_px):
    """
    이미지 캔버스 크기는 유지하고 좌우로만 이동한다.
    이동 후 비는 부분은 흰색으로 채운다.
    """
    canvas = Image.new("RGB", img.size, "white")
    x = int(round(shift_px))
    canvas.paste(img, (x, 0))
    return canvas


def shift_image_xy(img, shift_x_px, shift_y_px):
    """
    이미지 캔버스 크기는 그대로 두고 X/Y축으로 이동한다.
    비는 영역은 흰색으로 채운다.
    """
    canvas = Image.new("RGB", img.size, "white")
    x = int(round(shift_x_px))
    y = int(round(shift_y_px))
    canvas.paste(img, (x, y))
    return canvas


def calculate_vertical_shift(
    layout,
    page_height,
    enabled,
    max_shift_ratio_y,
    min_shift_px_y,
    ocr_box_count=0,
    page_width=None
):
    """
    상하 중앙정렬 안전 버전.

    다음 경우 자동 스킵:
    - OCR 박스가 너무 적음
    - 레이아웃 높이가 너무 작음
    - 레이아웃이 페이지 한쪽에 과도하게 몰린 표지/장식형 페이지
    """
    if not enabled or not layout:
        return 0.0, "OFF/검출없음"

    top = layout.get("top")
    bottom = layout.get("bottom")

    if top is None or bottom is None or bottom <= top:
        return 0.0, "레이아웃 부족"

    layout_height = bottom - top
    height_ratio = layout_height / max(1.0, page_height)

    # 빈 페이지/속표지/장식 페이지 보호
    if ocr_box_count < 8:
        return 0.0, f"OCR부족({ocr_box_count})"

    # 실제 콘텐츠 높이가 페이지의 35%도 안 되면 상하 정렬 금지
    if height_ratio < 0.35:
        return 0.0, f"콘텐츠높이부족({height_ratio:.2f})"

    layout_center_y = (top + bottom) / 2.0
    page_center_y = page_height / 2.0
    raw_shift = page_center_y - layout_center_y

    # 페이지 높이 대비 너무 큰 보정이 필요한 경우
    # 표지/의도된 비대칭 레이아웃일 가능성이 높아 스킵
    if abs(raw_shift) > page_height * 0.075:
        return 0.0, f"비대칭보호({raw_shift:.1f}px)"

    shift_y = raw_shift

    if abs(shift_y) < min_shift_px_y:
        return 0.0, "미세이동무시"

    max_shift_y = page_height * max_shift_ratio_y
    shift_y = max(-max_shift_y, min(max_shift_y, shift_y))

    return shift_y, "적용"


def sharpen_document(img, level):
    """
    문서용 선명도 개선.

    핵심:
    - 과도한 색 보정은 피함
    - 글자 경계 대비를 조금 개선
    - UnsharpMask로 흐린 글자 테두리를 또렷하게
    """

    img = img.convert("RGB")

    if level == "약하게":
        img = ImageEnhance.Contrast(img).enhance(1.03)
        img = img.filter(
            ImageFilter.UnsharpMask(
                radius=0.8,
                percent=100,
                threshold=3
            )
        )

    elif level == "중간":
        img = ImageEnhance.Contrast(img).enhance(1.06)
        img = img.filter(
            ImageFilter.UnsharpMask(
                radius=1.0,
                percent=145,
                threshold=3
            )
        )

    elif level == "강하게":
        img = ImageEnhance.Contrast(img).enhance(1.09)
        img = img.filter(
            ImageFilter.UnsharpMask(
                radius=1.2,
                percent=190,
                threshold=2
            )
        )

    return img



def detect_page_bounds(img):
    """
    스캔 이미지에서 실제 종이 경계가 보이는 경우 가장 큰 밝은 사각형 영역을 찾는다.
    확실한 경계를 찾지 못하면 전체 캔버스를 페이지 영역으로 사용한다.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # 밝은 종이 영역 후보
    _, mask = cv2.threshold(
        blur,
        175,
        255,
        cv2.THRESH_BINARY
    )

    k = max(9, int(min(w, h) * 0.01))
    if k % 2 == 0:
        k += 1

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (k, k)
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    page_area = float(w * h)

    best = None
    best_area = 0.0

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        area = float(cw * ch)

        if area < page_area * 0.55:
            continue

        # 실제 종이 후보는 너무 가늘거나 작은 사각형이면 제외
        if cw < w * 0.70 or ch < h * 0.70:
            continue

        if area > best_area:
            best_area = area
            best = (x, y, x + cw, y + ch)

    if best is None:
        return {
            "x1": 0,
            "y1": 0,
            "x2": w,
            "y2": h,
            "detected": False
        }

    x1, y1, x2, y2 = best

    # 거의 전체 화면이면 경계 검출 의미가 없으므로 fallback 취급
    near_full = (
        x1 <= w * 0.01 and
        y1 <= h * 0.01 and
        x2 >= w * 0.99 and
        y2 >= h * 0.99
    )

    return {
        "x1": int(x1),
        "y1": int(y1),
        "x2": int(x2),
        "y2": int(y2),
        "detected": not near_full
    }


def check_edge_cleanup_safety(
    img,
    max_residual_angle=0.35
):
    """
    페이지 경계 정리 직전 잔존 기울기 점검.
    가장자리 12% 안의 긴 가로/세로 선을 이용해
    실제 수평/수직에서의 잔존 편차를 계산한다.
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 40, 120)

    edge_band = np.zeros_like(edges)
    margin_y = max(8, int(h * 0.12))
    margin_x = max(8, int(w * 0.12))

    edge_band[:margin_y, :] = 255
    edge_band[h - margin_y:, :] = 255
    edge_band[:, :margin_x] = 255
    edge_band[:, w - margin_x:] = 255

    edges = cv2.bitwise_and(edges, edge_band)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 1800.0,
        threshold=max(35, int(min(w, h) * 0.025)),
        minLineLength=max(80, int(min(w, h) * 0.28)),
        maxLineGap=max(12, int(min(w, h) * 0.015))
    )

    if lines is None:
        return True, None, "판단불가-긴경계선없음"

    deviations = []
    weights = []

    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = (dx * dx + dy * dy) ** 0.5

        if length < min(w, h) * 0.28:
            continue

        angle = np.degrees(np.arctan2(dy, dx))

        while angle > 90:
            angle -= 180
        while angle < -90:
            angle += 180

        if abs(angle) <= 8.0:
            deviation = float(angle)
        elif abs(abs(angle) - 90.0) <= 8.0:
            deviation = float(angle - 90.0 if angle >= 0 else angle + 90.0)
        else:
            continue

        deviations.append(deviation)
        weights.append(length)

    if len(deviations) < 2:
        return True, None, "판단불가-표본부족"

    dev = np.asarray(deviations, dtype=np.float32)
    wt = np.asarray(weights, dtype=np.float32)

    median = float(np.median(dev))
    cluster = np.abs(dev - median) <= 0.40

    if int(cluster.sum()) < 2:
        return True, None, "판단불가-각도불일치"

    residual = float(
        np.average(
            dev[cluster],
            weights=wt[cluster]
        )
    )

    if abs(residual) > max_residual_angle:
        return False, residual, f"잔존기울기 {residual:+.2f}°"

    return True, residual, f"잔존기울기 {residual:+.2f}°"


def add_png_page(dst, img, page_rect):
    """
    JPEG를 사용하지 않고 PNG 무손실로 PDF 페이지에 삽입한다.
    """
    bio = io.BytesIO()

    img.save(
        bio,
        format="PNG",
        optimize=True
    )

    png_data = bio.getvalue()

    out_page = dst.new_page(
        width=page_rect.width,
        height=page_rect.height
    )

    out_page.insert_image(
        out_page.rect,
        stream=png_data,
        keep_proportion=False
    )

if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    from pdfscanfix_app import launch

    launch()
