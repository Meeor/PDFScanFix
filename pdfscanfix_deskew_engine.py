from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


MIN_DESKEW_ANGLE = 0.1
MAX_DESKEW_ANGLE = 13.0
UNSAFE_BOUNDARY_MARGIN = 0.25
ANGLE_EPSILON = 1e-6
MAX_DESKEW_PASSES = 10
EXTRA_DESKEW_PASS_LIMIT = 10
TARGET_RESIDUAL_ANGLE = 0.08
RESIDUAL_WORSE_TOLERANCE = 0.03
REPEATED_ANGLE_EPSILON = 0.03
MAX_COLOR_PANEL_RATIO_FOR_DESKEW = 0.30
MIN_TEXTLIKE_RATIO_FOR_COLOR_PAGE = 0.010


@dataclass(frozen=True)
class DeskewResult:
    angle: float | None
    confidence: float
    applied: bool
    reason: str = ""


@dataclass(frozen=True)
class DeskewPass:
    pass_index: int
    detected_angle: float | None
    confidence: float
    applied_angle: float
    residual_angle: float | None
    horizontality_score: float
    accepted: bool
    reason: str = ""


@dataclass(frozen=True)
class DeskewCorrection:
    image: np.ndarray
    result: DeskewResult
    passes: tuple[DeskewPass, ...]
    total_angle: float
    residual_angle: float | None
    residual_confidence: float
    stop_reason: str


def _resize_for_analysis(gray: np.ndarray, max_side: int = 1800) -> np.ndarray:
    height, width = gray.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale >= 1.0:
        return gray
    return cv2.resize(gray, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)


def _prepare_binary(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = _resize_for_analysis(gray, 1400)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 2))
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)


def _normalize_line_angle(angle: float) -> float | None:
    while angle <= -90:
        angle += 180
    while angle > 90:
        angle -= 180
    if angle > 45:
        angle -= 90
    elif angle < -45:
        angle += 90
    if abs(angle) <= MAX_DESKEW_ANGLE:
        return -angle
    return None


def _hough_angles(binary: np.ndarray) -> list[float]:
    height, width = binary.shape[:2]
    min_len = max(40, min(width, height) // 12)
    lines = cv2.HoughLinesP(binary, 1, np.pi / 1800, threshold=70, minLineLength=min_len, maxLineGap=18)
    lines_array = _normalize_hough_lines(lines)
    if lines_array is None:
        return []
    angles: list[float] = []
    for x1_raw, y1_raw, x2_raw, y2_raw in lines_array:
        x1 = int(x1_raw)
        y1 = int(y1_raw)
        x2 = int(x2_raw)
        y2 = int(y2_raw)
        dx, dy = x2 - x1, y2 - y1
        length = float(np.hypot(dx, dy))
        if length < min_len:
            continue
        raw = float(np.degrees(np.arctan2(dy, dx)))
        angle = _normalize_line_angle(raw)
        if angle is not None:
            angles.extend([angle] * max(1, int(length / 80)))
    return angles


def _normalize_hough_lines(lines: np.ndarray | None) -> np.ndarray | None:
    if lines is None:
        return None
    lines_array = np.asarray(lines)
    if lines_array.size == 0:
        return None
    try:
        return lines_array.reshape(-1, 4)
    except ValueError:
        return None


def _contour_angles(binary: np.ndarray) -> list[float]:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    for contour in contours:
        points = _normalize_contour(contour)
        if points is None:
            continue
        area = cv2.contourArea(points)
        if area < 80:
            continue
        (_, _), (w, h), raw_angle = cv2.minAreaRect(points)
        if w < 20 or h < 2:
            continue
        angle = raw_angle
        if w < h:
            angle += 90
        normalized = _normalize_line_angle(angle)
        if normalized is not None:
            angles.append(normalized)
    return angles


def _text_baseline_angles(binary: np.ndarray) -> list[float]:
    contour_line_angles = _text_contour_line_angles(binary)
    if len(contour_line_angles) >= 6:
        return contour_line_angles

    count, components, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
    boxes: list[tuple[float, float, float, float, float]] = []
    height, width = binary.shape[:2]
    min_area = max(4, int(width * height * 0.000003))
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])
        if area < min_area or h < 3 or w < 2:
            continue
        if h > height * 0.08 or w > width * 0.90:
            continue
        if area / max(1, w * h) < 0.08:
            continue
        cx, cy = centroids[label]
        boxes.append((float(cx), float(cy), float(w), float(h), float(area)))
    if len(boxes) < 6:
        return []

    boxes.sort(key=lambda item: item[1])
    median_h = float(np.median([item[3] for item in boxes]))
    row_tol = max(5.0, median_h * 1.2)
    rows: list[list[tuple[float, float, float, float, float]]] = []
    for box in boxes:
        if not rows or abs(np.median([item[1] for item in rows[-1]]) - box[1]) > row_tol:
            rows.append([box])
        else:
            rows[-1].append(box)

    angles: list[float] = []
    for row in rows:
        if len(row) < 2:
            continue
        row.sort(key=lambda item: item[0])
        xs = np.array([item[0] for item in row], dtype=np.float32)
        ys = np.array([item[1] for item in row], dtype=np.float32)
        span = float(xs.max() - xs.min()) if xs.size else 0.0
        if span < width * 0.08:
            continue
        try:
            slope, _ = np.polyfit(xs, ys, 1)
        except Exception:
            continue
        raw_angle = float(np.degrees(np.arctan(float(slope))))
        angle = _normalize_line_angle(raw_angle)
        if angle is not None and abs(angle) <= MAX_DESKEW_ANGLE:
            weight = max(1, min(8, int(span / max(1.0, width * 0.08))))
            angles.extend([angle] * weight)
    return angles


def _text_contour_line_angles(binary: np.ndarray) -> list[float]:
    height, width = binary.shape[:2]
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angles: list[float] = []
    for contour in contours:
        points = _normalize_contour(contour)
        if points is None:
            continue
        x, y, w, h = cv2.boundingRect(points.astype(np.int32))
        if w < width * 0.12 or h > height * 0.05 or h < 3:
            continue
        area = cv2.contourArea(points)
        if area < max(20, width * height * 0.00001):
            continue
        (_, _), (rect_w, rect_h), raw_angle = cv2.minAreaRect(points)
        angle = raw_angle
        if rect_w < rect_h:
            angle += 90
        normalized = _normalize_line_angle(angle)
        if normalized is not None:
            weight = max(1, min(8, int(w / max(1.0, width * 0.08))))
            angles.extend([normalized] * weight)
    return angles


def _normalize_contour(contour: np.ndarray) -> np.ndarray | None:
    points = np.asarray(contour)
    if points.size < 4:
        return None
    try:
        return points.reshape(-1, 2).astype(np.float32)
    except ValueError:
        return None


def _projection_score(binary: np.ndarray, correction_angle: float) -> float:
    height, width = binary.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, correction_angle, 1.0)
    rotated = cv2.warpAffine(binary, matrix, (width, height), flags=cv2.INTER_NEAREST, borderValue=0)
    projection = np.sum(rotated > 0, axis=1).astype(np.float32)
    return float(np.var(np.diff(projection)))


def horizontality_score(image: np.ndarray) -> float:
    binary = _prepare_binary(image)
    if int(np.count_nonzero(binary)) < 50:
        return 0.0
    return _projection_score(binary, 0.0)


def _projection_angle(binary: np.ndarray, seed: float | None) -> float | None:
    center = 0.0 if seed is None else -seed
    coarse = _best_projection_candidate(binary, center - 1.0, center + 1.0, 0.12)
    if coarse is None:
        return None
    coarse_angle, coarse_score = coarse
    fine = _best_projection_candidate(binary, coarse_angle - 0.18, coarse_angle + 0.18, 0.03)
    best_correction, best_score = fine if fine is not None else (coarse_angle, coarse_score)
    if abs(best_correction) > 0.15:
        micro = _best_projection_candidate(binary, best_correction - 0.04, best_correction + 0.04, 0.01)
        if micro is not None:
            best_correction, best_score = micro
    baseline = _projection_score(binary, 0.0)
    if best_score <= baseline * 1.01 and abs(best_correction) < 0.2:
        return None
    return -best_correction


def _best_projection_candidate(binary: np.ndarray, start: float, stop: float, step: float) -> tuple[float, float] | None:
    candidates = np.arange(start, stop + step * 0.5, step)
    if candidates.size == 0:
        return None
    best_angle = float(candidates[0])
    best_score = -1.0
    for candidate in candidates:
        score = _projection_score(binary, float(candidate))
        if score > best_score:
            best_angle = float(candidate)
            best_score = score
    return best_angle, best_score


def _precision_text_angle(image: np.ndarray, seed: float, min_angle: float) -> tuple[float, float] | None:
    """Subpixel row-profile refinement on unclosed grayscale text ink."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = _resize_for_analysis(gray, 2400)
    h, w = gray.shape[:2]
    if min(h, w) < 100:
        return None
    # Suppress page borders and large graphics; keep plausible text components.
    # Local dark ink contrast removes broad colored backgrounds and gradients.
    k = max(15, int(min(h, w) * .012) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    contrast_image = cv2.subtract(background, gray)
    threshold, _ = cv2.threshold(contrast_image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    mask = (contrast_image >= max(10, threshold)).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, dtype=np.uint8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if (area >= 5 and 3 <= bh <= h * .045 and bw <= w * .15
                and x > w * .02 and x + bw < w * .98
                and y > h * .02 and y + bh < h * .98):
            keep[i] = 1
    if np.count_nonzero(keep) < 20:
        return None
    ink = contrast_image.astype(np.float32) * keep[labels] / 255.0
    # Accumulate ink into fractional row bins, avoiding nearest-neighbor rotation quantization.
    ys, xs = np.nonzero(ink > 0)
    if len(xs) < 100 or np.ptp(xs) < w * .25 or np.ptp(ys) < h * .08:
        return None
    if len(xs) > 220000:
        indices = np.linspace(0, len(xs)-1, 220000, dtype=np.int64)
        ys, xs = ys[indices], xs[indices]
    weights = ink[ys, xs].astype(np.float64)
    xs = xs.astype(np.float64) - w / 2
    ys = ys.astype(np.float64)
    pad = int(w * .16) + 4
    def score(angle):
        pos = ys + xs * np.tan(np.deg2rad(angle)) + pad
        lo = np.floor(pos).astype(np.int32)
        frac = pos - lo
        size = h + 2 * pad + 4
        profile = np.bincount(lo, weights * (1-frac), minlength=size) + np.bincount(lo+1, weights * frac, minlength=size)
        smooth = cv2.GaussianBlur(profile.reshape(-1, 1), (1, 0), sigmaX=1.5, sigmaY=1.5).ravel()
        return float(np.dot(smooth, smooth))
    # angle is detected skew (CCW); flattening adds x*tan(angle) to image y.
    coarse = np.unique(np.append(np.arange(seed-.65, seed+.651, .05), [seed, 0.0]))
    values = [score(a) for a in coarse]
    best = float(coarse[int(np.argmax(values))])
    if abs(best-seed) > .60:
        return None
    fine = np.arange(best-.06, best+.061, min(.01, min_angle/4))
    angle = float(fine[int(np.argmax([score(a) for a in fine]))])
    baseline = score(0.0)
    peak = score(angle)
    # Require measurable profile contrast; don't manufacture an angle on flat/noisy pages.
    contrast = (peak - max(score(angle-.2), score(angle+.2))) / max(peak, 1e-12)
    if contrast < .001:
        return None
    if peak < baseline:
        return None
    return angle, min(.85, .55 + contrast * 5)


def _legacy_detect_skew_angle(image: np.ndarray, min_angle: float = MIN_DESKEW_ANGLE) -> DeskewResult:
    """Detect small document skew in degrees. Positive means visually CCW skew."""
    color_panel = _color_panel_angle(image)
    binary = _prepare_binary(image)
    if int(np.count_nonzero(binary)) < 50 and color_panel is None:
        return DeskewResult(None, 0.0, False, "Blank or too little content")

    text_angles = _text_baseline_angles(binary)
    contour_angles = _contour_angles(binary)
    if color_panel is not None and not text_angles and _looks_like_large_color_panel_page(image):
        color_angle, color_confidence = color_panel
        abs_angle = abs(color_angle)
        if abs_angle + ANGLE_EPSILON < min_angle:
            return DeskewResult(color_angle, color_confidence, False, "Below threshold")
        if abs_angle + ANGLE_EPSILON >= MAX_DESKEW_ANGLE - UNSAFE_BOUNDARY_MARGIN:
            return DeskewResult(color_angle, color_confidence, False, "Outside safe range")
        return DeskewResult(color_angle, color_confidence, color_confidence >= _required_confidence(abs_angle), "Precision detector agreement")
    angles = list(contour_angles)
    if text_angles:
        angles.extend(text_angles * 2)
    if color_panel is not None:
        color_angle, color_confidence = color_panel
        angles.extend([color_angle] * 12)
    else:
        color_confidence = 0.0
    seed: float | None = None
    confidence = color_confidence
    text_seed: float | None = None
    text_confidence = 0.0
    if len(text_angles) >= 6:
        text_values = np.array(text_angles, dtype=np.float32)
        text_median = float(np.median(text_values))
        text_mad = float(np.median(np.abs(text_values - text_median)))
        text_kept = text_values[np.abs(text_values - text_median) <= max(0.45, text_mad * 3.0)]
        if len(text_kept) >= 6:
            text_seed = float(np.median(text_kept))
            text_confidence = min(1.0, len(text_kept) / 28.0) * (1.0 / (1.0 + text_mad))

    if len(angles) >= 4:
        values = np.array(angles, dtype=np.float32)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        kept = values[np.abs(values - median) <= max(1.0, mad * 3.0)]
        if len(kept) >= 3:
            seed = float(np.median(kept))
            confidence = max(confidence, min(1.0, len(kept) / 30.0) * (1.0 / (1.0 + mad)))
    if text_seed is not None:
        if seed is None:
            seed = text_seed
            confidence = max(confidence, text_confidence)
        elif abs(seed - text_seed) <= 0.35:
            seed = float(np.median([seed, text_seed, text_seed]))
            confidence = max(confidence, text_confidence)
        elif text_confidence >= 0.30:
            seed = text_seed
            confidence = max(confidence, text_confidence * 0.9)
        else:
            confidence = min(confidence, 0.25)

    if seed is not None and abs(seed) <= 1.0 and confidence >= 0.25:
        refined = _precision_text_angle(image, seed, min_angle)
        if refined is not None:
            angle, precision_confidence = refined
            return DeskewResult(angle, precision_confidence, abs(angle) > min_angle,
                                "Below threshold" if abs(angle) <= min_angle else "Subpixel text projection")

    if text_seed is not None and text_confidence >= 0.55 and seed is not None and abs(seed - text_seed) <= 0.35:
        angle = text_seed
        abs_angle = abs(angle)
        if abs_angle + ANGLE_EPSILON < min_angle:
            return DeskewResult(angle, text_confidence, False, "Below threshold")
        if abs_angle + ANGLE_EPSILON >= MAX_DESKEW_ANGLE - UNSAFE_BOUNDARY_MARGIN:
            return DeskewResult(angle, text_confidence, False, "Outside safe range")
        required_confidence = _required_confidence(abs_angle)
        if text_confidence < required_confidence:
            return DeskewResult(angle, text_confidence, False, "Confidence too low for angle")
        return DeskewResult(angle, text_confidence, True, "Fast text baseline")

    if seed is None or confidence < 0.35:
        hough_angles = _hough_angles(binary)
        if hough_angles:
            angles = list(hough_angles)
            angles.extend(contour_angles)
            if text_angles:
                angles.extend(text_angles * 2)
            if color_panel is not None:
                angles.extend([color_angle] * 12)
            values = np.array(angles, dtype=np.float32)
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))
            kept = values[np.abs(values - median) <= max(1.0, mad * 3.0)]
            if len(kept) >= 3:
                seed = float(np.median(kept))
                confidence = max(confidence, min(1.0, len(kept) / 30.0) * (1.0 / (1.0 + mad)))
            if text_seed is not None:
                if seed is None:
                    seed = text_seed
                    confidence = max(confidence, text_confidence)
                elif abs(seed - text_seed) <= 0.35:
                    seed = float(np.median([seed, text_seed, text_seed]))
                    confidence = max(confidence, text_confidence)
                elif text_confidence >= 0.30:
                    seed = text_seed
                    confidence = max(confidence, text_confidence * 0.9)
                else:
                    confidence = min(confidence, 0.25)

    if seed is None:
        return DeskewResult(None, confidence, False, "No reliable horizontal text lines")
    if abs(seed) + ANGLE_EPSILON < min_angle and confidence >= 0.45:
        return DeskewResult(seed, confidence, False, "Below threshold")

    projection = _projection_angle(binary, seed)
    if projection is not None:
        if seed is None or abs(seed) < min_angle:
            angle = projection
        elif text_seed is not None and abs(text_seed - projection) > 0.55:
            angle = text_seed
            confidence = min(max(confidence, text_confidence), 0.55)
        else:
            angle = float(np.median([seed, projection]))
        confidence = max(confidence, 0.35)
    elif seed is not None:
        angle = seed
    else:
        return DeskewResult(None, 0.0, False, "No reliable horizontal text lines")

    abs_angle = abs(angle)
    if abs_angle + ANGLE_EPSILON < min_angle:
        return DeskewResult(angle, confidence, False, "Below threshold")
    if abs_angle + ANGLE_EPSILON >= MAX_DESKEW_ANGLE - UNSAFE_BOUNDARY_MARGIN:
        return DeskewResult(angle, confidence, False, "Outside safe range")
    required_confidence = _required_confidence(abs_angle)
    if confidence < required_confidence:
        return DeskewResult(angle, confidence, False, "Confidence too low for angle")
    reason = "Fast text baseline" if text_seed is not None and text_confidence >= 0.30 and abs(angle - text_seed) <= 0.35 else "Precision detector agreement"
    return DeskewResult(angle, confidence, True, reason)


def _interior_line_angle(image: np.ndarray) -> tuple[float, float] | None:
    """Use interior near-horizontal segments, not clipped page/panel bounds."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = _resize_for_analysis(gray, 2400)
    h, w = gray.shape
    segments = cv2.createLineSegmentDetector().detect(gray)[0]
    if segments is None:
        return None
    segments = np.asarray(segments)
    if segments.size == 0 or segments.size % 4 != 0 or segments.ndim == 0 or segments.shape[-1] != 4:
        return None
    segments = segments.reshape(-1, 4)
    candidates = []
    for x, y, X, Y in segments:
        if not np.isfinite([x, y, X, Y]).all():
            continue
        dx, dy = float(X-x), float(Y-y)
        length = abs(dx)
        angle = (-float(np.degrees(np.arctan2(dy, dx))) + 90) % 180 - 90
        if (abs(angle) > MAX_DESKEW_ANGLE or length < w*.12
                or min(x,X) < w*.035 or max(x,X) > w*.965
                or min(y,Y) < h*.045 or max(y,Y) > h*.955):
            continue
        candidates.append((angle, length, float((y+Y)/2)))
    if not candidates:
        return None
    a, weights, ys = np.asarray(candidates).T
    # Cap repeated short graphic edges, prefer a coherent set of long lines.
    weights = (weights / w) ** 1.7
    groups = [np.abs(a - center) <= .16 for center in a]
    scores = np.array([weights[g].sum() for g in groups])
    best = groups[int(np.argmax(scores))]
    support = float(weights[best].sum() / weights.sum())
    longest = float(np.max(np.asarray(candidates)[best,1]) / w)
    if support < .60 or (best.sum() < 2 and longest < .48):
        return None
    angle = float(np.average(a[best], weights=weights[best]))
    spread = float(np.sqrt(np.average((a[best]-angle)**2, weights=weights[best])))
    if spread > .11:
        return None
    # A single long rule can have two edges; do not treat them as independent votes.
    distinct_rows = len(np.unique(np.round(ys[best] / max(5, h*.008))))
    confidence = min(.90, .52 + .20*support + .04*min(distinct_rows,4))
    return angle, confidence


def detect_skew_angle(image: np.ndarray, min_angle: float = MIN_DESKEW_ANGLE) -> DeskewResult:
    """Cross-check local text projection and interior straight-line geometry."""
    if not 0 < min_angle <= MAX_DESKEW_ANGLE:
        raise ValueError("Invalid deskew minimum angle")
    line = _interior_line_angle(image)
    # Text seeds are independent of page/color panel edges.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    small = _resize_for_analysis(gray, 1400)
    k = max(15, int(min(small.shape)*.018) | 1)
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(k,k)))
    local = cv2.subtract(bg, small)
    t, _ = cv2.threshold(local,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)
    mask = (local >= max(10,t)).astype(np.uint8)*255
    closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(18,2)))
    angles = _text_baseline_angles(closed)
    seed = float(np.median(angles)) if len(angles)>=6 else None
    # Prefer geometric reference as the projection seed where reliable.
    text = _precision_text_angle(image, line[0] if line else seed, min_angle) if line or seed is not None else None
    if line and text and abs(line[0]-text[0]) <= .18:
        # Long printed rules give a direct angle, without glyph-shape bias.
        angle, conf = line[0], min(.95, max(line[1],text[1])+.05)
        method = "Interior lines + local text"
    elif line:
        angle, conf = line
        method = "Interior lines (text disagreement)" if text else "Interior lines"
    elif text:
        angle, conf = text
        method = "Local text projection"
    else:
        return DeskewResult(None,0.0,False,"No reliable interior lines or local text")
    if abs(angle) >= MAX_DESKEW_ANGLE - UNSAFE_BOUNDARY_MARGIN:
        return DeskewResult(angle,conf,False,"Outside safe range")
    if conf < _required_confidence(abs(angle)):
        return DeskewResult(angle,conf,False,"Confidence too low for angle")
    if abs(angle) <= min_angle:
        return DeskewResult(angle,conf,False,"Below threshold")
    return DeskewResult(angle,conf,True,method)


def rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    """Rotate without cropping. Positive angle follows OpenCV's CCW convention."""
    height, width = image.shape[:2]
    center = (width / 2, height / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_width = int((height * sin) + (width * cos))
    new_height = int((height * cos) + (width * sin))
    matrix[0, 2] += (new_width / 2) - center[0]
    matrix[1, 2] += (new_height / 2) - center[1]
    border = (255, 255, 255) if image.ndim == 3 else 255
    return cv2.warpAffine(
        image,
        matrix,
        (new_width, new_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def correct_skew(image: np.ndarray, result: DeskewResult) -> np.ndarray:
    if not result.applied or result.angle is None:
        return image
    return rotate_image(image, -result.angle)


def retry_deskew(image, detect, rotate, min_angle, max_angle, max_retries=5,
                 max_measurement_retries=3):
    """One initial correction + bounded retries; measurements have a separate budget."""
    current = image
    total_angle = 0.0
    passes = []
    measurement_retries = 0
    def reliable(result):
        return (result.angle is not None and np.isfinite(result.angle)
                and (result.applied or (result.reason == "Below threshold" and result.confidence >= _required_confidence(abs(result.angle))))
                and abs(result.angle) <= max_angle)
    def measure(frame):
        nonlocal measurement_retries
        result = detect(frame)
        while not reliable(result) and result.reason != "Outside safe range" and measurement_retries < max_measurement_retries:
            measurement_retries += 1
            result = detect(frame)
        return result
    initial = detected = measure(current)
    stop_reason = "Maximum correction retries reached"
    scale = 1.0
    for pass_index in range(1, 2 + max(0, int(max_retries))):
        if not reliable(detected):
            stop_reason = detected.reason
            break
        if abs(detected.angle) <= min_angle:
            stop_reason = "Target residual reached"
            break
        if not detected.applied:
            stop_reason = detected.reason
            break
        angle = float(detected.angle)
        step = angle * scale
        candidate = rotate(image, total_angle + step)
        residual = measure(candidate)
        accepted = reliable(residual) and abs(residual.angle) < abs(angle) - ANGLE_EPSILON
        reason = ("Accepted" if accepted else "Correction did not improve"
                  if reliable(residual) else "Residual measurement unavailable: " + residual.reason)
        passes.append({"pass": pass_index, "detected_angle": angle,
                       "confidence": float(detected.confidence), "applied_angle": step,
                       "residual_angle": residual.angle, "accepted": accepted, "reason": reason})
        if accepted:
            current, detected = candidate, residual
            total_angle += step
            scale = 1.0
            if abs(detected.angle) <= min_angle:
                stop_reason = "Target residual reached"
                break
        else:
            # Never promote an unverified candidate. Try a smaller step from the last good state.
            scale *= 0.5
    return current, total_angle, initial, detected, passes, stop_reason, measurement_retries


def correct_skew_iterative(image: np.ndarray, max_passes: int = 5,
                           min_angle: float = MIN_DESKEW_ANGLE) -> DeskewCorrection:
    if not 0 < min_angle <= MAX_DESKEW_ANGLE:
        raise ValueError("Invalid deskew minimum angle")
    current, total_angle, initial, detected, history, stop_reason, _ = retry_deskew(
        image, lambda frame: detect_skew_angle(frame, min_angle=min_angle),
        lambda frame, angle: rotate_image(frame, -angle), min_angle, MAX_DESKEW_ANGLE,
        max_retries=min(5, max(0, int(max_passes))))
    passes = tuple(DeskewPass(p["pass"], p["detected_angle"], p["confidence"],
                              p["applied_angle"], p["residual_angle"], 0.0,
                              p["accepted"], p["reason"]) for p in history)
    result = (DeskewResult(total_angle, detected.confidence, True, initial.reason)
              if any(p.accepted for p in passes) else
              DeskewResult(initial.angle, initial.confidence, False, stop_reason))
    return DeskewCorrection(current, result, passes, total_angle, detected.angle,
                            detected.confidence, stop_reason)


def _allow_extra_deskew_pass(
    passes: list[DeskewPass],
    detected: DeskewResult,
    residual_abs: float,
    previous_residual: float,
    max_passes: int,
) -> bool:
    if max_passes >= EXTRA_DESKEW_PASS_LIMIT:
        return False
    if len(passes) < max_passes:
        return False
    if detected.confidence < 0.55:
        return False
    if residual_abs <= TARGET_RESIDUAL_ANGLE:
        return False
    return residual_abs < previous_residual * 0.70


def _required_confidence(abs_angle: float) -> float:
    if abs_angle <= 1.0:
        return 0.35
    if abs_angle <= 5.0:
        return 0.45
    return 0.55


def _looks_like_large_color_panel_page(image: np.ndarray) -> bool:
    if image.ndim != 3:
        return False
    height, width = image.shape[:2]
    if height < 80 or width < 80:
        return False
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    color_mask = (saturation > 35) & (value > 80) & (value < 250)
    color_ratio = float(np.mean(color_mask))
    if color_ratio < MAX_COLOR_PANEL_RATIO_FOR_DESKEW:
        return False

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    textlike = gray < 120
    textlike_ratio = float(np.mean(textlike & ~color_mask))
    if textlike_ratio >= MIN_TEXTLIKE_RATIO_FOR_COLOR_PAGE:
        return False

    mask = color_mask.astype(np.uint8) * 255
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    page_area = float(height * width)
    largest_ratio = 0.0
    for index in range(1, count):
        area = float(stats[index, cv2.CC_STAT_AREA])
        largest_ratio = max(largest_ratio, area / page_area)
    return largest_ratio >= MAX_COLOR_PANEL_RATIO_FOR_DESKEW


def _color_panel_angle(image: np.ndarray) -> tuple[float, float] | None:
    if image.ndim != 3:
        return None
    height, width = image.shape[:2]
    if height < 80 or width < 80:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    color_mask = ((saturation > 35) & (value > 70) & (value < 252)).astype(np.uint8) * 255
    color_ratio = float(np.mean(color_mask > 0))
    if color_ratio < MAX_COLOR_PANEL_RATIO_FOR_DESKEW:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, iterations=1)
    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    page_area = float(height * width)
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    area_ratio = area / page_area
    if area_ratio < MAX_COLOR_PANEL_RATIO_FOR_DESKEW:
        return None

    points = _normalize_contour(contour)
    if points is None:
        return None
    (_, _), (rect_w, rect_h), raw_angle = cv2.minAreaRect(points)
    if rect_w < width * 0.20 or rect_h < height * 0.20:
        return None
    angle = raw_angle
    if rect_w < rect_h:
        angle += 90
    normalized = _normalize_line_angle(angle)
    if normalized is None:
        return None
    rectangularity = min(1.0, area / max(1.0, rect_w * rect_h))
    confidence = min(1.0, 0.62 + 0.24 * rectangularity + 0.14 * min(1.0, area_ratio / 0.55))
    return normalized, confidence
