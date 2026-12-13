"""Conservative photo correction before the normal scan pipeline."""

from dataclasses import dataclass

import cv2
import numpy as np


Quad = tuple[tuple[float, float], ...]
_DETECTION_SIDE = 1100
_SHADOW_SIDE = 425
_LOW_CONFIDENCE = "문서 외곽이 명확하지 않아 자동으로 자르거나 펼치지 않았습니다."
_UNSAFE_WARP = "사진 전체를 안전하게 펼치기 어려워 원근 보정을 건너뛰었습니다."


@dataclass(frozen=True)
class PhotoResult:
    image: np.ndarray
    candidate: Quad | None = None
    applied: bool = False
    reason: str = ""
    diagnostics: str = ""
    applied_quad: Quad | None = None
    review_required: bool = False


def _thumbnail(image, side):
    height, width = image.shape[:2]
    scale = min(1.0, side / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if size == (width, height):
        return image
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _ordered(points):
    center = np.mean(points, axis=0)
    relative = points - center
    order = np.argsort(np.arctan2(relative[:, 1], relative[:, 0]))
    points = points[order]
    return np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)


def _geometry(quad, shape):
    height, width = shape[:2]
    area = cv2.contourArea(quad) / (height * width)
    if area < 0.22 or area > 0.91:
        return False
    if np.any(quad.min(axis=0) < 3) or np.any(quad.max(axis=0) > (width - 4, height - 4)):
        return False
    vectors = np.roll(quad, -1, axis=0) - quad
    edges = np.linalg.norm(vectors, axis=1)
    if min(edges) < 0.20 * min(height, width):
        return False
    if max(edges[0], edges[2]) / min(edges[0], edges[2]) > 1.8:
        return False
    if max(edges[1], edges[3]) / min(edges[1], edges[3]) > 1.8:
        return False
    lengths = (edges[0] + edges[2]) / (edges[1] + edges[3])
    unit = vectors / edges[:, None]
    max_corner_cos = np.abs(np.sum(unit * np.roll(unit, -1, axis=0), axis=1)).max()
    return 0.42 <= lengths <= 2.4 and max_corner_cos < 0.69


def _pixel_values(array, points):
    coords = np.rint(points).astype(np.int32)
    xs = np.clip(coords[:, 0], 0, array.shape[1] - 1)
    ys = np.clip(coords[:, 1], 0, array.shape[0] - 1)
    return array[ys, xs]


def _rim_score(lab, edge_distance, quad):
    side_scores = []
    for first, second in zip(quad, np.roll(quad, -1, axis=0)):
        delta = second - first
        distance = np.linalg.norm(delta)
        normal = np.array((-delta[1], delta[0])) / distance
        samples = first + np.linspace(0.07, 0.93, 45)[:, None] * delta
        sample_width = np.clip(distance * 0.011, 3.0, 8.0)
        offsets = sample_width * normal
        inside = _pixel_values(lab, samples + offsets)
        outside = _pixel_values(lab, samples - offsets)
        difference = inside - outside
        median_difference = np.median(difference, axis=0)
        median_norm = np.linalg.norm(median_difference)
        if median_norm < 13 or np.median(inside[:, 0]) < 111:
            return None
        signed_contrast = difference @ (median_difference / median_norm)
        evidence = (signed_contrast >= 9) & (_pixel_values(edge_distance, samples) <= 4.3)
        if evidence.mean() < 0.78:
            return None
        if any(part.mean() < 0.60 for part in np.array_split(evidence, 5)):
            return None
        # A fade to a second dark shape at the rim often means an occlusion.
        if np.quantile(signed_contrast, 0.13) < 3:
            return None
        side_scores.append(evidence.mean() * min(1.0, median_norm / 48))
    return float(np.mean(side_scores))


def _polygon_mask(shape, quad):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    return mask


def _has_muted_outlines(lab, exclusion, scale):
    """Use continuous exterior outlines to protect low contrast content."""
    smooth = cv2.GaussianBlur(lab, (3, 3), 0)
    edges = cv2.Canny(smooth[:, :, 0], 20, 46)
    for channel in (1, 2):
        edges = cv2.bitwise_or(edges, cv2.Canny(smooth[:, :, channel], 14, 33))
    edges[exclusion != 0] = 0
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    edges[exclusion != 0] = 0
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_side = max(6, scale // 2)
    min_area = max(34, edges.size * 0.000065)
    for contour in contours:
        _, _, width, height = cv2.boundingRect(contour)
        # Both axes must carry evidence; a thin render gutter has no interior.
        if min(width, height) >= min_side and cv2.contourArea(contour) >= min_area:
            return True
    return False


def _has_outside_details(lab, quad):
    """Treat developed strokes beyond a tolerance around the page as content."""
    mask = _polygon_mask(lab.shape, quad)
    size = max(5, round(min(mask.shape) * 0.015)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    cv2.dilate(mask, kernel, dst=mask)
    dark = cv2.morphologyEx(lab, cv2.MORPH_BLACKHAT, kernel)
    light = cv2.morphologyEx(lab, cv2.MORPH_TOPHAT, kernel)
    structure = cv2.max(dark, light).max(axis=2)
    structure[mask != 0] = 0
    _, features = cv2.threshold(structure, 29, 255, cv2.THRESH_BINARY)
    count, _, stats, _ = cv2.connectedComponentsWithStats(features)
    minimum = max(12, round(mask.size * 0.000025))
    components = stats[1:count]
    area = components[:, cv2.CC_STAT_AREA]
    width = components[:, cv2.CC_STAT_WIDTH]
    height = components[:, cv2.CC_STAT_HEIGHT]
    developed = (area >= minimum) & (np.maximum(width, height) >= size)
    frame_height, frame_width = mask.shape
    for x, y, width, height, _ in components[developed]:
        vertical = (x == 0 or x + width == frame_width) and height >= frame_height * 0.97
        horizontal = (y == 0 or y + height == frame_height) and width >= frame_width * 0.97
        if (vertical and width < size / 3) or (horizontal and height < size / 3):
            # PDF renderers can leave a thin full-length white fit margin.
            # Preserve dark, colored or interrupted marks in the same location.
            strip = lab[y:y + height, x:x + width]
            neutral = np.max(np.abs(strip[:, :, 1:].astype(np.int16) - 128), axis=2) < 8
            if np.mean((strip[:, :, 0] >= 245) & neutral) >= 0.99:
                continue
        return True
    return _has_muted_outlines(lab, mask, size)


def _candidate(image):
    thumbnail = _thumbnail(image, _DETECTION_SIDE)
    raw_lab = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2LAB)
    lab = cv2.GaussianBlur(raw_lab, (5, 5), 0)
    edges = cv2.Canny(lab[:, :, 0], 29, 85)
    for channel in (1, 2):
        edges = cv2.bitwise_or(edges, cv2.Canny(lab[:, :, channel], 20, 48))
    edge_distance = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 3)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scores = []
    lab = lab.astype(np.float32)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:24]:
        if cv2.contourArea(contour) < edge_distance.size * 0.21:
            break
        perimeter = cv2.arcLength(contour, True)
        for tolerance in (0.012, 0.021, 0.035):
            corners = cv2.approxPolyDP(contour, tolerance * perimeter, True)
            if len(corners) != 4 or not cv2.isContourConvex(corners):
                continue
            quad = _ordered(corners.reshape(4, 2).astype(np.float32))
            if _geometry(quad, thumbnail.shape):
                score = _rim_score(lab, edge_distance, quad)
                if score is not None:
                    scores.append((score, quad))
            break
    if not scores:
        return None, False, "no_supported_quadrilateral"
    scores.sort(key=lambda item: item[0], reverse=True)
    score, quad = scores[0]
    scale = np.array((image.shape[1] - 1, image.shape[0] - 1)) / (
        thumbnail.shape[1] - 1, thumbnail.shape[0] - 1
    )
    for second_score, second in scores[1:]:
        if second_score < score - 0.12:
            break
        common, _ = cv2.intersectConvexConvex(quad, second)
        smallest = min(cv2.contourArea(quad), cv2.contourArea(second))
        largest = max(cv2.contourArea(quad), cv2.contourArea(second))
        if common / smallest < 0.94 or smallest / largest < 0.94:
            return (quad * scale).astype(np.float32), False, "ambiguous_quadrilaterals"
    if _has_outside_details(raw_lab, quad):
        return (quad * scale).astype(np.float32), False, "possible_content_outside_boundary"
    return (quad * scale).astype(np.float32), True, f"rim_score={score:.2f}"


def _crop_photo(image, quad, dpi):
    height, width = image.shape[:2]
    center = np.mean(quad, axis=0)
    tolerance = max(dpi / 150, min(height, width) * 0.003)
    rays = quad - center
    padded = quad + rays * (tolerance / np.linalg.norm(rays, axis=1))[:, None]
    padded = np.clip(padded, (0, 0), (width - 1, height - 1))
    x, y, crop_width, crop_height = cv2.boundingRect(padded.astype(np.float32))
    cropped = image[y:y + crop_height, x:x + crop_width].copy()
    crop_mask = _polygon_mask(cropped.shape, padded - (x, y))
    cropped[crop_mask == 0] = 255
    return cropped, (quad - (x, y)).astype(np.float32), padded


def _rectify(image, quad, *, trim, dpi):
    height, width = image.shape[:2]
    side = np.linalg.norm(np.roll(quad, -1, axis=0) - quad, axis=1)
    page_width = round((side[0] + side[2]) / 2)
    page_height = round((side[1] + side[3]) / 2)
    inset = round(max(dpi / 150, min(height, width) * 0.0025)) if trim else 0
    target = np.float32(((0, 0), (page_width - 1, 0),
                         (page_width - 1, page_height - 1), (0, page_height - 1)))
    target += (inset, inset)
    matrix = cv2.getPerspectiveTransform(quad, target)
    projected_page = target
    out_width, out_height = (page_width + inset * 2, page_height + inset * 2)
    if not trim:
        frame = np.float32(((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)))
        denominators = frame @ matrix[2, :2] + matrix[2, 2]
        if np.min(denominators) <= 0.24:
            return None
        moved = cv2.perspectiveTransform(frame[None], matrix)[0]
        x0, y0 = np.floor(moved.min(axis=0))
        x1, y1 = np.ceil(moved.max(axis=0))
        out_width, out_height = int(x1 - x0 + 1), int(y1 - y0 + 1)
        if out_width * out_height > width * height * 2.25:
            return None
        matrix[:2] -= np.array((x0, y0))[:, None] * matrix[2]
        projected_page = (target - (x0, y0)).astype(np.float32)
    if min(out_width, out_height) < 32 or max(out_width, out_height) >= 32000:
        return None
    result = cv2.warpPerspective(image, matrix, (out_width, out_height),
                                 flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    if inset:
        result[:inset] = 255
        result[-inset:] = 255
        result[:, :inset] = 255
        result[:, -inset:] = 255
    return result, projected_page


def _neutral_paper_tint(thumb, gray, illumination, mask):
    # The paper estimate must cover most of the verified region. Colored sheets
    # and areas with scarce paper-like pixels retain the local shadow treatment.
    gray_difference = illumination.astype(np.int16) - gray
    paper = (mask != 0) & (gray >= 148) & (gray_difference < 18) & (np.ptp(thumb, axis=2) <= 15)
    if np.count_nonzero(paper) < 0.58 * np.count_nonzero(mask):
        return None
    if np.percentile(illumination[paper], 87) < 216:
        return None
    samples = thumb[paper].astype(np.int16)
    return np.median(samples[:, (0, 2)] - samples[:, 1:2], axis=0).astype(np.float32)


def _lighten_shadows(image, quad):
    thumb = _thumbnail(image, _SHADOW_SIDE)
    gray = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    if min(gray.shape) < 48:
        return image
    if quad is None:
        # On full-bleed scans every border must already look paper-like.
        sides = (gray[0], gray[-1], gray[:, 0], gray[:, -1])
        if any(np.quantile(side, 0.15) < 151 for side in sides):
            return image
        mask = np.full(gray.shape, 255, np.uint8)
    else:
        scale = np.array((thumb.shape[1] - 1, thumb.shape[0] - 1)) / (
            image.shape[1] - 1, image.shape[0] - 1
        )
        mask = _polygon_mask(gray.shape, quad * scale)
        cv2.erode(mask, np.ones((5, 5), np.uint8), dst=mask)
        if not np.any(mask):
            return image

    # Extend the nearest paper color across the outside during illumination
    # estimation, so surrounding desk pixels cannot darken the paper estimate.
    if quad is not None:
        outside = cv2.bitwise_not(mask)
        _, labels = cv2.distanceTransformWithLabels(
            outside, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
        )
        inside = mask != 0
        color_by_label = np.zeros(int(labels.max()) + 1, dtype=np.uint8)
        color_by_label[labels[inside]] = gray[inside]
        gray = color_by_label[labels]
    kernel_size = max(7, round(min(gray.shape) * 0.045)) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    illumination = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    illumination = cv2.GaussianBlur(illumination, (0, 0), kernel_size * 0.50)
    visible = illumination[mask != 0]
    low, reference = np.percentile(visible, (10, 87))
    tint = _neutral_paper_tint(thumb, gray, illumination, mask) if quad is not None else None
    if tint is None and (reference < 148 or reference - low < 15):
        return image
    if tint is None:
        gain = np.rint(np.clip(reference - illumination - 4, 0, 48) * 0.84).astype(np.uint8)
    else:
        # Aim for a near-white luminance even when the photographed highlights
        # are gray. Keep the original channel differences and avoid clipping ink.
        gain = np.rint(np.clip((248 - illumination.astype(np.float32)) * 0.97, 0, 70)).astype(np.uint8)
    gain = cv2.multiply(gain, mask, scale=1 / 255)
    height, width = image.shape[:2]
    gain_full = cv2.resize(gain, (width, height), interpolation=cv2.INTER_LINEAR)
    illumination_full = cv2.resize(illumination, (width, height), interpolation=cv2.INTER_LINEAR)

    # Bound working memory and suppress edits on dark details and saturated inks.
    result = image.copy()
    changed = False
    for top in range(0, height, 128):
        region = slice(top, top + 128)
        source = image[region]
        surface = illumination_full[region].astype(np.float32)
        luma = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
        high = source.max(axis=2)
        if tint is None:
            span = high - source.min(axis=2)
            ink = np.clip(1 - (surface - luma - 15) / 47, 0, 1)
            pigment = np.clip(1 - (span.astype(np.float32) - 45) / 52, 0, 1)
        else:
            # Pale color fills can have similar luminance to shaded paper.
            # Compare their channel differences to the estimated paper tint.
            green = source[:, :, 1].astype(np.float32)
            red_difference = source[:, :, 0] - green - tint[0]
            blue_difference = source[:, :, 2] - green - tint[1]
            chroma = np.maximum(np.maximum(np.abs(red_difference), np.abs(blue_difference)),
                                np.abs(red_difference - blue_difference))
            pigment = np.clip((12 - chroma) / 7, 0, 1)
            ink = np.clip((26 - (surface - luma)) / 19, 0, 1)
        delta = np.minimum(255 - high, gain_full[region] * ink * pigment)
        enhancement = np.rint(delta).astype(np.uint8)
        changed = changed or bool(np.any(enhancement))
        result[region] = source + enhancement[:, :, None]
    return result if changed else image


def _normalize(quad, image):
    if quad is None:
        return None
    size = np.array((image.shape[1] - 1, image.shape[0] - 1))
    return tuple((float(x), float(y)) for x, y in quad / size)


def correct_photo(image, *, remove_background, perspective, shadows, dpi):
    """Process a single uint8 RGB image and return any original-space overlay."""
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise ValueError("Photo correction expects an 8-bit RGB image")
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Photo correction expects an 8-bit RGB image")
    if not (remove_background or perspective or shadows):
        return PhotoResult(image)
    if min(image.shape[:2]) < 48:
        return PhotoResult(image, reason="이미지가 너무 작아 사진 보정을 적용하기 어려웠습니다.",
                           diagnostics="image_too_small", review_required=True)
    current = image
    candidate = applied_quad = None
    reasons = []
    diagnostics = []
    review_required = False
    try:
        candidate, safe, detail = _candidate(image)
        diagnostics.append(detail)
        shadow_quad = candidate if safe else None
        if safe and perspective:
            rectified = _rectify(image, candidate, trim=remove_background, dpi=dpi)
            if rectified is None:
                reasons.append(_UNSAFE_WARP)
                diagnostics.append("perspective_rejected")
                review_required = True
            else:
                current, shadow_quad = rectified
                applied_quad = candidate
                diagnostics.append("perspective_applied")
                if remove_background:
                    diagnostics.append("background_removed")
        if safe and remove_background and current is image:
            current, shadow_quad, applied_quad = _crop_photo(image, candidate, dpi)
            diagnostics.append("background_removed")
        if not safe and (remove_background or perspective):
            if candidate is None:
                reasons.append(_LOW_CONFIDENCE)
            else:
                review_required = True
                if detail == "possible_content_outside_boundary":
                    reasons.append("문서 테두리 밖에 내용이 있을 수 있어 원래 범위를 유지했습니다.")
                else:
                    reasons.append("문서 테두리 후보가 여러 개라 원래 범위를 유지했습니다.")
        if shadows:
            reduced = current if candidate is not None and not safe else _lighten_shadows(
                current, shadow_quad
            )
            diagnostics.append("shadow_reduced" if reduced is not current else "shadow_unchanged")
            current = reduced
    except (cv2.error, MemoryError, OverflowError):
        reasons.append("이 페이지의 사진 보정을 계속하기 어려워 마지막 상태를 유지했습니다.")
        diagnostics.append("photo_processing_failed")
        review_required = True
    return PhotoResult(current, _normalize(candidate, image), current is not image,
                       " ".join(reasons), "; ".join(diagnostics), _normalize(applied_quad, image),
                       review_required=review_required)
