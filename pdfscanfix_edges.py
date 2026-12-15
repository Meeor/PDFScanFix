"""Revalidate edge-connected scan artifacts before whitening them in place."""

import math

import cv2
import numpy as np
from PIL import Image


SIDES = ('top', 'bottom', 'left', 'right')

# Preserve the per-edge limits and the legacy strength thresholds for line/gradient
# evidence. A stronger mode also admits lighter neutral scan artifacts.
STRENGTH = {
    '보수적': (0.56, 25, 28, 142),
    '중간': (0.48, 21, 23, 160),
    '강하게': (0.40, 17, 18, 177),
}


def _sides(array):
    return array, array[::-1], np.swapaxes(array, 0, 1), np.swapaxes(array[:, ::-1], 0, 1)


def _geometry_candidates(rgb, strength, search_depths):
    """Keep Hough, color-transition, and gradient evidence for the first detection.

    Geometry can suggest an internal rule. It never authorizes deletion by itself.
    Bound detection resolution so a 600-DPI page does not need full-size Sobel buffers.
    """
    min_line, gradient_threshold, color_threshold, _ = STRENGTH[strength]
    height, width = rgb.shape[:2]
    scale = min(1.0, 1200 / max(height, width))
    if scale < 1.0:
        sample_size = (max(3, round(width * scale)), max(3, round(height * scale)))
        sample = cv2.resize(rgb, sample_size, interpolation=cv2.INTER_AREA)
    else:
        sample = rgb

    h, w = sample.shape[:2]
    axis_scales = (h / height, h / height, w / width, w / width)
    scans = [int(depth * ratio) for depth, ratio in zip(search_depths, axis_scales)]
    hits = [[] for _ in SIDES]
    gray = cv2.GaussianBlur(cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    lines = cv2.HoughLinesP(
        cv2.Canny(gray, 35, 110), 1, np.pi / 1800,
        threshold=max(45, int(w * 0.035)),
        minLineLength=max(20, int(min(w, h) * 0.22)),
        maxLineGap=max(4, int(min(w, h) * 0.018)),
    )
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
            if dx >= w * min_line and dy <= dx * 0.039:
                pos = round((int(y1) + int(y2)) / 2)
                hits[0].append((pos, 'hough'))
                hits[1].append((h - pos, 'hough'))
            if dy >= h * min_line and dx <= dy * 0.039:
                pos = round((int(x1) + int(x2)) / 2)
                hits[2].append((pos, 'hough'))
                hits[3].append((w - pos, 'hough'))

    gray_sides, color_sides = _sides(gray), _sides(sample)
    results = []
    for index, depth in enumerate(scans):
        candidates = [(pos, src) for pos, src in hits[index] if 1 < pos <= depth]
        if depth >= 4:
            band = gray_sides[index][:depth + 2]
            gradient = cv2.Sobel(band, cv2.CV_16S, 0, 1, ksize=3)
            scores = np.mean((gradient > gradient_threshold) | (gradient < -gradient_threshold), axis=1)
            high_score = max(scores[2:depth + 1])
            if high_score >= 0.16:
                positions = np.flatnonzero(scores[2:depth + 1] >= high_score * 0.82)
                candidates.append((int(positions[-1]) + 2, 'gradient'))

            # Sample several lines across the band and require agreement on depth.
            columns = np.linspace(0.03, 0.97, 11) * (band.shape[1] - 1)
            samples = color_sides[index][:depth + 1, columns.astype(int)].astype(np.float32)
            samples = cv2.GaussianBlur(samples, (1, 5), sigmaX=1.6)
            jumps = np.linalg.norm(np.diff(samples, axis=0), axis=2)
            agreement = np.count_nonzero(jumps[2:] >= color_threshold, axis=1)
            for pos in np.flatnonzero(agreement >= 3):
                candidates.append((int(pos) + 3, 'color'))

        position, source = max(candidates, key=lambda item: item[0], default=(0, 'none'))
        results.append((round(position / axis_scales[index]), source))
    return results


def _paper_is_distinct(rgb):
    height, width = rgb.shape[:2]
    rows = np.linspace(height * 0.22, (height - 1) * 0.78, 48).astype(int)
    columns = np.linspace(width * 0.22, (width - 1) * 0.78, 48).astype(int)
    sample = rgb[np.ix_(rows, columns)]
    minimum, maximum = np.min(sample, axis=2), np.max(sample, axis=2)
    return np.mean((minimum >= 183) & (maximum - minimum <= 22)) >= 0.50


def _connected_depth(band, darkness, *, recheck):
    """Measure a fresh run of neutral dark rows or columns starting at the page edge."""
    trim = band.shape[1] // 5
    central = band[:, trim:band.shape[1] - trim]
    if not recheck:
        central = central[:, ::max(1, central.shape[1] // 192)]
    min_coverage = 0.86 if recheck else 0.78

    for start in range(0, len(central), 64):
        chunk = central[start:start + 64]
        minimum, maximum = np.min(chunk, axis=2), np.max(chunk, axis=2)
        artifact = (maximum <= darkness) & (maximum - minimum <= 26)
        breaks = np.flatnonzero(np.mean(artifact, axis=1) < min_coverage)
        if len(breaks):
            return start + int(breaks[0])
    return len(central)


def _faint_foreground_row(brightness, chroma, reference, center):
    """Find connected low-contrast ink and color beyond typical strip texture."""
    chroma_reference = np.median(chroma[:, center], axis=1, keepdims=True)
    weak_marks = np.zeros(brightness.shape, dtype=bool)
    for values, baseline in ((brightness, reference), (chroma, chroma_reference)):
        deviation = np.abs(values - baseline)
        texture = np.median(deviation[:, center], axis=1)
        threshold = np.maximum(10, 4 * texture + 3)
        weak_marks |= deviation >= threshold[:, None]
    if not np.any(weak_marks):
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(weak_marks.astype(np.uint8), connectivity=8)
    coherent = stats[1:, cv2.CC_STAT_AREA] >= 5
    if np.any(coherent):
        return int(np.min(stats[1:, cv2.CC_STAT_TOP][coherent]))
    return None


def _visual_content_limit(band, limit, padding):
    """Guard ink and color with full-width checks, including the shared corners."""
    trim = band.shape[1] // 5
    center = slice(trim, band.shape[1] - trim)
    previous_row_brightness = None
    for start in range(0, limit, 64):
        rows_to_check = min(64, limit - start)
        # Keep enough neighboring rows to confirm a faint mark split by a tile.
        # The extra rows cannot themselves reduce the allowed depth.
        chunk = band[start:start + rows_to_check + 4]
        minimum, maximum = np.min(chunk, axis=2), np.max(chunk, axis=2)
        # Taking the median over the central cross-section excludes adjoining corners.
        brightness = minimum.astype(np.int16)
        chroma = maximum - minimum
        median = np.median(brightness[:, center], axis=1)
        reference = median[:, None]
        marked = (chroma >= 29) | (brightness <= reference - 32) | (brightness >= reference + 40)
        # A continuous rule can span the entire width and disappear into the row's
        # own median. Compare adjacent rows to keep that rule out of the mask.
        previous = median[0] if previous_row_brightness is None else previous_row_brightness
        sharp_change = np.abs(np.diff(median, prepend=previous)) >= 12
        locations = np.flatnonzero(np.any(marked, axis=1) | sharp_change)
        first = min(rows_to_check, int(locations[0])) if len(locations) else rows_to_check
        faint = _faint_foreground_row(brightness, chroma, reference, center)
        if faint is not None:
            first = min(first, faint)
        if first < rows_to_check:
            return max(0, start + first - padding)
        previous_row_brightness = median[rows_to_check - 1]
    return limit


def _text_limits(width, height, rectangles, shift_x, shift_y, padding):
    top, bottom, left, right = height, height, width, width
    for x1, y1, x2, y2 in rectangles:
        x1, x2 = x1 + shift_x, x2 + shift_x
        y1, y2 = y1 + shift_y, y2 + shift_y
        if x2 + padding <= 0 or y2 + padding <= 0 or x1 - padding >= width or y1 - padding >= height:
            continue
        top = min(top, math.floor(y1 - padding))
        bottom = min(bottom, height - math.ceil(y2 + padding))
        left = min(left, math.floor(x1 - padding))
        right = min(right, width - math.ceil(x2 + padding))
    return tuple(max(0, value) for value in (top, bottom, left, right))


def _raster_bands(array, x0, y0, x1, y1):
    height, width = array.shape[:2]
    upper, lower, left, right = _sides(array)
    return (upper[y0:, x0:x1], lower[height - y1:, x0:x1],
            left[x0:, y0:y1], right[width - x1:, y0:y1])


def _stripe_residue(band, prefix, limit, padding, darkness):
    """Continue a verified neutral stripe only along lanes that lead to clear paper."""
    if prefix < 5 or limit <= prefix:
        return None
    # Inspect adjacent paper and the narrow rendering fringe. Only emit a mask
    # inside the actual cap, even when the paper transition is just beyond it.
    fringe = max(1, min(7, padding))
    continuation = band[prefix:limit + fringe + 2]
    if continuation.shape[0] < 2:
        return None
    minimum, maximum = np.min(continuation, axis=2), np.max(continuation, axis=2)
    chroma = maximum - minimum
    paper = (minimum >= 183) & (chroma <= 22)
    light = np.argmax(paper, axis=0)
    lanes = np.arange(continuation.shape[1])
    reaches_paper = paper[light, lanes] & (light + 1 < len(paper))
    reaches_paper &= paper[np.minimum(light + 1, len(paper) - 1), lanes]

    trim = len(lanes) // 5
    center = slice(trim, len(lanes) - trim)
    observed = light[center][reaches_paper[center]]
    if len(observed) < 0.55 * len(lanes[center]):
        return None
    low, high = np.quantile(observed, (0.10, 0.90))
    if high - low < max(3, fringe):
        return None
    coherent = reaches_paper & (light >= low - 2 * fringe) & (light <= high + 2 * fringe)

    # A new object in the stripe must not be swept into an irregular trim. Compare
    # every lane with its known neutral shade, excluding only the immediate
    # grayscale antialias/sharpening fringe where clean paper was confirmed.
    seed = np.median(np.min(band[max(0, prefix - 8):prefix], axis=2), axis=0)
    depths = np.arange(len(continuation))[:, None]
    before_paper = depths < light
    neutral_core = np.abs(minimum - seed) <= 9
    fringe_area = depths >= light - fringe
    marked = np.any(before_paper & ((chroma > 8) | (~neutral_core & ~fringe_area)), axis=0)
    jumping = reaches_paper[:-1] & reaches_paper[1:] & (np.abs(np.diff(light)) > fringe + 1)
    marked[:-1] |= jumping
    marked[1:] |= jumping
    if np.any(marked):
        kernel = np.ones((1, 2 * max(1, padding) + 1), dtype=np.uint8)
        marked = cv2.dilate(marked[None, :].astype(np.uint8), kernel)[0] != 0
    eligible = coherent & (seed <= darkness) & ~marked
    mask = (before_paper & eligible)[:limit - prefix]
    return mask if np.any(mask) else None


def _light_margin_noise_native(band, limit, padding, strength, diagnostics=None):
    """Find a repeated, localized dirty white margin, including dark specks.

    Preserve coherent print and color. Unlike the legacy stripe detector, the
    dirty strip can begin behind a white fringe and contain discontinuous ink.
    """
    def reject(reason):
        if diagnostics is not None:
            diagnostics["reason"] = reason
        return None

    if limit < 3 or band.shape[1] < 80:
        return reject("범위 부족")
    context = min(len(band), limit + max(12, 3 * padding, limit // 2))
    if context <= limit + 2:
        return reject("주변 비교 영역 부족")
    sample = band[:context]
    low, high = np.min(sample, axis=2), np.max(sample, axis=2)
    chroma = high - low
    inner = low[limit:]
    if np.mean((inner >= 240) & (chroma[limit:] <= 15)) < .78:
        return reject("내부 흰 여백 부족")
    reference = float(np.percentile(inner, 85))
    if reference < 245 or np.mean((low[:limit] >= 235) & (chroma[:limit] <= 15)) < .68:
        return reject("밝은 종이 비율 부족")
    contrast = {'보수적': 8, '중간': 6, '강하게': 5}[strength]
    # Require a dirty band repeated along the edge, rather than isolated text.
    neutral = (chroma <= 15) & (low <= reference - contrast)
    marks = (low <= reference - contrast) | (chroma > 15)
    scale = max(1., band.shape[1] / 1750.)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(marks.astype(np.uint8), connectivity=8)
    eligible = np.zeros(count, dtype=bool)
    if count > 1:
        st = stats[1:]
        eligible[1:] = ((st[:, 4] <= max(12, round(32 * scale * scale))) &
                        (st[:, 2] <= max(5, round(8 * scale))) &
                        (st[:, 3] <= max(5, round(8 * scale))))
    eligible[np.unique(labels[chroma > 15])] = False
    seeds = eligible[labels] & neutral
    # Preserve lines, text-sized components and colored marks plus a margin.
    protected = marks & ~seeds
    radius = max(1, padding)
    guarded = cv2.dilate(protected.astype(np.uint8), np.ones((2*radius+1, 2*radius+1), np.uint8)) != 0
    candidate = seeds[:limit] & ~guarded[:limit]
    segments = np.array_split(candidate, 10, axis=1)
    if sum(np.mean(part) >= .002 for part in segments if part.size) < 6:
        return reject("반복 분포 부족")
    if np.mean(candidate) < .003:
        return reject("노이즈 밀도 부족")
    # The depth profile identifies the actual dirty strip, not the entire cap.
    density = np.mean(candidate, axis=1)
    smooth = np.convolve(density, np.ones(5)/5, mode='same') if len(density) >= 5 else density
    active = np.flatnonzero(smooth >= max(.003, float(smooth.max()) * .10))
    if len(active) < 3:
        return reject("연속 깊이 부족")
    first, last = int(active[0]), int(active[-1])+1
    # A broad uniform textured background is not an isolated scan stripe.
    if first == 0 and last == limit and np.mean(neutral[limit:]) >= .65 * np.mean(neutral[:limit]):
        return reject("균일한 디자인 배경")
    first, last = max(0, first-2*radius), min(limit, last+2*radius)
    # Convert the detected dirty band into an edge-anchored rectangular strip.
    # Preserve protected structures by shortening the entire strip.
    result = np.zeros_like(candidate)
    # A full strip must never bridge a protected component. Stop before
    # the first protected row, even when noise continues farther inward.
    blocked = np.flatnonzero(np.any(guarded[:last], axis=1))
    if len(blocked):
        last = min(last, int(blocked[0]))
    if last <= first or not np.any(candidate[first:last]):
        return reject("보호 구조 또는 유효 노이즈 부족")
    result[:last] = True
    return result if np.any(result) else None



def _light_margin_noise(band, limit, padding, strength, page_scale=1.0, diagnostics=None):
    # Keep the native detector first. At high output DPI, retry its texture
    # analysis near 300 DPI, while retaining the original OCR and geometry caps.
    diag = diagnostics if diagnostics is not None else {}
    native_diag = {}
    native = _light_margin_noise_native(band, limit, padding, strength, native_diag)
    diag['native_reason'] = native_diag.get('reason', '정상')
    if native is not None:
        diag.update(method='native', reason='정상')
        return native
    diag['reason'] = diag['native_reason']
    if page_scale <= 1.15:
        return None
    factor = 0.5 if 1.8 <= page_scale <= 2.2 else 1.0 / page_scale
    context = min(len(band), limit + max(12, 3 * padding, limit // 2))
    if context < 4 or limit < 3:
        return None
    sample = cv2.resize(band[:context], (max(1, round(band.shape[1]*factor)),
                       max(1, round(context*factor))), interpolation=cv2.INTER_CUBIC)
    ratio = len(sample) / context
    small_limit = min(len(sample)-3, round(limit*ratio))
    diag['analysis_scale'] = round(ratio, 4)
    retry_diag = {}
    result = _light_margin_noise_native(sample, small_limit, max(1, round(padding*ratio)), strength, retry_diag)
    if result is None:
        diag['reason'] = retry_diag.get('reason', '축소 분석 근거 부족')
        return None
    depth = min(limit, int(np.count_nonzero(np.any(result, axis=1)) / ratio))
    # Full-resolution veto: retain colored marks, coherent ink and long faint
    # lines. Do not blindly upscale a deletion mask from the analysis image.
    raw = band[:depth]
    if not len(raw):
        return None
    lo, hi = np.min(raw, axis=2), np.max(raw, axis=2)
    marks = ((lo < 210) | (hi-lo > 15)).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(marks, connectivity=8)
    st = stats[1:]
    if len(st):
        coherent = ((st[:, 4] >= max(12, round(36*page_scale**2))) &
                    ((st[:, 2] >= round(10*page_scale)) | (st[:, 3] >= round(10*page_scale))))
        if np.any(coherent):
            depth = min(depth, max(0, int(st[coherent, 1].min())-padding))
    _, _, faint_stats, _ = cv2.connectedComponentsWithStats((lo < 242).astype(np.uint8), connectivity=8)
    st = faint_stats[1:]
    if len(st):
        # A long, thin component is likely a printed rule or frame, even if pale.
        long_side = np.maximum(st[:, 2], st[:, 3])
        short_side = np.minimum(st[:, 2], st[:, 3])
        rule = (long_side >= round(32*page_scale)) & (long_side >= 6*short_side)
        if np.any(rule):
            depth = min(depth, max(0, int(st[rule, 1].min())-padding))
    color_rows = np.flatnonzero(np.any(hi-lo > 15, axis=1))
    if len(color_rows):
        depth = min(depth, max(0, int(color_rows[0])-padding))
    if depth <= 0:
        diag['reason'] = '원본 해상도 보호 검사'
        return None
    diag.update(method='normalized', reason='정상', final_depth_px=depth)
    result = np.zeros((limit, band.shape[1]), dtype=bool)
    result[:depth] = True
    return result


def cleanup_edge_scan_noise(
    img,
    top_bottom_ratio=0.10,
    left_right_ratio=0.05,
    strength='보수적',
    detect_boundary=True,
    *,
    text_rects=(),
    shift_x=0.0,
    shift_y=0.0,
    padding_px=None,
    translated_by=(0, 0),
    side_ratios=None,
    use_user_limit_on_excess=False,
    analysis_dpi=None,
):
    """Return the same-size image, diagnostics, and a separate deletion overlay.

    If specified, side_ratios supplies fractions for top, bottom, left, and right.
    The overflow option changes the recheck cap, leaving all evidence checks active.
    """
    rgb_image = img if img.mode == 'RGB' else img.convert('RGB')
    rgb = np.asarray(rgb_image)
    height, width = rgb.shape[:2]
    axes = (height, height, width, width)
    if side_ratios is None:
        side_ratios = (top_bottom_ratio, top_bottom_ratio, left_right_ratio, left_right_ratio)
    ratios = tuple(min(maximum, max(0.01, ratio)) for ratio, maximum in
                   zip(side_ratios, (0.10, 0.10, 0.05, 0.05), strict=True))
    limits = tuple(int(axis * ratio) for axis, ratio in zip(axes, ratios, strict=True))
    # Look beyond the permitted area to distinguish an oversized artifact from one
    # that ends just inside the normal search range.
    search_depths = (int(height * 0.25), int(height * 0.25), int(width * 0.18), int(width * 0.18))
    strength = strength if strength in STRENGTH else '보수적'
    darkness = STRENGTH[strength][-1]
    padding = max(3, int(min(width, height) * 0.0015)) if padding_px is None else max(0, int(padding_px))
    text_limits = _text_limits(width, height, text_rects, shift_x, shift_y, padding)
    geometry = _geometry_candidates(rgb, strength, search_depths) if detect_boundary and min(width, height) >= 20 else [(0, 'none')] * 4
    has_paper = min(width, height) >= 20 and _paper_is_distinct(rgb)
    agreement_px = max(2, math.ceil(max(width, height) / 600))
    directions = {}
    page_scale = max(1., float(analysis_dpi) / 300.) if analysis_dpi else max(1., min(width, height) / 2480.)
    stripes = []

    # Start at the original raster edge after any known centering translation.
    # Both perpendicular padding and padding along the scan axis are synthetic.
    move_x, move_y = translated_by
    x0, x1 = max(0, move_x), width + min(0, move_x)
    y0, y1 = max(0, move_y), height + min(0, move_y)
    bands = _raster_bands(rgb, x0, y0, x1, y1)
    offsets = (y0, height - y1, x0, width - x1)
    clipped = (max(0, -move_y), max(0, move_y), max(0, -move_x), max(0, move_x))

    for side, band, offset, lost, axis, user_limit, search_limit, text_limit, candidate in zip(
        SIDES, bands, offsets, clipped, axes, limits, search_depths, text_limits, geometry, strict=True,
    ):
        can_scan = has_paper and band.shape[1] >= 20
        detected = _connected_depth(band[:max(0, search_limit - offset)], darkness, recheck=False) if can_scan else 0
        if detected:
            detected += offset
        geometric_depth, source = candidate
        first_depth = geometric_depth if geometric_depth > detected + agreement_px else detected
        if detected and first_depth == detected:
            source = 'edge-connected'
        recheck_cap = user_limit if use_user_limit_on_excess else min(user_limit, int(axis * 0.05))
        fallback_limit = recheck_cap if first_depth > user_limit else None
        cap = fallback_limit if fallback_limit is not None else min(first_depth, user_limit)

        # Recreate evidence within the exact permitted window. It may stop before
        # reaching the cap, even when the first detector saw a much deeper line.
        local_cap = max(0, cap - offset)
        local_text = max(0, text_limit - offset)
        verified = _connected_depth(band[:local_cap], darkness, recheck=True) if can_scan and local_cap else 0
        protected_cap = _visual_content_limit(band, min(verified, local_text), padding)
        if protected_cap < verified:
            final_depth = _connected_depth(band[:protected_cap], darkness, recheck=True)
            reason = '보호 대상 앞까지 정리' if final_depth else '가장자리에 닿은 보호 대상'
        else:
            final_depth = verified
            reason = '제한 재검증' if fallback_limit is not None else '정상'
            if not final_depth:
                reason = '외곽 얼룩의 색상 또는 연결 근거 부족'

        # The first detector often measures the shallowest still-connected row.
        # For the narrow contour check, allow the whole recheck or user window.
        residue_limit = recheck_cap if fallback_limit is not None else user_limit
        local_residue_limit = max(0, min(residue_limit, text_limit) - offset)
        residue = _stripe_residue(band, final_depth, local_residue_limit, padding, darkness)
        residue_px = 0
        if residue is not None:
            # Extend only through rows whose unverified pixels are clean paper.
            # No holes or jumps over protected ink are allowed in a full strip.
            fringe = band[final_depth:final_depth + len(residue)]
            lo, hi = np.min(fringe, axis=2), np.max(fringe, axis=2)
            paper = (lo >= 245) & (hi - lo <= 10)
            blocked = np.flatnonzero(np.any(~(residue | paper), axis=1))
            depth = int(blocked[0]) if len(blocked) else len(residue)
            active = np.flatnonzero(np.any(residue[:depth], axis=1))
            if len(active):
                extra = int(active[-1]) + 1
                residue_px = int(np.count_nonzero(residue[:extra]))
                final_depth += extra
        stripes.append((final_depth, None))

        # Only use the new path if the original dark-stripe path found no
        # connected dark border. Never bypass its explicit content rejection.
        light_mask = None
        light_diagnostics = {}
        light_cap = 0
        if can_scan and not detected and not final_depth and residue is None:
            # The first centering can move the original edge inward. Synthetic
            # white padding must not consume the original-paper allowance.
            light_cap = max(0, min(recheck_cap - lost, text_limit - offset))
            light_mask = _light_margin_noise(band, light_cap, padding, strength, page_scale, light_diagnostics)
            if light_mask is not None:
                final_depth = int(np.flatnonzero(np.any(light_mask, axis=1))[-1]) + 1
                reason = '옅은 가장자리 점·얼룩 정리'
                source = 'light-margin-noise'
                stripes[-1] = (final_depth, None)
        else:
            light_diagnostics['reason'] = ('밝은 종이 근거 부족' if not can_scan else '기존 진한 경계 검출 경로 사용')

        directions[side] = {
            'first_px': first_depth,
            'user_limit_px': user_limit,
            'fallback_px': fallback_limit,
            'protection_px': verified - protected_cap,
            'final_px': offset + final_depth if final_depth else 0,
            'residue_px': residue_px,
            'light_noise_px': int(np.count_nonzero(light_mask)) if light_mask is not None else 0,
            'light_original_depth_px': lost + final_depth if light_mask is not None else 0,
            'light_cap_px': light_cap,
            'ocr_limit_px': text_limit,
            'light_diagnostics': light_diagnostics,
            'source': source,
            'reason': reason,
        }

    top, bottom, left, right = (decision['light_original_depth_px'] or decision['final_px'] for decision in directions.values())
    keep = (left, top, width - right, height - bottom)
    keep_w, keep_h = keep[2] - keep[0], keep[3] - keep[1]
    geometry_skipped = keep_w <= 0 or keep_h <= 0 or keep_w / width < 0.90 or keep_h / height < 0.80
    # Shared corners are whitened once in a common mask. Each included corner was
    # checked in both bands using its original pixels and the full OCR bounds.
    if geometry_skipped:
        for decision in directions.values():
            decision['final_px'] = 0
            decision['residue_px'] = 0
            decision['light_noise_px'] = 0
            decision['light_original_depth_px'] = 0
            decision['reason'] = '유지 사각형 검증 실패'
        keep = (0, 0, width, height)
        stripes = [(0, None)] * 4

    top, bottom, left, right = (depth for depth, _ in stripes)
    rects = [(x0, y0, x1, y0 + top), (x0, y1 - bottom, x1, y1),
             (x0, y0, x0 + left, y1), (x1 - right, y0, x1, y1)]
    rects = [(x1, y1, x2, y2) for x1, y1, x2, y2 in rects if x2 > x1 and y2 > y1]
    output, mask = rgb_image, None
    if rects:
        output = rgb_image.copy()
        mask = np.zeros((height, width), dtype=np.uint8)
        for region, (depth, _) in zip(_raster_bands(mask, x0, y0, x1, y1), stripes, strict=True):
            region[:depth] = 255
        output.paste((255, 255, 255), (0, 0, width, height), Image.fromarray(mask))

    cleaned_pixels = int(np.count_nonzero(mask)) if mask is not None else 0
    stats = {
        'directions': directions,
        'analysis_dpi': analysis_dpi,
        'edge_strength': strength,
        'protection_padding_px': padding,
        'boundary_detected': any(decision['first_px'] for decision in directions.values()),
        'cleaned_pixels': cleaned_pixels,
        'light_noise_pixels': sum(item['light_noise_px'] for item in directions.values()),
        'rectangles': len(rects),
        'edge_area_ratio': round(cleaned_pixels / max(1, width * height), 4),
        'over_detected': any(decision['fallback_px'] is not None for decision in directions.values()),
        'use_user_limit_on_excess': use_user_limit_on_excess,
        'geometry_skipped': geometry_skipped,
        'keep_rect': keep,
        'side_percentages': dict(zip(SIDES, (ratio * 100 for ratio in ratios), strict=True)),
        'top_bottom_percent': ratios[0] * 100 if ratios[0] == ratios[1] else None,
        'left_right_percent': ratios[2] * 100 if ratios[2] == ratios[3] else None,
        'sources': tuple(decision['source'] for decision in directions.values()),
        'rejected_sides': tuple(side for side, decision in directions.items() if decision['first_px'] and not decision['final_px']),
    }
    return output, stats, mask, rects
