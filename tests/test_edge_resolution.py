"""Regression for high-resolution margin retry and original-pixel safeguards."""
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import pdfscanfix_edges as edge


@pytest.mark.parametrize('dpi', [220, 300, 600])
def test_dirty_margin_at_multiple_resolutions(dpi):
    rng = np.random.default_rng(31)
    page = np.full((1400, 1000, 3), 255, np.uint8)
    for y, x in zip(rng.integers(0, 1400, 2500), rng.integers(10, 38, 2500)):
        page[y, x] = rng.integers(60, 245)
    page[300:420, 180:400] = 30
    img = Image.fromarray(page).resize((round(1000*dpi/300), round(1400*dpi/300)), Image.Resampling.NEAREST)
    out, stats, mask, _ = edge.cleanup_edge_scan_noise(img, strength='강하게', analysis_dpi=dpi)
    assert stats['directions']['left']['final_px'] > 0
    assert stats['directions']['left']['final_px'] <= int(img.width*.05)
    assert out.size == img.size
    assert np.all(np.asarray(out)[mask > 0] == 255)
    np.testing.assert_array_equal(np.asarray(out)[mask == 0], np.asarray(img)[mask == 0])


def test_normalized_retry_keeps_full_resolution_color_and_faint_rule():
    band = np.full((200, 2400, 3), 255, np.uint8)
    # Simulate a successful reduced-scale candidate after native rejection.
    def fake(sample, limit, padding, strength, diagnostics):
        if sample.shape[1] == band.shape[1]:
            diagnostics['reason'] = '보호 구조 또는 유효 노이즈 부족'
            return None
        result = np.ones((limit, sample.shape[1]), dtype=bool)
        return result
    band[45, 300:600] = 230
    band[65:75, 120:130] = (240, 220, 220)
    with patch.object(edge, '_light_margin_noise_native', side_effect=fake):
        diag = {}
        mask = edge._light_margin_noise(band, 100, 6, '강하게', 2., diag)
    assert mask is not None
    assert np.all(mask[:39]) and not np.any(mask[39:])
    assert diag['method'] == 'normalized'
    assert diag['native_reason'] != diag['reason']


def test_ambiguous_dense_connected_noise_still_rejected():
    rng = np.random.default_rng(31)
    page = np.full((1400, 1000, 3), 255, np.uint8)
    for y, x in zip(rng.integers(0, 1400, 7200), rng.integers(10, 38, 7200)):
        page[y, x] = rng.integers(60, 245)
    out, stats, mask, _ = edge.cleanup_edge_scan_noise(Image.fromarray(page), strength='강하게', analysis_dpi=300)
    assert stats['directions']['left']['final_px'] == 0
    np.testing.assert_array_equal(np.asarray(out), page)
