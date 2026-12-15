import numpy as np
from PIL import Image, ImageDraw
from pdfscanfix_edges import cleanup_edge_scan_noise
from pdfscanfix_worker import safe_recenter_shift, stages_for
from pdfscanfix_core import Settings


def test_distributed_dirty_margin_with_dark_specks_and_halos():
    rng = np.random.default_rng(19)
    a = np.full((1400, 1000, 3), 255, np.uint8)
    for y, x in zip(rng.integers(0, 1400, 4200), rng.integers(12, 42, 4200)):
        a[y, x] = rng.integers(65, 254)
    a[400:415, 32:38] = (50, 50, 50)
    a[600:640, 33:40] = (160, 35, 80)
    out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(a), text_rects=[(30, 399, 40, 416)])
    b = np.asarray(out)
    assert stats['directions']['left']['light_noise_px'] > 0
    assert np.all(mask[:, :stats['directions']['left']['final_px']] == 255)
    assert not np.any(mask[:, 27:])  # OCR protection includes padding.
    assert np.count_nonzero(b[:, :27, 0] < 245) < np.count_nonzero(a[:, :27, 0] < 245) * .1
    np.testing.assert_array_equal(a[:, 27:], b[:, 27:])


def test_original_margin_allowance_after_first_center_shift():
    rng = np.random.default_rng(29)
    a = np.full((1400, 1000, 3), 255, np.uint8)
    # 32px of new canvas padding; original paper dirt lies 20..44px in.
    for y, x in zip(rng.integers(0, 1400, 4200), rng.integers(52, 76, 4200)):
        a[y, x] = rng.integers(80, 254)
    out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(a), translated_by=(32, 0))
    assert stats['directions']['left']['light_noise_px'] > 0
    assert stats['directions']['left']['light_original_depth_px'] <= 50
    assert not np.any(mask[:, :32]) and not np.any(mask[:, 82:])
    assert np.count_nonzero(np.asarray(out)[:, 52:76, 0] < 245) < 20


def test_gray_design_is_unchanged():
    rng = np.random.default_rng(9)
    a = np.repeat(rng.integers(186, 224, (1000, 800, 1), dtype=np.uint8), 3, axis=2)
    out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(a))
    assert mask is None and stats['cleaned_pixels'] == 0
    np.testing.assert_array_equal(np.asarray(out), a)


def test_second_center_respects_cumulative_limits_and_enabled_directions():
    img = Image.new('RGB', (1000, 1000), 'white')
    layout = {'left': 100, 'right': 400, 'top': 100, 'bottom': 800,
              'protected_bounds': (100, 100, 400, 800), 'vertical_structure': False}
    opts = Settings(horizontal=True, vertical=False, x_max=5)
    dx, dy, _ = safe_recenter_shift(img, None, layout, opts, 300, (40, 0))
    assert (dx, dy) == (10, 0)
    assert 'recenter' in stages_for(opts)
    assert 'recenter' not in stages_for(Settings(edge=False))


def test_second_center_preserves_faint_edge_content():
    img = Image.new('RGB', (1000, 1000), 'white')
    ImageDraw.Draw(img).line((995, 100, 995, 200), fill=(220, 220, 220))
    layout = {'left': 100, 'right': 400, 'top': 100, 'bottom': 800,
              'protected_bounds': (100, 100, 400, 800), 'vertical_structure': False}
    dx, dy, _ = safe_recenter_shift(img, None, layout, Settings(vertical=False), 300, (0, 0))
    assert (dx, dy) == (4, 0)
