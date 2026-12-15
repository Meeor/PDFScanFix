import unittest

import numpy as np
from PIL import Image

from pdfscanfix_edges import cleanup_edge_scan_noise


def scanned_page(top=0, bottom=0, left=0, right=0):
    page = np.full((1000, 1000, 3), 252, dtype=np.uint8)
    if top:
        page[:top] = 44
    if bottom:
        page[-bottom:] = 44
    if left:
        page[:, :left] = 44
    if right:
        page[:, -right:] = 44
    return page


class EdgeCleanupTests(unittest.TestCase):
    def test_ordinary_eight_percent_is_not_capped_to_five(self):
        page = scanned_page(top=80)

        output, stats, mask, rectangles = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 80)
        self.assertEqual(output.size, (1000, 1000))
        self.assertTrue(np.all(np.asarray(output)[:80] == 255))
        np.testing.assert_array_equal(np.asarray(output)[80:], page[80:])
        self.assertTrue(np.all(mask[:80] == 255))
        self.assertFalse(np.any(mask[80:]))
        self.assertEqual(rectangles, [(0, 0, 1000, 80)])

    def test_translated_canvas_padding_does_not_hide_perpendicular_edge(self):
        page = scanned_page(top=150)
        page[32:44, 450:510] = 64
        shifted = np.full_like(page, 255)
        shifted[:, 12:] = page[:, :-12]
        image = Image.fromarray(shifted)

        _, normal_stats, _, _ = cleanup_edge_scan_noise(image)
        cleaned, stats, mask, _ = cleanup_edge_scan_noise(image, translated_by=(12, 0))

        self.assertEqual(normal_stats['directions']['top']['final_px'], 0)
        self.assertEqual(stats['directions']['top']['final_px'], 29)
        self.assertTrue(np.all(mask[:29, 12:] == 255))
        self.assertFalse(np.any(mask[:, :12]))
        np.testing.assert_array_equal(np.asarray(cleaned)[32:44, 462:522], shifted[32:44, 462:522])

    def test_jagged_bottom_border_clears_attached_pixels_and_preserves_detached_marks(self):
        page = scanned_page()
        depth = 35 + np.rint(6 * np.sin(np.arange(1000) / 23)).astype(int)
        stripe = np.arange(1000)[:, None] >= 1000 - depth[None, :]
        page[stripe] = 55
        page[943:947, 400:407] = 55
        page[941:946, 460:485] = (225, 224, 249)

        cleaned, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertGreater(stats['directions']['bottom']['residue_px'], 0)
        expected = np.zeros_like(stripe)
        expected[-stats['directions']['bottom']['final_px']:] = True
        np.testing.assert_array_equal(mask > 0, expected)
        np.testing.assert_array_equal(np.asarray(cleaned)[~expected], page[~expected])
        self.assertTrue(np.all(np.asarray(cleaned)[expected] == 255))
        self.assertTrue(np.all(expected[stripe]))

    def test_axis_padding_is_not_treated_as_dark_stripe_or_counted_in_mask(self):
        page = scanned_page()
        depth = 27 + np.rint(5 * np.sin(np.arange(1000) / 27)).astype(int)
        stripe = (np.arange(1000)[None, :] >= 12) & (np.arange(1000)[None, :] < 12 + depth[:, None])
        page[stripe] = 55
        page[:, :12] = 255

        cleaned, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page), translated_by=(12, 0))

        self.assertLessEqual(stats['directions']['left']['final_px'], 50)
        expected = np.zeros_like(stripe)
        expected[:, 12:stats['directions']['left']['final_px']] = True
        np.testing.assert_array_equal(mask > 0, expected)
        np.testing.assert_array_equal(np.asarray(cleaned)[~expected], page[~expected])

    def test_jagged_border_refinement_does_not_cut_padded_ink_or_apply_past_user_cap(self):
        page = scanned_page()
        depth = 37 + np.rint(5 * np.sin(np.arange(1000) / 25)).astype(int)
        stripe = np.arange(1000)[:, None] >= 1000 - depth[None, :]
        page[stripe] = 55
        page[978:985, 400:410] = (60, 55, 69)
        page[978:985, 500:510] = (68, 68, 68)
        opts = {"side_ratios": (0.10, 0.04, 0.05, 0.05), "use_user_limit_on_excess": True}

        cleaned, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page), **opts)

        self.assertGreater(stats['directions']['bottom']['final_px'], 0)
        self.assertLessEqual(stats['directions']['bottom']['final_px'], 40)
        self.assertFalse(np.any(mask[:960]))
        for x in (400, 500):
            self.assertFalse(np.any(mask[978:985, x:x + 10]))
            np.testing.assert_array_equal(np.asarray(cleaned)[978:985, x:x + 10], page[978:985, x:x + 10])

        _, _, ocr_mask, _ = cleanup_edge_scan_noise(
            Image.fromarray(page), **opts, text_rects=[(590, 930, 635, 967)], padding_px=4,
        )
        self.assertFalse(np.any(ocr_mask[:971]))

    def test_over_detection_rechecks_each_direction_and_obeys_smaller_user_cap(self):
        page = scanned_page(top=150, bottom=200, left=120, right=120)

        output, stats, mask, _ = cleanup_edge_scan_noise(
            Image.fromarray(page), left_right_ratio=0.03
        )

        directions = stats['directions']
        self.assertEqual([d['final_px'] for d in directions.values()], [50, 50, 30, 30])
        self.assertEqual([d['first_px'] for d in directions.values()], [150, 200, 120, 120])
        self.assertEqual([d['fallback_px'] for d in directions.values()], [50, 50, 30, 30])
        self.assertEqual(int(np.count_nonzero(mask)), 154000)
        self.assertEqual(int(np.count_nonzero(np.any(np.asarray(output) != page, axis=2))), 154000)

    def test_normal_left_three_and_oversized_right_five(self):
        page = scanned_page(left=30, right=120)
        _, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(page))
        self.assertEqual(stats['directions']['left']['final_px'], 30)
        self.assertEqual(stats['directions']['right']['final_px'], 50)

    def test_per_side_limits_and_optional_overflow_recheck_cap(self):
        page = Image.fromarray(scanned_page(top=150, bottom=200, left=120, right=120))
        limits = (0.08, 0.03, 0.04, 0.02)

        _, safe_stats, _, _ = cleanup_edge_scan_noise(page, side_ratios=limits)
        _, user_stats, mask, _ = cleanup_edge_scan_noise(
            page, side_ratios=limits, use_user_limit_on_excess=True,
        )

        self.assertEqual([item['user_limit_px'] for item in safe_stats['directions'].values()], [80, 30, 40, 20])
        self.assertEqual([item['final_px'] for item in safe_stats['directions'].values()], [50, 30, 40, 20])
        self.assertEqual([item['fallback_px'] for item in user_stats['directions'].values()], [80, 30, 40, 20])
        self.assertEqual([item['final_px'] for item in user_stats['directions'].values()], [80, 30, 40, 20])
        self.assertTrue(np.all(mask[:80] == 255))
        self.assertFalse(np.any(mask[80:970, 40:980]))

    def test_user_overflow_limit_still_requires_fresh_edge_evidence(self):
        page = scanned_page(top=20)
        page[146:150, 100:900] = 30

        output, stats, mask, _ = cleanup_edge_scan_noise(
            Image.fromarray(page), side_ratios=(0.08, 0.06, 0.03, 0.04),
            use_user_limit_on_excess=True,
        )

        top = stats['directions']['top']
        self.assertGreater(top['first_px'], 80)
        self.assertEqual(top['fallback_px'], 80)
        self.assertEqual(top['final_px'], 20)
        self.assertFalse(np.any(mask[20:]))
        np.testing.assert_array_equal(np.asarray(output)[20:], page[20:])

    def test_user_overflow_limit_keeps_ocr_and_visual_protection(self):
        page = scanned_page(top=150, bottom=150)
        page[930:935, 400:430] = 56

        output, stats, mask, _ = cleanup_edge_scan_noise(
            Image.fromarray(page), side_ratios=(0.09, 0.08, 0.03, 0.04),
            use_user_limit_on_excess=True, text_rects=[(401, 63, 498, 75)], padding_px=4,
        )

        self.assertEqual(stats['directions']['top']['final_px'], 59)
        self.assertEqual(stats['directions']['bottom']['final_px'], 61)
        self.assertFalse(np.any(mask[59:939]))
        np.testing.assert_array_equal(np.asarray(output)[59:939], page[59:939])

    def test_detached_rule_does_not_turn_two_percent_boundary_into_five(self):
        page = scanned_page(top=20)
        page[146:150, 100:900] = 30

        output, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        top = stats['directions']['top']
        self.assertGreater(top['first_px'], 100)
        self.assertEqual(top['fallback_px'], 50)
        self.assertEqual(top['final_px'], 20)
        np.testing.assert_array_equal(np.asarray(output)[20:], page[20:])

    def test_ocr_conflict_shrinks_prefix_before_shifted_box_and_padding(self):
        page = scanned_page(left=120)

        output, stats, mask, _ = cleanup_edge_scan_noise(
            Image.fromarray(page), text_rects=[(32, 400, 75, 490)],
            shift_x=3, padding_px=4,
        )

        self.assertEqual(stats['directions']['left']['final_px'], 31)
        self.assertEqual(stats['directions']['left']['protection_px'], 19)
        self.assertFalse(np.any(mask[:, 31:]))
        np.testing.assert_array_equal(np.asarray(output)[:, 31:], page[:, 31:])

    def test_protection_touching_right_only_prevents_right(self):
        page = scanned_page(left=30, right=120)
        _, stats, mask, _ = cleanup_edge_scan_noise(
            Image.fromarray(page), text_rects=[(950, 400, 1000, 490)], padding_px=4,
        )
        self.assertEqual(stats['directions']['left']['final_px'], 30)
        self.assertEqual(stats['directions']['right']['final_px'], 0)
        self.assertFalse(np.any(mask[:, 30:]))

    def test_colored_background_and_unclear_all_dark_scan_are_preserved(self):
        color_page = scanned_page(top=20)
        color_page[-200:] = (44, 112, 173)
        out, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(color_page))
        self.assertEqual(stats['directions']['bottom']['final_px'], 0)
        np.testing.assert_array_equal(np.asarray(out)[-200:], color_page[-200:])

        ambiguous = np.full_like(color_page, 70)
        out, _, mask, _ = cleanup_edge_scan_noise(Image.fromarray(ambiguous))
        self.assertIsNone(mask)
        np.testing.assert_array_equal(np.asarray(out), ambiguous)

    def test_foreground_protection_works_without_ocr_and_preserves_corner(self):
        page = scanned_page(top=150, left=120)
        page[30:48, 410:460] = (96, 55, 202)
        page[0:18, 0:16] = 230

        out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 0)
        self.assertEqual(stats['directions']['left']['final_px'], 0)
        self.assertIsNone(mask)
        np.testing.assert_array_equal(np.asarray(out), page)

        page[0:18, 0:16] = 44
        out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page))
        self.assertLessEqual(stats['directions']['top']['final_px'], 27)
        self.assertGreater(stats['directions']['top']['final_px'], 0)
        self.assertFalse(np.any(mask[30:48, 410:460]))
        np.testing.assert_array_equal(np.asarray(out)[30:48, 410:460], page[30:48, 410:460])

    def test_tiny_images_do_not_divide_by_zero_or_apply_over_limit(self):
        page = np.full((3, 3, 3), 255, dtype=np.uint8)
        output, stats, mask, rectangles = cleanup_edge_scan_noise(Image.fromarray(page))
        self.assertEqual(stats['cleaned_pixels'], 0)
        self.assertIsNone(mask)
        self.assertEqual(rectangles, [])
        np.testing.assert_array_equal(np.asarray(output), page)

    def test_long_rule_with_no_ocr_stops_at_structure_before_the_fallback_cap(self):
        page = scanned_page(top=150)
        page[33:36] = 8

        output, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 30)
        self.assertFalse(np.any(mask[30:]))
        np.testing.assert_array_equal(np.asarray(output)[30:], page[30:])

    def test_faint_graphic_limits_only_the_oversized_edge_containing_it(self):
        page = scanned_page(top=150, right=30)
        page[31, 420:452] = 56
        page[46, 420:452] = 56
        page[31:47, (420, 451)] = 56
        page[np.arange(32, 46), np.arange(421, 435)] = 56

        out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 28)
        self.assertEqual(stats['directions']['right']['final_px'], 30)
        self.assertFalse(np.any(mask[28:150, :970]))
        np.testing.assert_array_equal(np.asarray(out)[31:47, 420:452], page[31:47, 420:452])

    def test_faint_chroma_mark_is_protected_even_when_minimum_channel_is_unchanged(self):
        page = scanned_page(left=120)
        page[400:415, 36:41] = (44, 44, 57)

        out, stats, mask, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['left']['final_px'], 33)
        self.assertFalse(np.any(mask[:, 33:]))
        np.testing.assert_array_equal(np.asarray(out)[400:415, 36:41], page[400:415, 36:41])

    def test_faint_rule_spanning_edge_is_not_discarded(self):
        page = scanned_page(top=150)
        page[40:43] = 56

        out, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 37)
        np.testing.assert_array_equal(np.asarray(out)[40:43], page[40:43])

    def test_faint_one_pixel_noise_does_not_prevent_safe_cleanup(self):
        page = scanned_page(top=150)
        page[10, 300] = 58
        page[24, 620] = (44, 44, 58)

        _, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 50)

    def test_faint_stroke_split_by_verification_tile_is_still_detected(self):
        page = scanned_page(top=80)
        page[62:67, 420] = 56

        out, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(page))

        self.assertEqual(stats['directions']['top']['final_px'], 59)
        np.testing.assert_array_equal(np.asarray(out)[62:67, 420], page[62:67, 420])

    def test_disabling_boundary_search_omits_detached_candidates(self):
        page = scanned_page(top=20)
        page[146:150, 100:900] = 30

        _, stats, _, _ = cleanup_edge_scan_noise(Image.fromarray(page), detect_boundary=False)

        self.assertEqual(stats['directions']['top']['first_px'], 20)
        self.assertIsNone(stats['directions']['top']['fallback_px'])
        self.assertEqual(stats['directions']['top']['final_px'], 20)


if __name__ == '__main__':
    unittest.main()
