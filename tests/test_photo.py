import tempfile
import unittest
from pathlib import Path

import cv2
import fitz
import numpy as np
from PIL import Image

from pdfscanfix_core import Settings
from pdfscanfix_photo import correct_photo
from pdfscanfix_worker import ProcessingJob, process_document


def page_sample(*, shadow=False, paper=(236, 238, 231), desk=(75, 90, 126)):
    page = np.full((500, 360, 3), paper, dtype=np.uint8)
    for y in (55, 85, 115, 145):
        cv2.putText(page, "Example letter 123", (31, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.64, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.rectangle(page, (30, 168), (332, 276), (48, 51, 50), 2)
    cv2.line(page, (30, 218), (332, 218), (48, 51, 50), 2)
    cv2.line(page, (129, 168), (129, 276), (48, 51, 50), 2)
    cv2.circle(page, (288, 402), 24, (174, 41, 62), -1)
    cv2.line(page, (51, 385), (150, 410), (51, 54, 166), 5, cv2.LINE_AA)
    if shadow:
        gain = 1 - 0.27 * np.exp(-((np.arange(360) - 102) / 67) ** 2)
        page = np.round(page * gain[None, :, None]).astype(np.uint8)
    quad = np.float32(((156, 104), (531, 150), (576, 592), (115, 561)))
    original = np.float32(((0, 0), (359, 0), (359, 499), (0, 499)))
    matrix = cv2.getPerspectiveTransform(original, quad)
    image = np.full((704, 710, 3), desk, dtype=np.uint8)
    paper_image = cv2.warpPerspective(page, matrix, (710, 704))
    page_mask = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8),
                                    matrix, (710, 704), flags=cv2.INTER_NEAREST)
    image[page_mask != 0] = paper_image[page_mask != 0]
    return image, quad, matrix


def correct(image, *, background=False, perspective=False, shadows=False):
    return correct_photo(image, remove_background=background, perspective=perspective,
                         shadows=shadows, dpi=300)


def color_count(image, *, red):
    work = image.astype(np.int16)
    main = work[:, :, 0 if red else 2]
    other = work[:, :, 2 if red else 0]
    return np.count_nonzero((main - other > 75) & (main - work[:, :, 1] > 80))


class PhotoCorrectionTests(unittest.TestCase):
    def test_disabled_options_keep_all_pixels(self):
        original, _, _ = page_sample(shadow=True)
        result = correct(original)
        self.assertIs(result.image, original)
        self.assertIsNone(result.candidate)
        self.assertFalse(result.applied)

    def test_remove_background_keeps_projected_geometry_and_colored_content(self):
        original, points, _ = page_sample(paper=(230, 236, 209))
        result = correct(original, background=True)
        self.assertTrue(result.applied, result.diagnostics)
        np.testing.assert_allclose(np.array(result.candidate) * (709, 703),
                                   points, atol=6)
        self.assertAlmostEqual(result.image.shape[0], 489, delta=14)
        self.assertAlmostEqual(result.image.shape[1], 462, delta=14)
        self.assertTrue(np.array_equal(result.image[0, 0], (255, 255, 255)))
        np.testing.assert_array_equal(result.image[250, 200], original[354, 315])
        self.assertEqual(color_count(result.image, red=True), color_count(original, red=True))
        self.assertEqual(color_count(result.image, red=False), color_count(original, red=False))

    def test_perspective_only_keeps_desk_pixels(self):
        original, _, _ = page_sample()
        result = correct(original, perspective=True)
        self.assertTrue(result.applied, result.diagnostics)
        self.assertGreater(np.count_nonzero(np.all(result.image == (75, 90, 126), axis=2)),
                           50_000)
        self.assertIsNotNone(result.applied_quad)
        self.assertEqual(result.reason, "")

    def test_background_and_perspective_rectify_the_table(self):
        original, _, _ = page_sample()
        result = correct(original, background=True, perspective=True)
        self.assertTrue(result.applied, result.diagnostics)
        self.assertLess(np.count_nonzero(np.all(result.image == (75, 90, 126), axis=2)), 200)
        rows = np.count_nonzero(np.max(result.image, axis=2) < 90, axis=1)
        self.assertGreater(np.count_nonzero(rows > 270), 2)
        self.assertGreater(color_count(result.image, red=True), 1000)
        self.assertGreater(color_count(result.image, red=False), 220)

    def test_edge_clipped_photo_is_left_intact(self):
        original, _, _ = page_sample()
        clipped = original[128:580, 127:533].copy()
        result = correct(clipped, background=True, perspective=True)
        self.assertFalse(result.applied, result.diagnostics)
        self.assertTrue(result.reason)
        self.assertIs(result.image, clipped)

    def test_low_paper_contrast_does_not_turn_an_inner_table_into_the_page(self):
        original, _, _ = page_sample(paper=(236, 238, 231), desk=(233, 236, 229))
        result = correct(original, background=True, perspective=True)
        self.assertFalse(result.applied, result.diagnostics)
        self.assertTrue(result.reason)
        self.assertIs(result.image, original)

    def test_full_bleed_scanned_page_keeps_its_frame(self):
        original = np.full((710, 500, 3), 246, np.uint8)
        cv2.rectangle(original, (49, 55), (449, 641), (38, 38, 38), 3)
        cv2.line(original, (52, 231), (446, 231), (38, 38, 38), 3)
        cv2.putText(original, "Page number 2", (350, 677), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (55, 55, 55), 2)
        result = correct(original, background=True, perspective=True)
        self.assertFalse(result.applied, result.diagnostics)
        self.assertIs(result.image, original)

    def test_shadows_only_keeps_desk_and_increases_paper_luminance(self):
        original, _, matrix = page_sample(shadow=True)
        result = correct(original, shadows=True)
        self.assertTrue(result.applied, result.diagnostics)
        self.assertEqual(result.image.shape, original.shape)
        np.testing.assert_array_equal(result.image[0:60], original[0:60])
        location = cv2.perspectiveTransform(np.float32([[[102, 321]]]), matrix)[0, 0]
        x, y = np.rint(location).astype(int)
        self.assertGreater(result.image[y, x].mean() - original[y, x].mean(), 15)
        self.assertEqual(color_count(result.image, red=True), color_count(original, red=True))
        self.assertEqual(color_count(result.image, red=False), color_count(original, red=False))

    def test_color_only_mark_outside_the_quadrilateral_prevents_trimming(self):
        desk = (30, 150, 61)
        original, _, _ = page_sample(desk=desk)
        cv2.putText(original, "42", (53, 383), cv2.FONT_HERSHEY_SIMPLEX,
                    0.68, (237, 45, 61), 2, cv2.LINE_AA)
        result = correct(original, background=True, perspective=True)
        self.assertFalse(result.applied, result.diagnostics)
        self.assertIs(result.image, original)
        self.assertIsNotNone(result.candidate)
        self.assertIsNone(result.applied_quad)
        self.assertTrue(result.review_required)

    def test_muted_shape_or_page_number_outside_the_paper_prevents_trimming(self):
        desk, ink = (172, 176, 181), (149, 153, 158)
        original, _, _ = page_sample(desk=desk)
        for mark in ("outline", "number", "diamond"):
            with self.subTest(mark=mark):
                marked = original.copy()
                if mark == "outline":
                    cv2.rectangle(marked, (34, 290), (85, 343), ink, 2, cv2.LINE_AA)
                elif mark == "number":
                    cv2.putText(marked, "42", (30, 340), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, ink, 2, cv2.LINE_AA)
                else:
                    diamond = np.int32(((33, 400), (63, 364), (87, 401), (63, 423)))
                    cv2.fillConvexPoly(marked, diamond, ink, lineType=cv2.LINE_AA)
                result = correct(marked, background=True, perspective=True)
                self.assertIs(result.image, marked)
                self.assertIsNotNone(result.candidate)
                self.assertIsNone(result.applied_quad)

    def test_smooth_light_and_mild_texture_do_not_block_a_well_supported_photo(self):
        desk = (172, 176, 181)
        original, _, _ = page_sample(desk=desk)
        y, x = np.indices(original.shape[:2])
        variation = 8 * np.sin(x / 21 + y / 28) + np.random.default_rng(91).normal(0, 1.8, x.shape)
        outside = np.all(original == desk, axis=2)
        original[outside] = np.rint(original[outside] + variation[outside, None]).astype(np.uint8)
        result = correct(original, background=True, perspective=True)
        self.assertTrue(result.applied, result.diagnostics)
        self.assertIsNotNone(result.applied_quad)

    def test_shadows_with_each_geometry_combination_keep_ink_and_change_luminance(self):
        original, _, _ = page_sample(shadow=True)
        for background, perspective in ((True, False), (False, True), (True, True)):
            with self.subTest(background=background, perspective=perspective):
                geometry = correct(original, background=background, perspective=perspective)
                together = correct(original, background=background, perspective=perspective,
                                   shadows=True)
                self.assertEqual(together.reason, "")
                self.assertEqual(together.applied_quad, geometry.applied_quad)
                self.assertEqual(together.image.shape, geometry.image.shape)
                increase = together.image.astype(np.int16) - geometry.image
                self.assertGreater(np.count_nonzero(increase[:, :, 0] > 20), 15_000)
                self.assertEqual(color_count(together.image, red=True),
                                 color_count(geometry.image, red=True))
                self.assertEqual(color_count(together.image, red=False),
                                 color_count(geometry.image, red=False))

    def test_occluded_paper_boundary_does_not_discard_a_hand_or_nearby_content(self):
        original, _, _ = page_sample()
        cv2.ellipse(original, (555, 435), (55, 100), 18, 0, 360, (174, 117, 92), -1)
        result = correct(original, background=True, perspective=True)
        self.assertFalse(result.applied, result.diagnostics)
        self.assertIs(result.image, original)

    def test_mixed_pdf_applies_photo_geometry_only_to_the_photograph(self):
        original, _, _ = page_sample()
        events = []
        with tempfile.TemporaryDirectory() as location:
            root = Path(location)
            photograph = root / "촬영 문서.png"
            source = root / "혼합 원본.pdf"
            staging = root / "완성 전.pdf"
            Image.fromarray(original).save(photograph)
            with fitz.open() as document:
                photo = document.new_page(width=360, height=355)
                photo.insert_image(photo.rect, filename=str(photograph))
                scan = document.new_page(width=360, height=355)
                scan.draw_rect(fitz.Rect(49, 55, 311, 241), width=2)
                scan.insert_text((53, 266), "Original scan page 2")
                document.save(source)
            settings = Settings(photo=True, background=True, perspective=True, shadows=False, deskew=False,
                                horizontal=False, vertical=False, edge=False, sharpen=False, output_dpi=220)
            job = ProcessingJob((str(source),), settings, str(staging))
            process_document(job, lambda *event: events.append(event))
            self.assertEqual([event[1] for event in events if event[0] == "photo_skipped"], [2])
            self.assertFalse(any(event[0] == "review" for event in events))
            photo_overlay = next(event for event in events
                                 if event[0] == "frame" and event[1] == 1 and event[5])
            self.assertIsNotNone(photo_overlay[6])
            self.assertFalse(any(event[5] for event in events
                                 if event[0] == "frame" and event[1] == 2))
            with fitz.open(staging) as document:
                self.assertEqual(len(document), 2)
                self.assertEqual(document[0].rect, fitz.Rect(0, 0, 360, 355))
                self.assertEqual(document[1].rect, fitz.Rect(0, 0, 360, 355))
                for page in document:
                    _, _, width, height, *_ = page.get_images()[0]
                    self.assertAlmostEqual(width, 1100, delta=1)
                    self.assertAlmostEqual(height, 1085, delta=1)
                photo = document[0].get_pixmap()
                image = np.frombuffer(photo.samples, np.uint8).reshape(photo.height, photo.width, 3)
                self.assertLess(np.count_nonzero(np.all(image == (75, 90, 126), axis=2)), 250)
                self.assertGreater(color_count(image, red=True), 360)
                self.assertGreater(color_count(image, red=False), 70)


if __name__ == "__main__":
    unittest.main()
