import unittest

import cv2
import numpy as np

from pdfscanfix_photo import correct_photo


def photograph(paper=(238, 239, 235), shadows=True):
    image = np.full((660, 540, 3), (76, 91, 110), np.uint8)
    page = np.full((566, 420, 3), paper, np.float32)
    if shadows:
        y, x = np.indices(page.shape[:2])
        shade = 0.21 * np.exp(-((x - 132 - y * 0.045) / 94) ** 2)
        page *= 1 - shade[:, :, None]
    image[43:609, 59:479] = np.rint(page).astype(np.uint8)
    return image


def remove_shadows(original):
    return correct_photo(original, remove_background=False, perspective=False, shadows=True, dpi=300)


class PhotoLightingTests(unittest.TestCase):
    def test_neutral_paper_shadow_normalizes_to_bright_white_within_paper(self):
        original = photograph()
        corrected = remove_shadows(original)
        self.assertTrue(corrected.applied, corrected.diagnostics)
        self.assertIsNotNone(corrected.candidate)
        before = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY)[85:579, 94:447]
        after = cv2.cvtColor(corrected.image, cv2.COLOR_RGB2GRAY)[85:579, 94:447]
        self.assertLess(np.percentile(before, 10), 201)
        self.assertGreaterEqual(np.percentile(after, 10), 244)
        self.assertLessEqual(np.percentile(after, 90) - np.percentile(after, 10), 6)
        desk = np.all(original == (76, 91, 110), axis=2)
        np.testing.assert_array_equal(corrected.image[desk], original[desk])

    def test_brightening_preserves_pastel_cell_saturated_ink_and_black_type(self):
        original = photograph()
        original[180:218, 131:187] = (215, 193, 209)
        original[219:252, 131:187] = (192, 197, 204)
        original[259:272, 134:193] = (173, 45, 52)
        original[330:343, 142:219] = (46, 51, 172)
        original[390:402, 151:230] = (31, 31, 31)
        corrected = remove_shadows(original)
        self.assertTrue(corrected.applied, corrected.diagnostics)
        for region in (np.s_[182:216, 133:185], np.s_[221:250, 133:185], np.s_[259:272, 134:193],
                       np.s_[330:343, 142:219], np.s_[390:402, 151:230]):
            np.testing.assert_array_equal(corrected.image[region], original[region])
        self.assertGreaterEqual(int(corrected.image[450, 173, 1]), 242)

    def test_neutral_whitening_is_not_applied_to_colored_paper_or_an_unverified_frame(self):
        original = photograph(paper=(232, 221, 169), shadows=False)
        tinted = remove_shadows(original)
        self.assertIs(tinted.image, original)
        self.assertIsNotNone(tinted.candidate)
        uniform = np.full((580, 450, 3), 215, np.uint8)
        without_outline = remove_shadows(uniform)
        self.assertIsNone(without_outline.candidate)
        self.assertIs(without_outline.image, uniform)


if __name__ == "__main__":
    unittest.main()
