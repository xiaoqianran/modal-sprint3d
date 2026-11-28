"""CPU regressions for empty inferred foreground recovery."""
import unittest
from PIL import Image
from sprint3d.pipeline import preprocess_image


class EmptyBox:
    size = 0


class EmptyMask:
    def preprocess_image(self, image):
        bbox = EmptyBox()
        raise ValueError("zero-size array to reduction operation minimum which has no identity")


class PreprocessTests(unittest.TestCase):
    def test_opaque_landscape_preserves_pixels_and_aspect(self):
        source = Image.new("RGB", (100, 50), (20, 40, 60))
        result = preprocess_image(EmptyMask(), source)
        self.assertEqual(result.size, (110, 110))
        self.assertEqual(result.crop((5, 30, 105, 80)).tobytes(), source.tobytes())
        self.assertEqual(result.info["sprint3d_preprocess"], "empty_mask_full_frame")

    def test_transparent_input_is_not_invented(self):
        with self.assertRaisesRegex(ValueError, "explicit alpha mask"):
            preprocess_image(EmptyMask(), Image.new("RGBA", (100, 50)))

    def test_valid_preprocess_returns_original_result(self):
        class Valid:
            def preprocess_image(self, source):
                return source
        source = Image.new("RGB", (20, 10))
        self.assertIs(preprocess_image(Valid(), source), source)

    def test_unrelated_value_error_propagates(self):
        class Bad:
            def preprocess_image(self, source):
                raise ValueError("zero-size array to reduction operation minimum which has no identity")
        with self.assertRaisesRegex(ValueError, "zero-size array"):
            preprocess_image(Bad(), Image.new("RGB", (20, 10)))

    def test_preserve_bypasses_model_and_keeps_frame(self):
        source = Image.new("RGB", (100, 50), (20, 40, 60))
        result = preprocess_image(None, source, "preserve")
        self.assertEqual(result.crop((5, 30, 105, 80)).tobytes(), source.tobytes())
        self.assertEqual(result.info["sprint3d_preprocess"], "preserve_full_frame")

    def test_preserve_composites_explicit_alpha(self):
        source = Image.new("RGBA", (10, 10), (200, 100, 50, 0))
        result = preprocess_image(None, source, "preserve")
        self.assertEqual(result.getextrema(), ((0, 0), (0, 0), (0, 0)))

    def test_unknown_mode_fails(self):
        with self.assertRaisesRegex(ValueError, "background_mode"):
            preprocess_image(None, Image.new("RGB", (10, 10)), "wrong")
