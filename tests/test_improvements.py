"""Regression and acceptance tests for doc_preproc P0/P1/P2 improvements."""

from __future__ import annotations

import math
import time
import unittest
from unittest.mock import patch

from doc_preproc import (
    AffineTransform2D,
    GrayImage,
    PreprocessConfig,
    apply_crop_plan,
    compute_blur_score,
    compute_contrast_score,
    compute_crop_plan,
    compute_illumination_unevenness,
    deskew_image,
    diagnose,
    estimate_char_height_px,
    estimate_skew_angle,
    normalize_illumination,
    preprocess,
    stretch_contrast,
)
try:
    from test_preproc import _DummyArray, _make_clean_text_image, _rotate_image
except ImportError:
    from tests.test_preproc import _DummyArray, _make_clean_text_image, _rotate_image


class TestDocPreprocImprovements(unittest.TestCase):
    def test_crop_plan_edge_bbox_no_white_stripes_and_zero_padding(self) -> None:
        dark = GrayImage.filled(10, 10, value=20.0)
        plan = compute_crop_plan(
            bbox=(5.0, 5.0, 10.0, 10.0),
            image_size=(dark.width, dark.height),
            estimated_char_height_px=7.0,
            target_char_height_px=28.0,
            padding_ratio=0.0,
            min_padding_px=0.0,
        )
        self.assertEqual(plan.bbox, (5.0, 5.0, 10.0, 10.0))
        self.assertAlmostEqual(plan.scale_factor, 4.0, places=6)
        self.assertEqual(plan.output_size, (20, 20))

        cropped = apply_crop_plan(dark, plan, fill_value=255.0)
        self.assertEqual((cropped.width, cropped.height), (20, 20))
        for y in range(cropped.height):
            for x in range(cropped.width):
                self.assertAlmostEqual(
                    cropped.at(x, y),
                    20.0,
                    places=6,
                    msg=f"Unexpected border artifact at ({x}, {y}): {cropped.at(x, y)}",
                )

        # Explicit min_padding_px is honored when provided.
        padded_plan = compute_crop_plan(
            bbox=(4.0, 4.0, 6.0, 6.0),
            image_size=(10, 10),
            estimated_char_height_px=14.0,
            padding_ratio=0.0,
            min_padding_px=2.0,
        )
        self.assertEqual(padded_plan.bbox, (2.0, 2.0, 8.0, 8.0))

    def test_skewed_low_contrast_does_not_darken_paper(self) -> None:
        base = _make_clean_text_image(width=180, height=130, bg=180.0, ink=145.0)
        skewed, _ = _rotate_image(base, 5.0, fill=180.0)

        result = preprocess(skewed, profile="receipt")
        self.assertFalse(result.is_noop)
        self.assertEqual(
            result.applied_transforms,
            ("contrast_normalization", "deskew"),
        )
        # Paper background must stay bright (~250) rather than degrading to ~86.4.
        all_vals = sorted(v for row in result.image.pixels for v in row)
        paper_p85 = all_vals[int(0.85 * (len(all_vals) - 1))]
        self.assertGreater(paper_p85, 240.0)
        self.assertLess(all_vals[0], 40.0)

    def test_tall_skewed_receipt_expands_without_clipping_and_updates_char_height(self) -> None:
        tall = _make_clean_text_image(
            width=100,
            height=400,
            bg=248.0,
            ink=20.0,
            line_height=8,
            line_spacing=20,
        )
        # Rotate onto a larger canvas first so source text isn't pre-clipped, then crop center 100x400?
        # Even simpler: keep margins inside 100x400 or check corner preservation on 100x400.
        skewed, _ = _rotate_image(tall, 6.0, fill=248.0)

        pre_report = diagnose(skewed)
        result = preprocess(skewed, profile="receipt")

        self.assertFalse(result.is_noop)
        self.assertIn("deskew", result.applied_transforms)
        self.assertGreater(result.image.width, skewed.width)
        self.assertGreater(result.image.height, skewed.height)

        # Every original corner must land inside the expanded output bounds.
        for cx, cy in [
            (0.0, 0.0),
            (float(skewed.width - 1), 0.0),
            (0.0, float(skewed.height - 1)),
            (float(skewed.width - 1), float(skewed.height - 1)),
        ]:
            fx, fy = result.transform.forward(cx, cy)
            self.assertGreaterEqual(fx, -1e-6)
            self.assertGreaterEqual(fy, -1e-6)
            self.assertLessEqual(fx, float(result.image.width - 1) + 1e-6)
            self.assertLessEqual(fy, float(result.image.height - 1) + 1e-6)

        # Post-deskew estimated_char_height_px must recover near 8px (not skewed 50+ px).
        self.assertIsNotNone(result.post_report)
        self.assertLess(result.report.estimated_char_height_px, 14.0)
        self.assertGreater(result.report.estimated_char_height_px, 4.0)
        self.assertEqual(
            result.report.estimated_char_height_px,
            result.post_report.estimated_char_height_px,
        )

        # Chaining directly to compute_crop_plan produces a sensible positive scale (> 1.5).
        plan = compute_crop_plan(
            bbox=(10.0, 50.0, 90.0, 120.0),
            image_size=(result.image.width, result.image.height),
            estimated_char_height_px=result.report.estimated_char_height_px,
            target_char_height_px=28.0,
        )
        self.assertGreater(plan.scale_factor, 1.5)
        self.assertLessEqual(plan.scale_factor, 4.0)
        # Avoid unused variable lint
        self.assertIsNotNone(pre_report)

    def test_sparse_crisp_text_not_flagged_as_blown_highlights(self) -> None:
        # ~2.4% crisp dark ink on bright white 255 background
        w, h = 200, 200
        rows = [[255.0 for _ in range(w)] for _ in range(h)]
        # Place ~960 ink pixels (2.4% of 40,000)
        for y in range(20, 44):
            for x in range(20, 60):
                rows[y][x] = 20.0
        sparse = GrayImage(rows)

        rep = diagnose(sparse)
        self.assertNotIn("blown_highlights", rep.unreadable_reasons)
        self.assertFalse(rep.unreadable_flag)

        # Genuinely washed-out bright image still triggers blown_highlights.
        washed = GrayImage([[255.0 if (x + y) % 5 else 242.0 for x in range(64)] for y in range(64)])
        rep_washed = diagnose(washed)
        self.assertIn("blown_highlights", rep_washed.unreadable_reasons)

    def test_sparse_low_contrast_noise_not_amplified(self) -> None:
        # Background with +/- 2.0 noise (span ~ 4.0 < min_span=10.0)
        noisy_paper = GrayImage(
            [[200.0 + ((x + y) % 5 - 2) for x in range(80)] for y in range(80)]
        )
        stretched = stretch_contrast(noisy_paper)
        self.assertEqual(stretched, noisy_paper)

        res = preprocess(noisy_paper, profile="invoice")
        self.assertTrue(res.is_noop)
        self.assertEqual(res.applied_transforms, ())

    def test_shadowed_skewed_image_estimates_positive_skew(self) -> None:
        base = _make_clean_text_image(width=200, height=160, bg=245.0, ink=30.0)
        skewed, _ = _rotate_image(base, 5.0, fill=245.0)

        # Apply a steep diagonal shadow across the skewed image.
        shadowed_rows = []
        for y in range(skewed.height):
            row = []
            for x in range(skewed.width):
                shade = 0.30 + 0.70 * (0.5 * x / (skewed.width - 1) + 0.5 * y / (skewed.height - 1))
                row.append(skewed.pixels[y][x] * shade)
            shadowed_rows.append(row)
        shadowed = GrayImage(shadowed_rows)

        angle = estimate_skew_angle(shadowed)
        self.assertAlmostEqual(angle, 5.0, delta=0.8)

    def test_api_consistency_duck_typing_validation_and_small_image_noop(self) -> None:
        arr = _DummyArray([[10, 20, 30, 40], [50, 60, 70, 80], [90, 100, 110, 120], [130, 140, 150, 160]], (4, 4))
        self.assertEqual(deskew_image(arr, 0.0, expand=False)[0].width, 4)
        self.assertEqual(normalize_illumination(arr).width, 4)
        self.assertEqual(stretch_contrast(arr).width, 4)
        self.assertIsInstance(compute_blur_score(arr), float)
        self.assertIsInstance(compute_contrast_score(arr), float)
        self.assertIsInstance(compute_illumination_unevenness(arr), float)
        self.assertIsInstance(estimate_skew_angle(arr), float)
        self.assertIsInstance(estimate_char_height_px(arr), float)

        # <4x4 image where illumination unevenness > threshold should stay is_noop=True.
        tiny = GrayImage([[10.0, 240.0, 10.0], [240.0, 10.0, 240.0], [10.0, 240.0, 10.0]])
        res_tiny = preprocess(tiny, config=PreprocessConfig(contrast_threshold=1.0))
        self.assertTrue(res_tiny.is_noop)
        self.assertEqual(res_tiny.applied_transforms, ())

        # Invalid profile must not be silently swallowed even when config is passed.
        with self.assertRaises(ValueError):
            preprocess(arr, profile="nonexistent", config=PreprocessConfig())

        # Reject str / bytes / NaN / inf with ValueError across models, geometry, and crop plan.
        for bad_img in ("not an image", b"bytes", [["1", "2"]], [[float("nan"), 0.0]], [[float("inf"), 0.0]]):
            with self.assertRaises(ValueError):
                GrayImage.from_any(bad_img)

        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                AffineTransform2D.translation(bad_num, 0.0)
            with self.assertRaises(ValueError):
                AffineTransform2D.rotation(bad_num)
            with self.assertRaises(ValueError):
                AffineTransform2D.scale(bad_num)
            with self.assertRaises(ValueError):
                compute_crop_plan((0.0, 0.0, 5.0, 5.0), (10, 10), bad_num)
            with self.assertRaises(ValueError):
                deskew_image(arr, bad_num)

    def test_pure_python_and_fast_backend_equivalence_and_500x1000_perf(self) -> None:
        img = _make_clean_text_image(width=500, height=1000, bg=230.0, ink=120.0)

        t0 = time.perf_counter()
        res_fast = preprocess(img, profile="receipt")
        elapsed_fast = time.perf_counter() - t0

        with patch("doc_preproc._fast._np", None), patch("doc_preproc.diagnose.numpy_blur_score", return_value=None):
            t1 = time.perf_counter()
            res_pure = preprocess(img, profile="receipt")
            elapsed_pure = time.perf_counter() - t1

        self.assertEqual(res_fast.applied_transforms, res_pure.applied_transforms)
        self.assertAlmostEqual(res_fast.report.blur_score, res_pure.report.blur_score, delta=1e-4)
        self.assertAlmostEqual(res_fast.report.contrast_score, res_pure.report.contrast_score, delta=1e-4)
        self.assertLess(elapsed_fast, 5.0)
        self.assertLess(elapsed_pure, 5.0)

    def test_optional_numpy_and_pil_fast_conversion(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed")

        rgb = np.full((12, 16, 3), 200, dtype=np.uint8)
        rgb[2:6, 2:10] = [100, 100, 100]
        g = GrayImage.from_any(rgb)
        self.assertEqual((g.width, g.height), (16, 12))
        self.assertAlmostEqual(g.at(3, 3), 100.0, places=5)

        bad_nan = np.array([[1.0, float("nan")], [2.0, 3.0]], dtype=np.float64)
        with self.assertRaises(ValueError):
            GrayImage.from_any(bad_nan)

        try:
            from PIL import Image
        except ImportError:
            return

        pil_img = Image.new("RGB", (16, 12), color=(150, 150, 150))
        g_pil = GrayImage.from_any(pil_img)
        self.assertEqual((g_pil.width, g_pil.height), (16, 12))
        self.assertAlmostEqual(g_pil.at(0, 0), 150.0, places=5)


if __name__ == "__main__":
    unittest.main()
