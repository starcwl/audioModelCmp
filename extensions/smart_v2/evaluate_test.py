"""Offline checks for version-specific preprocessing and score handling."""
import unittest

import numpy as np
from transformers import Wav2Vec2FeatureExtractor

from extensions.smart_v2.evaluate import predict_row, preprocess, validate_remaining


class EvaluateTest(unittest.TestCase):
    def test_remaining_rejects_overlap_duplicate_and_imbalance(self):
        samples = [dict(id=f"{label}-{index}", expected=label)
                   for label in ("complete", "incomplete") for index in range(102)]
        baseline = [dict(id="baseline", expected="complete")]
        validate_remaining(samples, baseline)
        for invalid in ([baseline[0], *samples[1:]],
                        [samples[1], *samples[1:]],
                        [dict(samples[0], expected="incomplete"), *samples[1:]],
                        samples[:-1]):
            with self.assertRaises(ValueError):
                validate_remaining(invalid, baseline)

    def test_v2_right_padding_mask_and_normalization(self):
        extractor = Wav2Vec2FeatureExtractor(do_normalize=True, padding_side="right")
        audio = np.linspace(-0.2, 0.2, 16000, dtype=np.float32)
        before = audio.copy()
        inputs = preprocess(extractor, audio)
        self.assertEqual(tuple(inputs.input_values.shape), (1, 256000))
        self.assertEqual(inputs.attention_mask[0, :16000].sum().item(), 16000)
        self.assertEqual(inputs.attention_mask[0, 16000:].sum().item(), 0)
        self.assertEqual(inputs.input_values[0, 16000:].abs().sum().item(), 0)
        self.assertAlmostEqual(inputs.input_values[0, :16000].mean().item(), 0, places=5)
        np.testing.assert_array_equal(audio, before)

    def test_v2_truncates_end_not_beginning(self):
        extractor = Wav2Vec2FeatureExtractor(do_normalize=False)
        audio = np.arange(256010, dtype=np.float32)
        inputs = preprocess(extractor, audio)
        np.testing.assert_array_equal(inputs.input_values[0].numpy(), audio[:256000])

    def test_threshold_pairing_and_copy(self):
        audio = np.ones(800, dtype=np.float32)
        sample = dict(id="example", expected="incomplete")
        def predictor(values):
            values[:] = 0
            return 0.5
        first = predict_row(predictor, audio, sample, "clean", "v2")
        second = predict_row(lambda _: 0.51, audio, sample, "clean", "v3.2")
        self.assertEqual(first["prediction"], "incomplete")
        self.assertEqual(second["prediction"], "complete")
        self.assertEqual(first["input_sha256"], second["input_sha256"])
        np.testing.assert_array_equal(audio, np.ones(800, dtype=np.float32))

    def test_invalid_scores_fail_closed(self):
        for score in (float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(score=score), self.assertRaises(ValueError):
                predict_row(lambda _: score, np.ones(800, dtype=np.float32),
                            dict(id="example", expected="complete"), "clean", "v2")


if __name__ == "__main__":
    unittest.main()
