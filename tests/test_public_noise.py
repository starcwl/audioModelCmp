import unittest

import numpy as np

from public_noise import add_colored_noise


class PublicNoiseTest(unittest.TestCase):
    def test_stable_pairing_without_input_mutation(self):
        source = np.sin(np.linspace(0, 60, 16000)).astype(np.float32) * 0.2
        before = source.copy()
        first, digest = add_colored_noise(source, 'sample-1')
        again, again_digest = add_colored_noise(source, 'sample-1')
        other, other_digest = add_colored_noise(source, 'sample-2')
        np.testing.assert_array_equal(source, before)
        np.testing.assert_array_equal(first, again)
        self.assertEqual(digest, again_digest)
        self.assertNotEqual(digest, other_digest)
        self.assertFalse(np.array_equal(first, other))

    def test_snr_and_peak(self):
        source = np.sin(np.linspace(0, 60, 16000)).astype(np.float32) * 0.2
        mixed, _ = add_colored_noise(source, 'sample-1')
        ratio = np.mean(source.astype(np.float64) ** 2) / np.mean((mixed - source).astype(np.float64) ** 2)
        self.assertAlmostEqual(10 * np.log10(ratio), 5.0, places=3)
        self.assertLessEqual(np.max(np.abs(mixed)), 0.99)

    def test_silent_audio_rejected(self):
        with self.assertRaises(ValueError):
            add_colored_noise(np.zeros(100, np.float32), 'silent')


if __name__ == '__main__':
    unittest.main()
