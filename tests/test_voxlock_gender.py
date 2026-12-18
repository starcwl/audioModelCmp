from pathlib import Path
import tempfile
import unittest

import numpy as np

from extensions.speaker.eval_speaker import SR, VOX_CHUNK, power
from extensions.speaker.eval_voxlock_gender import GROUPS, pair_speakers, prepare_pair_set, sample_speakers


class VoxLockGenderTest(unittest.TestCase):
    def test_sampling_and_pairing_cover_each_target_and_interferer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for group in GROUPS:
                (root / group).mkdir()
                for index in range(12):
                    (root / group / f"{index}.wav").touch()
            selected = sample_speakers(root, 42)
            self.assertEqual(selected, sample_speakers(root, 42))
        pairs = list(pair_speakers(selected))
        all_paths = set(selected["men"] + selected["women"])
        self.assertEqual(len(all_paths), 20)
        for paths in ([target for target, _ in pairs],
                      [same for _, (same, _) in pairs],
                      [mixed for _, (_, mixed) in pairs]):
            self.assertCountEqual(paths, all_paths)
        for target, (same, mixed) in pairs:
            self.assertNotEqual(target, same)
            self.assertEqual(target.parent, same.parent)
            self.assertNotEqual(target.parent, mixed.parent)

    def test_enrollment_and_shared_target_use_disjoint_samples(self):
        target = np.repeat(np.array([.1, -.2], dtype=np.float32), SR)
        others = [np.full(length, .2, dtype=np.float32) for length in (SR, SR // 2 + 1)]
        reference, split, clean_target, stems = prepare_pair_set(target, others)
        self.assertEqual(split, SR)
        self.assertEqual(len(reference), 3 * SR)
        np.testing.assert_array_equal(reference[:split], target[:split])
        np.testing.assert_array_equal(reference[split:], 0)
        self.assertEqual(len(clean_target), SR // 2)
        self.assertEqual(len(clean_target) % VOX_CHUNK, 0)
        self.assertTrue(np.all(clean_target < 0))
        for stem in (clean_target, *stems):
            self.assertEqual(stem.shape, clean_target.shape)
            self.assertAlmostEqual(power(stem), .035 ** 2, places=7)
