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
                (root / group / "long.wav").touch()
                for index in range(12):
                    (root / group / f"{index}.wav").touch()
            selected = sample_speakers(root, 42)
            self.assertEqual(selected, sample_speakers(root, 42))
        pairs = list(pair_speakers(selected))
        all_paths = set(selected["men"] + selected["women"])
        self.assertEqual(len(all_paths), 20)
        self.assertFalse(any(path.name == "long.wav" for path in all_paths))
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
        reference, split, clean_target, stems, test_start = prepare_pair_set(target, others)
        self.assertEqual(split, SR)
        self.assertEqual(test_start, split)
        self.assertEqual(len(reference), 3 * SR)
        np.testing.assert_array_equal(reference[:split], target[:split])
        np.testing.assert_array_equal(reference[split:], 0)
        self.assertEqual(len(clean_target), SR // 2)
        self.assertEqual(len(clean_target) % VOX_CHUNK, 0)
        self.assertTrue(np.all(clean_target < 0))
        for stem in (clean_target, *stems):
            self.assertEqual(stem.shape, clean_target.shape)
            self.assertAlmostEqual(power(stem), .035 ** 2, places=7)

    def test_long_targets_pair_with_every_short_recording(self):
        targets = {group: Path(group) / "long.wav" for group in GROUPS}
        selected = {group: [Path(group) / "1.wav"] for group in GROUPS}
        for target, others in pair_speakers(selected, targets):
            self.assertEqual(target, targets[target.parent.name])
            self.assertCountEqual(others, [path for paths in selected.values() for path in paths])

    def test_long_target_uses_full_reference_and_loudest_holdout(self):
        target = np.repeat(np.array([.1, .1, .1, .05, -.2], dtype=np.float32), SR)
        other = np.repeat(np.array([.01, .2], dtype=np.float32), SR)
        reference, split, clean_target, stems, test_start = prepare_pair_set(
            target, [other, other[:SR]], long_target=True)
        self.assertEqual(split, 3 * SR)
        self.assertEqual(test_start, 4 * SR)
        np.testing.assert_array_equal(reference, target[:split])
        np.testing.assert_allclose(clean_target, -.035)
        for stem in stems:
            np.testing.assert_allclose(stem, .035)
