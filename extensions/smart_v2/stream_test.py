"""Shared-candidate replay tests; no model downloads or inference required."""
import unittest

import numpy as np

from extensions.smart_v2.stream import FRAME, candidate_samples, endpoint_result, replay


class StreamTest(unittest.TestCase):
    def test_no_candidates_without_three_onset_frames(self):
        self.assertEqual(candidate_samples([0.6, 0.6] + [0.1] * 40), [])

    def test_first_candidate_and_repeat_interval(self):
        result = candidate_samples([0.5] * 3 + [0.1] * 15)
        self.assertEqual(result, [10 * FRAME, 14 * FRAME, 18 * FRAME])

    def test_speech_resets_gap_and_threshold_boundary(self):
        result = candidate_samples([0.8] * 3 + [0.1] * 6 + [0.35] + [0.1] * 7)
        self.assertEqual(result, [17 * FRAME])

    def test_candidates_do_not_depend_on_future_vad_frames(self):
        prefix = [0.8] * 3 + [0.1] * 12
        full = prefix + [0.8] * 10 + [0.1] * 20
        self.assertEqual(candidate_samples(prefix),
                         [t for t in candidate_samples(full) if t <= len(prefix) * FRAME])

    def test_same_causal_input_even_after_one_model_fires(self):
        audio = np.arange(5000, dtype=np.float32)
        sample = dict(id="test", noise="clean", end_sample=1600)
        calls = {"v2": [], "v3.2": []}
        def predictor(model):
            def predict(values):
                calls[model].append(values.copy())
                values[:] = -1
                return 0.9 if model == "v2" or len(calls[model]) == 2 else 0.2
            return predict
        logs = []
        rows, count = replay(sample, audio, [1024, 2048, 3072],
                             {model: predictor(model) for model in calls}, logs.append)
        self.assertEqual(count, 2)
        self.assertEqual([r["trigger_sample"] for r in rows], [1024, 2048])
        self.assertEqual(len(logs), 4)
        for index, timestamp in enumerate([1024, 2048]):
            for model in calls:
                np.testing.assert_array_equal(calls[model][index], audio[:timestamp])
            pair = logs[index * 2:index * 2 + 2]
            self.assertEqual(pair[0]["input_sha256"], pair[1]["input_sha256"])
        np.testing.assert_array_equal(audio, np.arange(5000, dtype=np.float32))
        self.assertFalse(next(r for r in logs if r["model"] == "v2" and r["candidate_sample"] == 2048)
                         ["before_first_endpoint"])

    def test_exact_half_does_not_trigger_and_no_candidates_is_miss(self):
        sample = dict(id="test", noise="clean", end_sample=1000)
        predictors = {name: lambda _: 0.5 for name in ("v2", "v3.2")}
        for candidates in ([], [512, 1024]):
            rows, count = replay(sample, np.zeros(2048, dtype=np.float32), candidates,
                                 predictors, lambda _: None)
            self.assertEqual(count, len(candidates))
            self.assertTrue(all(r["outcome"] == "miss" for r in rows))

    def test_end_boundaries(self):
        sample = dict(id="test", noise="clean", end_sample=10000)
        for trigger, outcome in [(8975, "early"), (8976, "on_time"),
                                 (42000, "on_time"), (42001, "miss"), (None, "miss")]:
            with self.subTest(trigger=trigger):
                self.assertEqual(endpoint_result(sample, "v2", trigger)["outcome"], outcome)

    def test_invalid_score_fails(self):
        sample = dict(id="test", noise="clean", end_sample=1000)
        with self.assertRaises(ValueError):
            replay(sample, np.zeros(2048, dtype=np.float32), [512],
                   {"v2": lambda _: float("nan"), "v3.2": lambda _: 0.9}, lambda _: None)

    def test_matches_original_bench_first_trigger_schedule(self):
        rng = np.random.default_rng(21752)
        for _ in range(100):
            probabilities = rng.choice([0.1, 0.34, 0.35, 0.49, 0.5, 0.9], size=1000)
            expected = []
            cons = gap = 0
            seen = False
            for i, probability in enumerate(probabilities, 1):
                cons = cons + 1 if probability >= 0.5 else 0
                if not seen and cons >= 3:
                    seen = True
                if not seen:
                    continue
                if probability >= 0.35:
                    gap = 0
                else:
                    gap += 1
                if gap >= 7 and (gap - 7) % 4 == 0:
                    expected.append(i * FRAME)
            self.assertEqual(candidate_samples(probabilities), expected)

    def test_last_partial_frame_never_exposes_future_samples(self):
        sample = dict(id="test", noise="clean", end_sample=1000)
        logs = []
        rows, _ = replay(sample, np.zeros(1025, dtype=np.float32), [1536],
                         {name: lambda _: 0.9 for name in ("v2", "v3.2")}, logs.append)
        self.assertTrue(all(row["input_samples"] == 1025 for row in logs))
        self.assertTrue(all(row["trigger_sample"] == 1536 for row in rows))


if __name__ == "__main__":
    unittest.main()
