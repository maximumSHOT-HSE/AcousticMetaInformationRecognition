import unittest
from unittest.mock import patch
from src.trainers.cross_pairs import sample_cross_targets


class CrossPairsTest(unittest.TestCase):
    def test_original_behavior(self):
        self.assertEqual(sample_cross_targets(range(5), 2), ([0, 1, 3, 4], 1.0))

    def test_exact_expectation_of_sampled_sum(self):
        losses = {1: 0.1, 2: 0.3, 3: 0.9, 4: 1.2}
        estimates = []
        for target in losses:
            with patch('src.trainers.cross_pairs.random.sample', return_value=[target]):
                targets, weight = sample_cross_targets(range(5), 0, 1)
                estimates.append(sum(losses[t] for t in targets) * weight)
        self.assertAlmostEqual(sum(estimates) / len(estimates), sum(losses.values()))

    def test_count_and_exclusion(self):
        for _ in range(20):
            targets, weight = sample_cross_targets(range(5), 2, 1)
            self.assertEqual(len(targets), 1)
            self.assertNotIn(2, targets)
            self.assertEqual(weight, 4)
        self.assertEqual(sample_cross_targets(range(5), 2, 10)[1], 1)

    def test_invalid_count(self):
        for count in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                sample_cross_targets(range(5), 0, count)
