"""Configuration checks that do not require torch or the training datasets."""
import unittest
from pathlib import Path
import yaml

class CrossConfigTest(unittest.TestCase):
    def test_all_cross_experiments_have_weight_scheduler(self):
        root = Path(__file__).parents[1] / 'data/experiments/final'
        found = 0
        for path in root.rglob('*.yaml'):
            cfg = yaml.safe_load(path.read_text())
            model = cfg.get('model', {})
            if model.get('cross_mean_teacher') is None:
                continue
            found += 1
            with self.subTest(path=str(path)):
                scheduler = model.get('weight_scheduler')
                self.assertIsNotNone(scheduler)
                if scheduler is not None:
                    self.assertGreater(scheduler['ramp_up_steps'], 0)
                    self.assertEqual(scheduler['max_steps'], cfg['trainer']['max_steps'])
        self.assertGreater(found, 0)

if __name__ == '__main__':
    unittest.main()
