from copy import deepcopy
from pathlib import Path
import unittest
import yaml

ROOT = Path(__file__).parents[1]
FAIR = ROOT / 'data/experiments/final/fair'


def load(name):
    return yaml.safe_load((FAIR / name / 'config.yaml').read_text())


def comparison_config(config):
    cfg = deepcopy(config)
    cfg['exp_dir'] = cfg['model']['exp_dir'] = '<experiment>'
    cfg['submit']['exp_name'] = '<experiment>'
    cfg['trainer']['logger']['save_dir'] = '<logs>'
    for callback in cfg['trainer']['callbacks']:
        if 'dirpath' in callback:
            callback['dirpath'] = '<checkpoints>'
    cfg['model']['cross_mean_teacher'] = None
    return cfg


class FourTaskCrossConfigsTest(unittest.TestCase):
    def test_only_cross_changes_within_each_pair(self):
        for name, last_task in [('gender_age_cmd_asc.c4l', 'asc'),
                                ('gender_age_cmd_sed.c4l.1_head', 'sed')]:
            with self.subTest(name=name):
                baseline, cross = load(name), load(name + '.cross')
                self.assertEqual(comparison_config(baseline), comparison_config(cross))
                self.assertIsNone(baseline['model']['cross_mean_teacher'])
                self.assertEqual(cross['model']['cross_mean_teacher'], {'max_weight': .5})
                for cfg in [baseline, cross]:
                    model = cfg['model']
                    self.assertEqual(model['task_mix']['probs'], [.25]*4)
                    self.assertEqual(len(model['net']['task_specific']['modules']), 4)
                    self.assertTrue(model['distributed_data'])
                    self.assertEqual(cfg['trainer']['devices'], 8)
                    self.assertEqual(cfg['trainer']['precision'], 32)
                    self.assertEqual(cfg['trainer']['max_steps'], 100000)
                    self.assertIsNotNone(model['weight_scheduler'])
                    for split in ['train_dl', 'val_dl']:
                        datasets = model[split]['dataset']['datasets']
                        self.assertEqual(len(datasets), 4)
                        for ds, task in zip(datasets, ['gender', 'age', 'cmd', last_task]):
                            self.assertIn(task, ds['name'].lower())
                    self.assertEqual(model['train_dl']['batch_sampler']['batch_sizes'], [5]*4)
                    self.assertEqual(model['net']['common']['normalization'], 'layer')
                    self.assertIsNone(model['net_ckpt_path'])

    def test_list_contains_exactly_new_four_runs(self):
        paths = (ROOT / 'scripts/experiments_cross_4tasks.txt').read_text().splitlines()
        self.assertEqual(len(paths), 4)
        main = (ROOT / 'scripts/experiments_8gpu.txt').read_text().splitlines()
        for path in paths:
            self.assertEqual(main.count(path), 1)
