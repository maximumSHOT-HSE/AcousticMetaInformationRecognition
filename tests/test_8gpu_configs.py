"""Validate the explicitly selected restart configs, without GPU dependencies."""
from pathlib import Path
import unittest
import yaml

ROOT = Path(__file__).parents[1] / 'data/experiments/final'
SELECTED = [
    'sed_asc', 'gender_age_cmd_asc', 'gender_age_cmd_asc_sed',
    'gender_age_cmd_asc_sed.8_heads', 'sed_asc.8_head',
    'cross/gender_age_cmd_asc', 'cross/gender_age_cmd_asc_sed',
    'cross/gender_age_cmd_asc_sed.8_heads', 'cross/sed_asc', 'cross/sed_asc.8_head',
] + ['fair/' + name for name in [
    'gender_age_cmd_asc_sed.c1l.1_head', 'gender_age_cmd_asc_sed.c2l.1_head',
    'gender_age_cmd_asc_sed.c3l.1_head',
    'gender_age_cmd_asc_sed.c4l.1_head.cross.prune_53',
    'gender_age_cmd_asc_sed.c4l.1_head.cross',
    'gender_age_cmd_asc_sed.c4l.1_head.prune_53', 'gender_age_cmd_asc_sed.c4l.1_head',
    'gender_age_cmd_asc_sed.c4l.8_head.cross.prune_53',
    'gender_age_cmd_asc_sed.c4l.8_head.cross',
    'gender_age_cmd_asc_sed.c4l.8_head.prune_53', 'gender_age_cmd_asc_sed.c4l.8_head',
    'sed_asc.c4l.1_head.cross', 'sed_asc.c4l.1_head',
    'sed_asc.c4l.8_head.cross', 'sed_asc.c4l.8_head',
]]

class RestartConfigsTest(unittest.TestCase):
    def test_all_selected_entrypoints(self):
        self.assertEqual(len(SELECTED), 25)
        count = 0
        for name in SELECTED:
            self.assertTrue((ROOT / name / 'config.yaml').exists())
            for path in (ROOT / name).glob('*.yaml'):
                if path.name == 'pruning_source.yaml':
                    continue
                count += 1
                with self.subTest(path=str(path)):
                    cfg = yaml.safe_load(path.read_text())
                    trainer, model = cfg['trainer'], cfg['model']
                    self.assertEqual(trainer['devices'], 8)
                    self.assertNotIn('gpus', trainer)
                    self.assertEqual(trainer['accelerator'], 'gpu')
                    self.assertEqual(trainer['accumulate_grad_batches'], 1)
                    self.assertEqual(trainer['val_check_interval'], 750)
                    self.assertFalse(trainer['replace_sampler_ddp'])
                    self.assertTrue(trainer['strategy']['find_unused_parameters'])
                    self.assertTrue(model['distributed_data'])
                    n = len(model['train_dl']['dataset']['datasets'])
                    self.assertEqual(model['train_dl']['batch_sampler']['batch_sizes'], [5]*n)
                    self.assertEqual(len(model['net']['task_specific']['modules']), n)
                    if model.get('cross_mean_teacher') is not None:
                        self.assertIsNotNone(model.get('weight_scheduler'))
        self.assertEqual(count, 30)
