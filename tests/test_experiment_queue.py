import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).parents[1] / 'scripts/run_experiments.py'
spec = importlib.util.spec_from_file_location('experiment_queue', SCRIPT)
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class ExperimentQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.fake = self.root / 'fake_python'
        self.fake.write_text('#!' + sys.executable + '\n' + '''
import sys, pathlib, time, subprocess
folder=pathlib.Path(sys.argv[sys.argv.index('-cp')+1])
with open('order.txt','a') as f: f.write('start '+folder.name+'\\n')
time.sleep(.03)
with open('order.txt','a') as f: f.write('end '+folder.name+'\\n')
if folder.name=='orphan':
    subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'])
sys.exit(2 if folder.name=='bad' else 0)
''')
        self.fake.chmod(0o755)

    def invoke(self, names, *options):
        for name in names:
            (self.root/name).mkdir(exist_ok=True)
            (self.root/name/'config.yaml').write_text('seed: 100\n')
        listing = self.root/'experiments.txt'
        listing.write_text('# Queue\n\n'+'\n'.join(names)+'\n')
        return subprocess.run([sys.executable, str(SCRIPT), str(listing),
                               '--repo-root', str(self.root), '--python', str(self.fake),
                               '--log-dir', str(self.root/'logs'), *options],
                              capture_output=True, text=True, timeout=15)

    def test_sequential_order(self):
        result = self.invoke(['first', 'second'])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.root/'order.txt').read_text().splitlines(),
                         ['start first','end first','start second','end second'])
        records = [json.loads(s) for s in (self.root/'logs/results.jsonl').read_text().splitlines()]
        self.assertEqual([r['returncode'] for r in records], [0, 0])

    def test_stop_on_error(self):
        result = self.invoke(['bad','second'])
        self.assertEqual(result.returncode, 1)
        self.assertNotIn('second', (self.root/'order.txt').read_text())

    def test_continue_on_error(self):
        result = self.invoke(['bad','second'], '--continue-on-error')
        self.assertEqual(result.returncode, 1)
        self.assertIn('end second', (self.root/'order.txt').read_text())

    def test_dry_run(self):
        result = self.invoke(['first'], '--dry-run')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root/'order.txt').exists())
        self.assertFalse((self.root/'logs').exists())

    def test_orphan_rank_prevents_next_experiment(self):
        result = self.invoke(['orphan','second'])
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn('second', (self.root/'order.txt').read_text())

    def test_duplicate_paths_rejected(self):
        result = self.invoke(['first','first'])
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root/'order.txt').exists())
