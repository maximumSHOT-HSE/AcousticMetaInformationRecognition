import importlib.util
from pathlib import Path
import struct
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('summary', Path(__file__).parents[1] / 'scripts/summarize_experiments.py')
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def varint(number):
    result = bytearray()
    while number >= 128:
        result.append((number & 127) | 128)
        number >>= 7
    result.append(number)
    return bytes(result)


def message(field, payload):
    return varint(field*8+2)+varint(len(payload))+payload


class ExperimentSummaryTest(unittest.TestCase):
    def test_scalar_reader_and_partial_tail(self):
        value = message(1, b'val/test') + bytes([2*8+5])+struct.pack('<f', .75)
        event = bytes([1*8+1])+struct.pack('<d', 1234.5)+bytes([2*8])+varint(42)+message(5, message(1, value))
        record = struct.pack('<Q', len(event))+b'\0'*4+event+b'\0'*4
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'events'
            path.write_bytes(record+record[:15])
            self.assertEqual(list(summary.events(path)), [(43, 'val/test', .75, 1234.5)])

    def test_stl_architecture_cost(self):
        import yaml
        root = Path(__file__).parents[1] / 'data/experiments/final'
        for name, params, ops in [('task_4.2M.1_head', 2040240, 1.264364),
                                  ('task_4.3.5M.8_head', 2120016, 1.43198)]:
            with self.subTest(name=name):
                cfg = yaml.safe_load((root/name/'sed.yaml').read_text())
                result = summary.architecture_cost(cfg['model']['net'])
                self.assertEqual(result['parameters'], params)
                self.assertAlmostEqual(result['ops_gflops'], ops)
