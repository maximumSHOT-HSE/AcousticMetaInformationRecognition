"""Run with python -m unittest discover -s tests (requires torch)."""
import unittest
import importlib.util
from pathlib import Path
try:
    import torch
    from torch import nn
except ImportError:
    torch = None

@unittest.skipIf(torch is None, 'torch is not installed')
class CommonFeaturesTest(unittest.TestCase):
    def test_outputs_gradients_and_forward_count(self):
        spec = importlib.util.spec_from_file_location('mtl_model', Path(__file__).parents[1] / 'src/models/mtl/mtl_model.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        class Common(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(3, 4)
                self.calls = 0
            def forward(self, x, **kwargs):
                self.calls += 1
                return {'x': self.layer(x)}
        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = nn.Linear(4, 2)
            def forward(self, x, **kwargs):
                return self.layer(x)
        model = module.MTL_Model(Common(), nn.ModuleList([Head(), Head(), Head()]))
        x = torch.randn(2, 3)
        expected = [model(task_id=i, x=x) for i in range(3)]
        sum(y.square().sum() for y in expected).backward()
        gradients = [p.grad.clone() for p in model.parameters()]
        model.zero_grad()
        model.common.calls = 0
        features = model.forward_common(x=x)
        actual = [model.forward_head(i, features, x=x) for i in range(3)]
        self.assertEqual(model.common.calls, 1)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b)
        sum(y.square().sum() for y in actual).backward()
        for p, expected_grad in zip(model.parameters(), gradients):
            torch.testing.assert_close(p.grad, expected_grad)
        self.assertTrue(model.can_reuse_common())
        model.common.register_buffer('weight_mask_0', torch.ones(1))
        self.assertFalse(model.can_reuse_common())

if __name__ == '__main__':
    unittest.main()
