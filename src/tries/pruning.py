import torch
from torch import nn
import torch.nn.utils.prune as prune
import torch.nn.functional as F
from torch.optim import AdamW, SGD

torch.manual_seed(100)

def show_model(model, text):
    print("=" * 20 + " " + text.upper() + " " + "=" * 20)
    print("PARAMS")
    for name, param in model.named_parameters():
        print("\tname =", name)
        print(param)
        if param.grad is not None:
            print(f"\tGradient for {name}:")
            print(param.grad)
        print("-" * 100)

    print("\nBUFFERS")
    for name, buffer in model.named_buffers():
        print("\tname = ", name)
        print(buffer)

    print("\n\n")


model = nn.Conv2d(1, 2, 2)
input = torch.randn(1, 1, 2, 2)
target = torch.randn(1, 1, 2, 2)

show_model(model, "initial model")

prune.l1_unstructured(model, name="weight", amount=0.5)

show_model(model, "after prune")

model.train()
opt = SGD(params=model.parameters(), lr=1.0)

opt.zero_grad()
output = model(input)
loss = F.mse_loss(input=output, target=target)
loss.backward()
opt.step()

show_model(model, "AFTER TRAIN STEP")


setattr(model, "task_id", 123)
print(model.task_id)

print(hasattr(model, "hello_world"))
print(hasattr(model, "task_id"))


def my_hook(module, inputs):
    print("HOOK")
    print(module)
    print(inputs)


class MyModule(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.register_forward_pre_hook(my_hook)
        self.conv = nn.Conv2d(1, 3, 5)
    
    def set_task_id(self, task_id):
        for name, param in self.named_parameters():
            setattr(param, "task_id", task_id)
    
    def forward(self, task_id=None, *args, **kwargs):
        print("forward")
        print(args)
        print(kwargs)


M = MyModule()
M(1, x=input, y="123")
print(M.conv)
M.set_task_id(task_id=123)
print(M.conv.weight.task_id)
mask = torch.ones((10, 5)).float()
print(mask)
M.register_buffer("mask", mask)

print("=" * 100)
print(list(M.named_buffers()))

print("=" * 100)
for k, v in M.state_dict().items():
    print(k, v.shape)
