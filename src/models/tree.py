import torch
import torch.nn as nn


class Tree(nn.Module):
    def __init__(
        self,
        models: list,  # models[0] == root
        parent_id: list,  # id to the parent of i-th model: parent_id[0] = -1, parent_id[i] < i
    ):
        super().__init__()
        self.models = models
        self.parent_id = parent_id

    def forward(self, *args, **kwargs) -> torch.tensor:
        models_outs = {}
        for i, (model, parent) in enumerate(zip(self.models, self.parent_id)):
            if i == 0:
                model_i_out = model(*args, **kwargs)
            else:
                model_i_out = model(**models_outs[parent])
            
            if not isinstance(model_i_out, dict):
                model_i_out = {"input": model_i_out}

            models_outs[i] = model_i_out

        tree_outs = {}
        for i, out in models_outs.items():
            for k, v in out.items():
                tree_outs[f"out.{i}.{k}"] = v
            
        return tree_outs


if __name__ == "__main__":
    tree = Tree(
        models=[
            nn.Linear(10, 5),
            nn.Linear(5, 7),
            nn.Linear(7, 101),
            nn.Linear(7, 23)
        ],
        parent_id=[-1, 0, 1, 1]
    )
    x = torch.randn(16, 10)
    print(x.shape)
    y = tree(x)
    for k, v in y.items():
        print(f"{k} -> {v.shape}")
