from omegaconf import OmegaConf
import json
import os
import random
import torch
import torch.nn as nn
from tqdm import tqdm
import torch.nn.functional as F
import math


class RandomShuffleEmbDb(nn.Module):
    
    def __init__(
        self,
        base_config: str,
        db_size: int,
        seed: int = 42,
        collate_type: str = "min",
        input_dim: int = 256,
        build_type: str = "prefix",
        emb_dim_size: int = -1,
        weight: float = 1.0,
        parts: list = [],
    ):
        super().__init__()

        base_cfg = OmegaConf.load(base_config)
        self.root = os.environ["SED_DATA_ROOT_DIR"]

        all_emb_filenames = []
        for part in parts:
            for sub_part in base_cfg.parts[part].sub_parts:
                emb_dir = os.path.join(self.root, sub_part.embeddings_dir)
                all_emb_filenames += [
                    os.path.join(emb_dir, f)
                    for f in os.listdir(emb_dir)
                ]
        
        random.seed(seed)
        random.shuffle(all_emb_filenames)
        self.emb_filenames = all_emb_filenames
        self.embs = [torch.load(f) for f in tqdm(self.emb_filenames, desc="Loading emb")]
        
        if collate_type == "min":
            min_len = min([t.shape[0] for t in self.embs])
            self.embs = [t[:min_len, :] for t in self.embs]
        else:
            raise NotImplementedError(f"Unrecognized collate_type = {collate_type}")

        if build_type == "prefix":
            self.embs = self.embs[:db_size]
        elif build_type == "mean_in_groups":
            embs = []
            group_size = math.ceil(len(self.embs) / db_size)

            for i in range(0, len(self.embs), group_size):
                embs.append(torch.stack(self.embs[i: i + group_size]).mean(dim=0))

            self.embs = embs
            assert len(self.embs) == db_size
        else:
            raise NotImplementedError(f"Unrecognized build_type = {build_type}")
        
        self.embs = torch.stack(self.embs)  # [db_size, T, F]
        self.avg_embs = self.embs.mean(dim=1)  # [db_size, F]
        self.dim = self.embs.shape[2] if emb_dim_size == -1 else emb_dim_size

        self.avg_embs = self.avg_embs.transpose(0, 1)  # [F, db_size]
        self.embs = self.embs.unsqueeze(dim=0)  # [1, db_size, T, F]

        self.avg_embs = self.avg_embs[:self.dim, :]
        self.embs = self.embs[:, :, :, :self.dim]

        self.in_proj = nn.Linear(input_dim, self.dim)

        self.weight = weight

    def forward(self, x: torch.tensor):
        # x: [batch_size, T, F]

        mean_x = x.mean(dim=1)  # [batch_size, F]
        mean_x = self.in_proj(mean_x)  # [batch_size, F]

        print(f"EMB DB DEBUG mean_x: {mean_x.min(dim=1), mean_x.max(dim=1), mean_x.mean(dim=1), mean_x.std(dim=1)}")

        self.avg_embs = self.avg_embs.to(mean_x)
        self.embs = self.embs.to(mean_x)

        A = torch.matmul(mean_x / math.sqrt(mean_x.shape[1]), self.avg_embs)  # [batch_size, db_size]
        
        print(f"EMB DB DEBUG A before softmax: {A.min(dim=1), A.max(dim=1), A.mean(dim=1), A.std(dim=1)}")
        
        A = F.softmax(A, dim=1)  # [batch_size, db_size], A[i] - prob distr
        A = A.unsqueeze(dim=2)  # [batch_size, db_size, 1]
        A = A.unsqueeze(dim=3)  # [batch_size, db_size, 1, 1]

        print(f"EMB DB DEBUG A after softmax: {A.min(dim=1), A.max(dim=1), A.mean(dim=1), A.std(dim=1)}")

        E = self.embs * A  # [batch_size, db_size, T, F]
        
        print(f"EMB DB DEBUG E before sum: {E.min(), E.max(), E.mean(), E.std()}")
        
        E = E.sum(dim=1)  # [batch_size, T, F]
        E = E * self.weight  # [batch_size, T, F]

        print(f"EMB DB DEBUG E after sum: {E.min(), E.max(), E.mean(), E.std()}", flush=True)

        return E
