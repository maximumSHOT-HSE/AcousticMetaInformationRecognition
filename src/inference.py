import json
import os
import pandas as pd
import numpy as np
from tqdm import tqdm
import hydra
from hydra.utils import instantiate
import subprocess
from nemo.core.config import hydra_runner
from pytorch_lightning.utilities.seed import seed_everything


@hydra_runner(
    config_path="configs/exp_configs/streaming_conformer",
    config_name="base_train"
)
def main(cfg):
    seed_everything(cfg.seed, True)

    trainer = instantiate(cfg.trainer)
    model = instantiate(cfg.model)
    val_metrics = trainer.validate(
        model=model,
        dataloaders=model.val_dataloader()
    )

    with open(os.path.join(cfg.exp_dir, "metrics.json"), "w") as fd:
        json.dump(val_metrics, fd, indent=2)


if __name__ == "__main__":
    main()
