import pytorch_lightning as pl
from src.utils import load_class_by_config
from omegaconf import OmegaConf
import os
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from src.data.dcase_2024_task_4.dataset import DCASE2024Task4Dataset
from src.data.dcase_2024_task_4.concat_batch_sampler import ConcatDatasetBatchSampler
from src.data.dcase_2024_task_4.collators import pad_to_max_len_collate_fn


class MeanTeacher(pl.LightningModule):
    """
    Mean-Teacher based on https://github.com/DCASE-REPO/DESED_task/blob/master/recipes/dcase2023_task4_baseline/local/sed_trainer.py
    """
    
    def __init__(self, cfg):
        super().__init__()
        self.net = load_class_by_config(cfg.net)
        self.train_dl = MeanTeacher.build_train_dataloader(cfg.train_ds)

    @staticmethod
    def build_train_dataloader(cfg):
        data_cfg = OmegaConf.load(cfg.data_config_path)
        datasets_dict = {part_name: DCASE2024Task4Dataset(params) for part_name, params in data_cfg.parts.items()}
        datasets_list = [datasets_dict[part.name] for part in cfg.batch_parts]
        batch_sizes = [part.batch_size for part in cfg.batch_parts]
        datasets_samplers = [RandomSampler(ds) for ds in datasets_list]
        return DataLoader(
            ConcatDataset(datasets_list),
            batch_sampler=ConcatDatasetBatchSampler(datasets_samplers, batch_sizes),
            collate_fn=pad_to_max_len_collate_fn,
            **cfg.dataloader
        )

    def configure_optimizers(self):
        pass    
    
    def lr_scheduler_step(self, scheduler, optimizer_idx, metric):
        pass

    def on_train_start(self) -> None:
        print("on_train_start")
    
    def training_step(self, batch, batch_indx):
        print("training_step")

    def on_train_epoch_end(self):
        pass

    def on_train_end(self) -> None:
        pass

    def on_before_zero_grad(self, *args, **kwargs):
        pass

    def on_save_checkpoint(self, checkpoint):
        pass

    def train_dataloader(self):
        return self.train_dl
