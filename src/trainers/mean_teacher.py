import pytorch_lightning as pl
from src.utils import load_class_by_config, load_class_by_args
from omegaconf import OmegaConf
import os
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from src.data.dcase_2024_task_4.dataset import DCASE2024Task4Dataset
from src.data.dcase_2024_task_4.concat_batch_sampler import ConcatDatasetBatchSampler
from src.data.dcase_2024_task_4.collators import pad_to_max_len_collate_fn
from torch.optim import AdamW
import numpy as np
import torch
from torchaudio.transforms import AmplitudeToDB, FrequencyMasking, TimeMasking
import torch.nn.functional as F
from copy import deepcopy
from torchmetrics.classification import BinaryF1Score
import sed_scores_eval
import tempfile
from sed_scores_eval import collar_based, intersection_based
from scipy.ndimage import median_filter
from src.data.augs import mixup
from time import time


class MeanTeacher(pl.LightningModule):
    """
    Mean-Teacher based on https://github.com/DCASE-REPO/DESED_task/blob/master/recipes/dcase2023_task4_baseline/local/sed_trainer.py
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.net = load_class_by_args(cfg.net)
        self.teacher_net = deepcopy(self.net)
        self.train_dl = self.build_train_dataloader(cfg.train_ds) if "train_ds" in cfg else None
        self.val_dl = self.build_val_dataloader(cfg.val_ds) if "val_ds" in cfg else None
        self.val_steps = []
        self.self_sup_weight_scheduler = load_class_by_args(cfg.self_sup_weight_scheduler)

    def build_train_dataloader(self, cfg):
        data_cfg = OmegaConf.load(cfg.data_config_path)
        datasets_dict = {
            part_name: DCASE2024Task4Dataset(
                params,
                data_cfg.label_name_to_id,
                out_n_frames_scale=cfg.out_n_frames_scale
            )
            for part_name, params in data_cfg.parts.items()
        }
        self.train_datasets_list = [datasets_dict[part.name] for part in cfg.batch_parts]
        self.train_batch_sizes = [part.batch_size for part in cfg.batch_parts]
        datasets_samplers = [RandomSampler(ds) for ds in self.train_datasets_list]
        return DataLoader(
            ConcatDataset(self.train_datasets_list),
            batch_sampler=ConcatDatasetBatchSampler(datasets_samplers, self.train_batch_sizes),
            collate_fn=pad_to_max_len_collate_fn,
            **cfg.dataloader
        )

    def build_val_dataloader(self, cfg):
        data_cfg = OmegaConf.load(cfg.data_config_path)
        self.val_datasets_list = []
        self.val_datasets_part_names = []
        for i, (part_name, params) in enumerate(data_cfg.parts.items()):
            self.val_datasets_list.append(
                DCASE2024Task4Dataset(
                    params,
                    data_cfg.label_name_to_id,
                    out_n_frames_scale=cfg.out_n_frames_scale,
                    id=i
                )
            )
            self.val_datasets_part_names.append(part_name)
        return DataLoader(
            ConcatDataset(self.val_datasets_list),
            collate_fn=pad_to_max_len_collate_fn,
            **cfg.dataloader
        )

    def configure_optimizers(self):
        self.optimizer = load_class_by_args(self.cfg.optimizer, add_args={"params": self.net.parameters()})
        self.lr_scheduler = load_class_by_args(self.cfg.lr_scheduler, add_args={"optimizer": self.optimizer})
        opts = {
            "optimizer": self.optimizer,
            "lr_scheduler": {
                "scheduler": self.lr_scheduler,
                "interval": "step"
            }
        }
        return opts

    def take_log(self, mels):
        # mels: [batch_size, n_mels, T]
        amp_to_db = AmplitudeToDB(stype="amplitude")
        amp_to_db.amin = 1e-5
        log_mel_spec = amp_to_db(mels).clamp(min=-50, max=80)  # [batch_size, n_mels, T]
        min_log_mel = torch.amin(log_mel_spec, dim=[1, 2], keepdim=True)
        max_log_mel = torch.amax(log_mel_spec, dim=[1, 2], keepdim=True)
        log_mel_spec = (log_mel_spec - min_log_mel) / (max_log_mel - min_log_mel + 1e-9)
        log_mel_spec = log_mel_spec * 2 - 1
        return log_mel_spec

    def training_step(self, batch, batch_indx):
        mel_spec = batch["mel_spec"]                  # [batch_size, n_mels, T_in]
        out_frames = batch["out_frames"]              # [batch_size]
        labels = batch["label"]                       # [batch_size, n_labels, T_out]
        embeddings = batch.get("embedding", None)     # [batch_size, emd_bim, T_emb]

        if "spec_aug" in self.cfg.augs and np.random.uniform(0, 1) < self.cfg.augs.spec_aug.p:
            freq_mask_param = int(self.cfg.augs.spec_aug.freq_mask_ratio * mel_spec.shape[1])
            mel_spec = FrequencyMasking(freq_mask_param=freq_mask_param)(mel_spec)

            time_mask_param = int(self.cfg.augs.spec_aug.time_mask_ratio * mel_spec.shape[2])
            mel_spec = TimeMasking(time_mask_param=time_mask_param)(mel_spec)

        log_mel_spec = self.take_log(mel_spec)  # [batch_size, n_mels, T_in]

        batch_size, n_labels, T_out = labels.shape

        if self.cfg.get("mask_lens", False):
            mask_lens = torch.arange(T_out).repeat(batch_size, 1).to(labels.device)  # [batch_size, T_out]
            out_frames = out_frames.reshape(-1, 1)  # [batch_size, 1]
            mask_lens = mask_lens < out_frames  # [batch_size, T_out]
            mask_lens = mask_lens.unsqueeze(dim=1)  # [batch_size, 1, T_out]
            mask_lens = mask_lens.repeat(1, n_labels, 1)  # [batch_size, n_labels, T_out]
            mask_lens = mask_lens.bool()
        else:
            mask_lens = torch.ones_like(labels).bool().to(labels.device)  # [batch_size, n_labels, T_out]

        synth_start, weak_start, unlabel_start = [0] + np.cumsum(self.train_batch_sizes)[:-1].tolist()

        synth_mask = torch.zeros(batch_size).to(mel_spec.device).bool()
        weak_mask = torch.zeros(batch_size).to(mel_spec.device).bool()
        unlabel_mask = torch.zeros(batch_size).to(mel_spec.device).bool()

        synth_mask[synth_start: weak_start] = 1
        weak_mask[weak_start: unlabel_start] = 1
        unlabel_mask[unlabel_start:] = 1

        if "mixup" in self.cfg.augs and np.random.uniform(0, 1) < self.cfg.augs.mixup.p:
            poses = [synth_start, weak_start, unlabel_start, batch_size]
            for i in range(1, len(poses)):
                log_mel_spec, labels, embeddings = mixup(
                    [log_mel_spec, labels, embeddings],
                    shuffle_segment=(poses[i - 1], poses[i])
                )
                
            mask_lens = torch.ones_like(labels).bool().to(labels.device)  # [batch_size, n_labels, T_out]

        labels_weak = labels[weak_mask][:, :, 0]  # [batch_size, n_labels]
        labels_strong = labels[synth_mask]        # [batch_size, n_labels, T_out]

        student_pred_strong, student_pred_weak = self.net(log_mel_spec, out_frames, embeddings)
        # strong: [batch_size, n_labels, T]
        # weak: [batch_size, n_labels]
   
        student_strong_loss = F.binary_cross_entropy(
            input=student_pred_strong[synth_mask][mask_lens[synth_mask]],
            target=labels_strong[mask_lens[synth_mask]]
        )
        student_weak_loss = F.binary_cross_entropy(input=student_pred_weak[weak_mask], target=labels_weak)

        supervised_loss = student_strong_loss + student_weak_loss

        with torch.no_grad():
            teacher_pred_strong, teacher_pred_weak = self.teacher_net(log_mel_spec, out_frames, embeddings)
            teacher_strong_loss = F.binary_cross_entropy(
                input=teacher_pred_strong[synth_mask][mask_lens[synth_mask]],
                target=labels_strong[mask_lens[synth_mask]]
            )
            teacher_weak_loss = F.binary_cross_entropy(input=teacher_pred_weak[weak_mask], target=labels_weak)

        self_supervised_strong_loss = F.mse_loss(
            input=student_pred_strong[mask_lens], target=teacher_pred_strong[mask_lens])
        self_supervised_weak_loss = F.mse_loss(
            input=student_pred_weak, target=teacher_pred_weak)
        
        self_supervised_loss = self_supervised_strong_loss + self_supervised_weak_loss
        
        weight = self.self_sup_weight_scheduler._get_lr()

        tot_loss = supervised_loss + self_supervised_loss * weight

        self.log("train/self_sup_weight", weight)
        self.log("train/student/strong_loss", student_strong_loss)
        self.log("train/student/weak_loss", student_weak_loss)
        self.log("train/teacher/strong_loss", teacher_strong_loss)
        self.log("train/teacher/weak_loss", teacher_weak_loss)
        self.log("train/supervised_loss", supervised_loss)
        self.log("train/self_supervised_strong_loss", self_supervised_strong_loss)
        self.log("train/self_supervised_weak_loss", self_supervised_weak_loss)
        self.log("train/self_supervised_loss", self_supervised_loss)
        self.log("train/tot_loss", tot_loss)

        return tot_loss

    def lr_scheduler_step(self, *args, **kwargs):
        self.lr_scheduler.step()
        self.self_sup_weight_scheduler.step()

    def update_ema(self, alpha, global_step, model, ema_model):
        alpha = min(1 - 1 / (global_step + 1), alpha)
        for model_params, ema_params in zip(model.parameters(), ema_model.parameters()):
            ema_params.data.mul_(alpha).add_(model_params.data, alpha=1 - alpha)

    def on_before_zero_grad(self, *args, **kwargs):
        self.update_ema(
            self.cfg.ema_factor,
            self.self_sup_weight_scheduler.get_step_num(),
            self.net,
            self.teacher_net,
        )

    def validation_step(self, batch, batch_indx):
        mel_spec = batch["mel_spec"]                  # [batch_size, n_mels, T_in]
        out_frames = batch["out_frames"]              # [batch_size]
        embeddings = batch.get("embedding", None)     # [batch_size, emd_bim, T_emb]
        ids = batch.get("id")                         # [batch_size]

        log_mel_spec = self.take_log(mel_spec)
        
        with torch.no_grad():
            student_pred_strong, _ = self.net(log_mel_spec, out_frames, embeddings)  # [batch_size, n_labels, T] 
            teacher_pred_strong, _ = self.teacher_net(log_mel_spec, out_frames, embeddings)  # [batch_size, n_labels, T]

            val_step_result = {
                "ids": ids,
                "student_pred_strong": student_pred_strong,
                "teacher_pred_strong": teacher_pred_strong,
                "ensemble_pred_strong": student_pred_strong * 0.2 + teacher_pred_strong * 0.8,
                "out_frames": out_frames
            }

            self.val_steps.append(val_step_result)

    def on_validation_epoch_end(self):
        val_epoch_result = {}

        start_time = time()

        if not self.trainer.sanity_checking:
            for predictor in ["teacher"]:  # ["student", "teacher", "ensemble"]:
                for part_id, part_name in enumerate(self.val_datasets_part_names):
                    assert len(self.val_datasets_list[part_id].sub_parts) == 1
                    ground_truth_tsv_path = self.val_datasets_list[part_id].sub_parts[0]["meta_info_tsv_path"]
                    print(f"DEBUG, predictor = {predictor} | part_id = {part_id} | part_name = {part_name} | gt_tsv_path = {ground_truth_tsv_path}", flush=True)
                    for median_filter_size in self.cfg.postprocessing.median_filter.sizes:
                        with tempfile.TemporaryDirectory() as tmpdirname:
                            # tmpdirname = os.path.join(self.trainer.log_dir, "..", "debug_dir")
                            # tmpdirname = os.path.join(
                            #     tmpdirname,
                            #     f"step-{self.self_sup_weight_scheduler.get_step_num()}",
                            #     part_name,
                            #     predictor,
                            #     f"median_filter_size_{median_filter_size}"
                            # )
                            # os.makedirs(tmpdirname, exist_ok=True)
                            durations_tsv_path = os.path.join(tmpdirname, "durations.tsv")
                            print(f"\tdurations_tsv_path = {durations_tsv_path}")
                            self.val_datasets_list[part_id] \
                                .sub_parts[0]["df"][["filename", "duration"]] \
                                .drop_duplicates(subset=["filename"]) \
                                .reset_index(drop=True) \
                                .to_csv(durations_tsv_path, sep="\t", index=False)

                            scores_dir = os.path.join(tmpdirname, "scores")
                            os.makedirs(scores_dir, exist_ok=True)

                            arrs = []
                            for val_step in self.val_steps:
                                for sample_strong_pred, T, sample_id in zip(
                                    val_step[f"{predictor}_pred_strong"],
                                    val_step["out_frames"],
                                    val_step["ids"]
                                ):
                                    if sample_id != part_id:
                                        continue
                                    arr = median_filter(np.transpose(sample_strong_pred.cpu().numpy(), (1, 0))[:T, :], size=(median_filter_size, 1))
                                    arrs.append(arr)

                            labels = self.val_datasets_list[part_id].labels

                            print(f"\tlabels = {labels}")

                            for i, arr in enumerate(arrs):
                                meta_info = self.val_datasets_list[part_id].get_meta_info(i)[0]  # any row
                                T = arr.shape[0]
                                sed_scores_eval.io.write_sed_scores(
                                    arr,
                                    os.path.splitext(os.path.join(scores_dir, meta_info["filename"]))[0] + ".tsv",
                                    timestamps=np.arange(T + 1) * meta_info["duration"] / T,
                                    event_classes=labels
                                )

                            psds1, single_class_psds, psd_roc, single_class_psd_rocs = intersection_based.psds(
                                scores=scores_dir,
                                ground_truth=ground_truth_tsv_path,
                                audio_durations=durations_tsv_path,
                                dtc_threshold=0.7,
                                gtc_threshold=0.7,
                                alpha_st=1,
                                alpha_ct=0,
                                max_efpr=100,
                            )
                            print(f"PSDS1 = {psds1}")
                            val_epoch_result[f"val_{predictor}_psds1_median_filter_size_{median_filter_size}/{part_name}"] = psds1

                            # psds2, single_class_psds, psd_roc, single_class_psd_rocs = intersection_based.psds(
                            #     scores=scores_dir,
                            #     ground_truth=ground_truth_tsv_path,
                            #     audio_durations=durations_tsv_path,
                            #     dtc_threshold=0.7,
                            #     gtc_threshold=0.7,
                            #     alpha_st=1,
                            #     alpha_ct=0,
                            #     max_efpr=100,
                            # )
                            # print(f"PSDS2 = {psds2}")
                            # val_epoch_result[f"val_{predictor}_psds2_median_filter_size_{median_filter_size}/{part_name}"] = psds2

                            collar_based_metrics = collar_based.reference.metrics(
                                scores=scores_dir,
                                ground_truth=ground_truth_tsv_path,
                                threshold=0.5,
                                collar=0.2,
                                offset_collar_rate=0.2,
                            )
                            class_wise_metrics = collar_based_metrics.results_class_wise_metrics()
                            avg_metrics = collar_based_metrics.results_class_wise_average_metrics()
            
                            print("LOG", predictor, part_name, median_filter_size, flush=True)

                            for metric_name, avg_metric_value in avg_metrics.items():
                                if metric_name in avg_metric_value:
                                    val_epoch_result[f"val_{predictor}_{metric_name}_{median_filter_size}/{part_name}"] = avg_metric_value[metric_name]

                            for label, label_metrics in class_wise_metrics.items():
                                for metric_name, metric_value in label_metrics.items():
                                    if metric_name in metric_value:
                                        val_epoch_result[f"val_{predictor}_{metric_name}_{median_filter_size}_{label}/{part_name}"] = metric_value[metric_name]

        end_time = time()
        val_epoch_duration = end_time - start_time
        val_epoch_result["val_epoch_duration"] = val_epoch_duration
        
        print("val_epoch_duration:", val_epoch_duration)
        print("DEBUG", val_epoch_result)

        self.log_dict(val_epoch_result)
        self.val_steps = []

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = None):
        mel_spec = batch["mel_spec"]                  # [batch_size, n_mels, T_in]
        out_frames = batch["out_frames"]              # [batch_size]
        embeddings = batch.get("embedding", None)     # [batch_size, emd_bim, T_emb]
        
        log_mel_spec = self.take_log(mel_spec)  
        with torch.no_grad():
            teacher_pred_strong, _ = self.teacher_net(log_mel_spec, out_frames, embeddings)  # [batch_size, n_label, T]
        return teacher_pred_strong, out_frames

    def train_dataloader(self):
        return self.train_dl

    def val_dataloader(self):
        return self.val_dl
