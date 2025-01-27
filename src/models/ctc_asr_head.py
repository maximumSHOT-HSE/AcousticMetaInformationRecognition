import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from src.utils import calculate_number_of_parameters
from src.models.cnn import CNN
import tempfile
import os
from scipy.ndimage import median_filter
import numpy as np
import sed_scores_eval
from sed_scores_eval import collar_based, intersection_based
from src.data.augs import mixup
import json
from omegaconf import OmegaConf
from src.utils import load_class_by_args, load_class_by_config
import argparse
from torchmetrics.audio import PermutationInvariantTraining
from torchmetrics.functional.audio import (
    permutation_invariant_training
)
from src.metrics.der import calculate_diarization_error_rate
import sentencepiece as spm
from torcheval.metrics import WordErrorRate


class GreedyCTCDecoder(torch.nn.Module):

    def __init__(self, blank=0):
        super().__init__()
        self.blank = blank

    def forward(self, log_probs: torch.Tensor) -> List[str]:
        # log_probs: [T, vocab_size + 1]
        indices = torch.argmax(log_probs, dim=-1)  # [T]
        indices = torch.unique_consecutive(indices, dim=-1)
        indices = indices[indices != self.blank]
        return indices


class LSTMDecoder(nn.Module):
    
    def __init__(self, lstm: dict, linear: dict):
        super().__init__()
        self.lstm = load_class_by_args(lstm)
        self.linear = load_class_by_args(linear)

    def forward(self, encoded):
        # encoded: [B, T, F]
        decoded, last_state = self.lstm(encoded)  # decoded: [B, T, F']
        logits = self.linear(decoded)  # [B, T, vocab_size + 1]
        log_probs = F.log_softmax(logits, dim=2)  # [B, T, vocab_size + 1]
        return log_probs


class CTC_ASR_HEAD(nn.Module):

    def __init__(self, tokenizer_model_path: str, decoder: dict, vocab_size: int):
        super().__init__()
        self.tokenizer_model_path = os.path.join(
            os.environ["ASR_DATA_ROOT_DIR"],
            tokenizer_model_path
        )
        self.tokenizer = spm.SentencePieceProcessor(model_file=self.tokenizer_model_path)
        self.decoder = load_class_by_args(decoder)
        self.ctc_loss = nn.CTCLoss(blank=vocab_size, zero_infinity=True)
        self.ctc_decoder = GreedyCTCDecoder(blank=vocab_size)

    def forward(
        self,
        encoded: torch.tensor,
        encoded_length: torch.tensor,
        *args, **kwargs
    ):
        log_probs = self.predict_log_probs(encoded, encoded_length)  # [T, batch_size, vocab_size + 1]
        return encoded, encoded_length, log_probs

    def take_log(self, mels):
        return (mels + 1e-5).log()

    def normalize(self, log_mel_spec):
        mn = log_mel_spec.min()
        mx = log_mel_spec.max()
        log_mel_spec = (log_mel_spec - mn) / (mx - mn + 1e-9)
        log_mel_spec = 2 * log_mel_spec - 1
        return log_mel_spec

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mel_spec"]) == 0:
            return

        mel_spec = torch.stack(batch["mel_spec"])                # [batch_size, n_mels, T]
        mel_spec = torch.transpose(mel_spec, 1, 2)               # [batch_size, T, n_mels]
        mel_spec = mel_spec.unsqueeze(dim=1)                     # [batch_size, 1, T, n_mels]
        log_mel_spec = self.take_log(mel_spec)                   # [batch_size, 1, T, n_mels]    

        # log_mel_spec = self.normalize(log_mel_spec)              # [batch_size, 1, T, n_mels]    

        mel_spec_length = torch.stack(batch["mel_spec_length"])  # [batch_size]

        tokens = torch.stack(batch["tokens"])                    # [batch_size, 1, T]
        tokens_length = torch.stack(batch["tokens_length"])      # [batch_size]

        # print(f"DEBUG prepare_input_data: {log_mel_spec.mean()}", flush=True)

        return {
            "x": log_mel_spec,
            "tokens": tokens,
            "length": mel_spec_length,
            "tokens_length": tokens_length,
            "part_id": batch["part_id"]
        }

    def predict_log_probs(self, encoded: torch.tensor, encoded_length):
        # encoded: [batch_size, C, T, F]
        encoded = encoded.transpose(1, 2)  # [batch_size, T, C, F]
        batch_size, T = encoded.shape[:2]
        encoded = encoded.reshape(batch_size, T, -1)  # [batch_size, T, F']
        log_probs = self.decoder(encoded, encoded_length)  # [batch_size, T, vocab_size + 1]
        log_probs = log_probs.transpose(0, 1)  # [T, batch_size, vocab_size + 1]
        # print(f"DEBUG predict_log_probs encoded: {encoded.mean()}", flush=True)
        # print(f"DEBUG predict_log_probs log_probs: {log_probs.mean()}", flush=True)
        return log_probs

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        encoded, encoded_length, log_probs = student_model_output
        # encoded: [batch_size, C, T, F]
        # encoded_length: [batch_size]

        tokens = input_data["tokens"]  # [batch_size, 1, U]
        tokens_length = input_data["tokens_length"]  # [batch_size]

        # encoded: [batch_size, C, T, F]
        # encoded_length: [batch_size]
        # tokens: [batch_size, 1, U]
        # tokens_length: [batch_size]
        
        # print(f"DEBUG calculate_loss encoded: {encoded.mean()}", flush=True)
        # print(f"DEBUG calculate_loss log_probs: {log_probs.mean()}", flush=True)

        tokens = tokens.squeeze(dim=1)  # [batch_size, U]

        loss = self.ctc_loss(
            log_probs,
            tokens,
            encoded_length,
            tokens_length
        )
        
        # print(f"DEBUG loss = {loss}", flush=True)
        
        if loss.isnan():
            print("=" * 100)
            print(batch)
            print("=" * 100)
            print(input_data["x"].min(), input_data["x"].max())
            print("=" * 100)
            exit(0)

        return loss

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        encoded, encoded_length, log_probs = model_output
        # encoded: [batch_size, C, T, F]
        # encoded_length: [batch_size]

        tokens = input_data["tokens"]  # [batch_size, 1, U]
        tokens_length = input_data["tokens_length"]  # [batch_size]

        tokens = tokens.squeeze(dim=1)  # [batch_size, U]

        loss = self.calculate_loss(input_data, model_output, model_output, batch, 0)

        return {
            "log_probs": log_probs,
            "tokens": tokens,
            "tokens_length": tokens_length,
            "part_id": input_data["part_id"],
            "mel_spec_abs_path": batch["mel_spec_abs_path"],
            "loss": loss.detach().cpu().item(),
            "batch_size": tokens.shape[0],
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()

        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            wer_fn = WordErrorRate()
            total_size = 0
            total_loss = 0
            for val_step in val_steps:               
                total_loss += val_step["loss"] * val_step["batch_size"]
                total_size += val_step["batch_size"]
 
                for tokens, log_probs, sample_part_id, mel_spec_abs_path in zip(
                    val_step["tokens"],
                    val_step["log_probs"],
                    val_step["part_id"],
                    val_step["mel_spec_abs_path"]
                ):
                    if part_id != sample_part_id:
                        continue
                    predicted_tokens = self.ctc_decoder(log_probs)
                    target_text = self.tokenizer.decode(tokens.long().cpu().tolist())
                    predicted_text = self.tokenizer.decode(predicted_tokens.long().cpu().tolist())
                    wer_fn.update(predicted_text, target_text)

                    # print("=" * 100)
                    # print(mel_spec_abs_path)
                    # print(f"target_text = {repr(target_text)}")
                    # print(f"predicted_text = {repr(predicted_text)}")
                    
            total_loss = total_loss / (total_size + 1e-9)

            logs[f"{part_name}.WER"] = wer_fn.compute().item()
            logs[f"{part_name}.loss"] = total_loss

        print(logs)

        return logs
    
    def predict(self, model_output, batch, *args, **kwargs):
        return self.validate(model_output=model_output, batch=batch, *args, **kwargs)
        
    def post_process_predictions(self, dataset_id, dataset, predictions, inference_dir, *args, **kwargs):
        metrics = self.collect_validation_metrics(predictions, dataset)
        metrics_path = os.path.join(inference_dir, f"metrics.{dataset_id}.json")
        with open(metrics_path, "w") as fd:
            json.dump(metrics, fd, indent=2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def debug(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model).net
    print(model)
    fs = ['/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/3112/9555/3112-9555-0011.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/150/126112/150-126112-0015.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/1723/141149/1723-141149-0089.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/2002/139469/2002-139469-0102.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/8108/280354/8108-280354-0025.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/4680/16041/4680-16041-0037.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/8630/305212/8630-305212-0042.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/1594/135914/1594-135914-0014.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/1334/135589/1334-135589-0010.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/6563/63821/6563-63821-0039.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/5456/58161/5456-58161-0017.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/1034/121119/1034-121119-0054.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/2836/5355/2836-5355-0000.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/6064/300880/6064-300880-0004.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/4813/248638/4813-248638-0042.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/1447/17506/1447-17506-0010.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/2817/142371/2817-142371-0048.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/5390/24512/5390-24512-0001.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/2764/36617/2764-36617-0014.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/4297/13006/4297-13006-0002.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/3830/12530/3830-12530-0038.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/6000/55211/6000-55211-0025.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/3259/158083/3259-158083-0057.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/4441/76262/4441-76262-0004.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/8770/295465/8770-295465-0007.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/1553/140048/1553-140048-0041.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/2518/154825/2518-154825-0002.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/7178/34644/7178-34644-0036.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/441/128988/441-128988-0007.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/3235/11599/3235-11599-0016.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/3486/166424/3486-166424-0018.npy', '/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/asr/LibriSpeech/mel_specs/train-clean-100/460/172359/460-172359-0064.npy']
    for f in fs:
        mel_spec = torch.load(f)
        log_mel_spec = (mel_spec + 1e-5).log()
        log_mel_spec = log_mel_spec.transpose(0, 1)
        log_mel_spec = log_mel_spec.unsqueeze(dim=0).unsqueeze(dim=0)
        lengths = torch.tensor([log_mel_spec.shape[2]]).long()
        print(log_mel_spec.min(), log_mel_spec.max(), log_mel_spec.mean(), log_mel_spec.shape)
        encoded, encoded_length = model(task_id=0, x=log_mel_spec, length=lengths)
        print("DEBUG:", encoded.mean())
        
    # batch = next(iter(model.train_dataloader()))
    # model.predict_step(batch, 0)
    # model.training_step(batch, 0)
    # model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model)
    print(model)
    batch = next(iter(model.train_dataloader()))
    # model.predict_step(batch, 0)
    model.training_step(batch, 0)
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    # debug(args)
    main(args)
