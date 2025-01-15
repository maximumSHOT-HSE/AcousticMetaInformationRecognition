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


class CTC_ASR_HEAD(nn.Module):

    def __init__(self, tokenizer_model_path, input_dim, vocab_size):
        super().__init__()
        self.tokenizer_model_path = os.path.join(
            os.environ["ASR_DATA_ROOT_DIR"],
            tokenizer_model_path
        )
        self.tokenizer = spm.SentencePieceProcessor(model_file=self.tokenizer_model_path)
        self.linear = nn.Linear(input_dim, vocab_size + 1)
        self.ctc_loss = nn.CTCLoss(blank=vocab_size)
        self.ctc_decoder = GreedyCTCDecoder(blank=vocab_size)

    def forward(
        self,
        encoded: torch.tensor,
        encoded_length: torch.tensor,
        *args, **kwargs
    ):
        return encoded, encoded_length

    def take_log(self, mels):
        return (mels + 1e-5).log()

    def prepare_input_data(self, batch, *args, **kwargs):
        if len(batch["mel_spec"]) == 0:
            return
        
        mel_spec = torch.stack(batch["mel_spec"])                # [batch_size, n_mels, T]
        mel_spec = torch.transpose(mel_spec, 1, 2)               # [batch_size, T, n_mels]
        mel_spec = mel_spec.unsqueeze(dim=1)                     # [batch_size, 1, T, n_mels]
        log_mel_spec = self.take_log(mel_spec)                   # [batch_size, 1, T, n_mels]    
        
        mel_spec_length = torch.stack(batch["mel_spec_length"])  # [batch_size]
        
        tokens = torch.stack(batch["tokens"])                    # [batch_size, 1, T]
        tokens_length = torch.stack(batch["tokens_length"])      # [batch_size]
        
        return {
            "x": log_mel_spec,
            "tokens": tokens,
            "length": mel_spec_length,
            "tokens_length": tokens_length,
            "part_id": batch["part_id"]
        }

    def predict_log_probs(self, encoded: torch.tensor):
        # encoded: [batch_size, C, T, F]
        encoded = encoded.transpose(1, 2)  # [batch_size, T, C, F]
        batch_size, T = encoded.shape[:2]
        encoded = encoded.reshape(batch_size, T, -1)  # [batch_size, T, F']
        log_probs = self.linear(encoded)  # [batch_size, T, vocab_size + 1]
        log_probs = log_probs.transpose(0, 1)  # [T, batch_size, vocab_size + 1]
        return log_probs

    def calculate_loss(self, input_data, student_model_output, teacher_model_output, batch, weight, *args, **kwargs):
        encoded, encoded_length = student_model_output
        # encoded: [batch_size, C, T, F]
        # encoded_length: [batch_size]

        tokens = input_data["tokens"]  # [batch_size, 1, U]
        tokens_length = input_data["tokens_length"]  # [batch_size]

        # encoded: [batch_size, C, T, F]
        # encoded_length: [batch_size]
        # tokens: [batch_size, 1, U]
        # tokens_length: [batch_size]
        
        log_probs = self.predict_log_probs(encoded)  # [T, batch_size, vocab_size + 1]

        tokens = tokens.squeeze(dim=1)  # [batch_size, U]

        loss = self.ctc_loss(
            log_probs,
            tokens,
            encoded_length,
            tokens_length
        )

        return loss

    def validate(self, model_output, batch, input_data, *args, **kwargs):
        encoded, encoded_length = model_output
        # encoded: [batch_size, C, T, F]
        # encoded_length: [batch_size]

        tokens = input_data["tokens"]  # [batch_size, 1, U]
        tokens_length = input_data["tokens_length"]  # [batch_size]

        tokens = tokens.squeeze(dim=1)  # [batch_size, U]

        log_probs = self.predict_log_probs(encoded)  # [T, batch_size, vocab_size + 1]
        log_probs = log_probs.transpose(0, 1)  # [batch_size, T, vocab_size + 1]

        return {
            "log_probs": log_probs,
            "tokens": tokens,
            "tokens_length": tokens_length,
            "part_id": input_data["part_id"]
        }

    def collect_validation_metrics(self, val_steps, dataset):
        val_datasets_list = dataset.get_parts_datasets_list()
        
        val_datasets_part_names = dataset.get_parts_names()
        logs = {}

        for part_id, part_name in enumerate(val_datasets_part_names):
            wer_fn = WordErrorRate()
            for val_step in val_steps:                
                for tokens, log_probs, sample_part_id in zip(
                    val_step["tokens"],
                    val_step["log_probs"],
                    val_step["part_id"]
                ):
                    if part_id != sample_part_id:
                        continue
                    predicted_tokens = self.ctc_decoder(log_probs)
                    target_text = self.tokenizer.decode(tokens.long().cpu().tolist())
                    predicted_text = self.tokenizer.decode(predicted_tokens.long().cpu().tolist())
                    wer_fn.update(predicted_text, target_text)

            logs[f"{part_name}.WER"] = wer_fn.compute().item()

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


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model)
    print(model)
    batch = next(iter(model.train_dataloader()))
    # model.predict_step(batch, 0)
    # model.training_step(batch, 0)
    model.validation_step(batch, 0)
    model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
