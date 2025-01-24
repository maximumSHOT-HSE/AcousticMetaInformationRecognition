import torch
import torch.nn as nn
import argparse
from omegaconf import OmegaConf
import json
import os
from src.utils import load_class_by_args, load_class_by_config
import nemo.collections.asr as nemo_asr


# https://github.com/NVIDIA/NeMo/blob/main/examples/asr/conf/conformer/conformer_ctc_bpe.yaml
class ConformerNEMO(nn.Module):
    
    def __init__(self):
        super().__init__()
        self.conformer = nemo_asr.models.EncDecCTCModelBPE.from_pretrained("nvidia/stt_en_conformer_ctc_small")


class Conformer(nn.Module):
    
    def __init__(self, base_conformer):
        super().__init__()
        self.conformer = load_class_by_args(base_conformer)

    def forward(self, x=None, length=None, *args, **kwargs):
        # x: [batch_size, C, T, F]
        # length: [batch_size]
        batch_size, C, T, F = x.shape
        x = x.transpose(1, 2)  # [batch_size, T, C, F]
        x = x.reshape(batch_size, T, -1)  # [batch_size, T, F']
        out, out_length = self.conformer(x, length)
        # out: [batch_size, T, F']
        out = out.reshape(batch_size, T, C, F)
        out = out.transpose(1, 2)  # [batch_size, C, T, F]
        print(f"DEBUG Conformer out: {out.mean()}", flush=True)
        return {
            "encoded": out,
            "encoded_length": out_length
        }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    return parser.parse_args()


def main(args):
    cfg = OmegaConf.load(args.config)
    cfg.model["exp_dir"] = os.path.dirname(args.config)
    model = load_class_by_config(cfg.model).net.common
    print(model)
    # x = torch.randn(4, 1, 943, 128)
    # lens = torch.tensor([875, 943, 930, 900]).long()
    # enc = model(x=x, length=lens)
    # print(enc)
    # batch = next(iter(model.train_dataloader()))
    # model.predict_step(batch, 0)
    # model.training_step(batch, 0)
    # model.validation_step(batch, 0)
    # model.on_validation_epoch_end()


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
