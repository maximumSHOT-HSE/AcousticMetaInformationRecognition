import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from datasets import DatasetDict
import soundfile as sf
from pandarallel import pandarallel
pandarallel.initialize(nb_workers=8, progress_bar=True)


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hf-dataset-path", type=str, required=True)
    parser.add_argument("--sr", type=int, required=False, default=16_000)
    return parser


def parse_args():
    return get_parser().parse_args()


def save_wav_and_return_duration(wav_array, sr, wav_path):
    duration = len(wav_array) / sr
    sf.write(wav_path, wav_array, sr)
    return duration


# https://huggingface.co/datasets/AbstractTTS/IEMOCAP
# Counter({'frustrated': 2917, 'excited': 1976, 'neutral': 1726, 'angry': 1269, 'sad': 1250, 'happy': 656, 'surprise': 110, 'fear': 107, 'other': 26, 'disgust': 2})
def main(args):
    dd = DatasetDict.load_from_disk(args.hf_dataset_path)
    ds = dd["train"]

    work_dir = os.path.dirname(args.hf_dataset_path)
    wavs_dir = os.path.join(work_dir, "wavs")
    manifest_path = os.path.join(work_dir, "manifest.tsv")
    
    os.makedirs(wavs_dir, exist_ok=True)
    
    df = pd.DataFrame.from_dict({
        "wav_path": [os.path.abspath(os.path.join(wavs_dir, x["audio"]["path"])) for x in ds],
        "major_emotion": [x["major_emotion"] for x in ds],
        "array": [x["audio"]["array"] for x in ds]
    })
    
    df["duration"] = df.parallel_apply(
        lambda x: save_wav_and_return_duration(x["array"], args.sr, x["wav_path"]), axis=1)
    
    df = df.drop(columns=["array"])
    df.to_csv(manifest_path, sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
