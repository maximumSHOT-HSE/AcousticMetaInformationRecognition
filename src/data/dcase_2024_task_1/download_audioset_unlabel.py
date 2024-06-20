import os
import sklearn.utils
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from omegaconf import OmegaConf
from dcase_util.containers import AudioContainer
import tempfile
import desed
from collections import Counter, defaultdict
import sklearn
import multiprocessing
from sklearn.utils import shuffle


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audioset-config-tsv-path", type=str, required=True)
    parser.add_argument("--src-audioset-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--save-manifest-tsv-path", type=str, required=True)
    parser.add_argument("--save-audio-dir", type=str, required=True)
    parser.add_argument("--n-threads", type=int, required=False, default=multiprocessing.cpu_count())
    parser.add_argument("--max-n-samples", type=int, required=False, default=10_000)
    return parser


def parse_args():
    return get_parser().parse_args()


def download_sample(params):
    filename, dir, tmpdirname = params
    desed.download._download_audioset_file(
        filename=filename,
        result_dir=dir,
        platform="youtube",
        tmp_folder=tmpdirname
    )


def main(args):
    # https://github.com/turpaultn/DESED/blob/master/desed/desed/download.py

    available_codes = set(pd.read_csv(args.audioset_config_tsv_path, sep="\t", header=None)[0])
    
    audioset_df = pd.read_csv(args.src_audioset_manifest_tsv_path, sep=", ")
    audioset_df = audioset_df[audioset_df.apply(lambda x: bool(set(x["event_labels"].split(",")) & available_codes), axis=1)]
    audioset_df = shuffle(audioset_df).head(args.max_n_samples)
    print(audioset_df)

    tgt_data_dict = defaultdict(list)
    for row in tqdm(audioset_df.iloc, total=len(audioset_df)):
        tgt_data_dict["filename"].append(f"Y{row['query_id']}_{row['onset']}_{row['offset']}.wav")
        tgt_data_dict["scene_label"].append(None)

    tgt_df = pd.DataFrame.from_dict(tgt_data_dict)
    
    print(tgt_df)

    filenames = set([row["filename"] for row in tqdm(tgt_df.iloc, total=len(tgt_df)) if not os.path.exists(os.path.join(args.save_audio_dir, row["filename"]))])
    filenames = list(sorted(filenames))
    print(len(filenames))

    tgt_df.to_csv(args.save_manifest_tsv_path, sep="\t", index=False)
    
    with tempfile.TemporaryDirectory() as tmpdirname, multiprocessing.Pool(args.n_threads) as pool:
        params = [(filename, args.save_audio_dir, tmpdirname) for filename in filenames]
        pool.map(download_sample, params)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)

# python3 src/data/dcase_2024_task_4/download_audioset.py --audioset-config-yaml-path src/configs/data_configs/audioset_config.yaml --src-audioset-csv-path data/dcase_2024/task_4/audioset_strong/src/audioset_train_strong.tsv --save-manifest-tsv-path data/dcase_2024/task_4/audioset_strong/metadata/audioset_strong_train.tsv --save-audio-dir data/dcase_2024/task_4/audioset_strong/audio/
