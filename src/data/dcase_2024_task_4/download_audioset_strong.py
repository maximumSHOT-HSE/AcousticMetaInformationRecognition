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


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-audioset-tsv-path", type=str, required=True)
    parser.add_argument("--save-audio-dir", type=str, required=True)
    parser.add_argument("--n-threads", type=int, required=False, default=multiprocessing.cpu_count())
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
    print("DONE", filename)


def main(args):
    # https://github.com/turpaultn/DESED/blob/master/desed/desed/download.py

    src_df = pd.read_csv(args.src_audioset_tsv_path, sep="\t")
    
    print(src_df)

    filenames = set([row["filename"] for row in tqdm(src_df.iloc, total=len(src_df)) if not os.path.exists(os.path.join(args.save_audio_dir, row["filename"]))])
    filenames = list(sorted(filenames))
    print(len(filenames))

    with tempfile.TemporaryDirectory() as tmpdirname, multiprocessing.Pool(args.n_threads) as pool:
        params = [(filename, args.save_audio_dir, tmpdirname) for filename in filenames]
        pool.map(download_sample, params)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)

# python3 src/data/dcase_2024_task_4/download_audioset.py --audioset-config-yaml-path src/configs/data_configs/audioset_config.yaml --src-audioset-csv-path data/dcase_2024/task_4/audioset_strong/src/audioset_train_strong.tsv --save-manifest-tsv-path data/dcase_2024/task_4/audioset_strong/metadata/audioset_strong_train.tsv --save-audio-dir data/dcase_2024/task_4/audioset_strong/audio/
