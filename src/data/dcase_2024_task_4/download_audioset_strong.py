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
    parser.add_argument("--audioset-config-yaml-path", type=str, required=True)
    parser.add_argument("--src-audioset-csv-path", type=str, required=True)
    parser.add_argument("--save-manifest-tsv-path", type=str, required=True)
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

    audioset_cfg = OmegaConf.load(args.audioset_config_yaml_path)
    audioset_df = pd.read_csv(args.src_audioset_csv_path, sep="\t")

    code_to_label_name = {}
    for label_name, codes in audioset_cfg.label_name_to_codes.items():
        if codes is None:
            continue
        for code in codes:
            code_to_label_name[code] = label_name

    tgt_data_dict = defaultdict(list)
    segment_ids = set()
    for row in tqdm(audioset_df.iloc, total=len(audioset_df)):
        row_code = row["label"]
        if row_code in code_to_label_name:
            row_label = code_to_label_name[row_code]
            if row_label != "Speech":
                segment_ids.add(row["segment_id"])

    for row in tqdm(audioset_df.iloc, total=len(audioset_df)):
        row_code = row["label"]
        if row_code in code_to_label_name:
            row_label = code_to_label_name[row_code]
            if row["segment_id"] in segment_ids:
                splitted = row["segment_id"].split("_")
                query_id = "_".join(splitted[:-1])
                sec = float(splitted[-1]) / 1e3
                tgt_data_dict["filename"].append(f"Y{query_id}_{sec}_{sec + 10}.wav")
                tgt_data_dict["onset"].append(row["start_time_seconds"])
                tgt_data_dict["offset"].append(row["end_time_seconds"])
                tgt_data_dict["event_label"].append(row_label)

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
