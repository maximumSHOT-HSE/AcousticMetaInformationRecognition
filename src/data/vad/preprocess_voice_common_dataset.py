"""
Dataset was downloaded from https://huggingface.co/datasets/mozilla-foundation/common_voice_17_0
Words presense annotation was downloaded from https://github.com/snakers4/silero-vad/tree/master/datasets
Initially, directory with dataset looks like:

common_voice_17_0_en.invalidated.tsv
common_voice_17_0_en.other.tsv
common_voice_17_0_en.test.tsv
common_voice_17_0_en.train.tsv
common_voice_17_0_en.validated.tsv
common_voice_17_0_en.validation.tsv
common_voice.feather

1. 16-bit precision (PCM_16)
2. 16 kHz
3. wav
4. duration
5. labels for speech timings
6. wav exist
7. filter out too long (> 20 sec samples)

"""

import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import json
import sys
import argparse
from pandarallel import pandarallel
pandarallel.initialize(nb_workers=8, progress_bar=True)
import matplotlib.pyplot as plt
import seaborn as sns
from pydub import AudioSegment
import soundfile as sf
import librosa


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--sr", type=int, required=False, default=16_000)
    parser.add_argument("--sub-type", type=str, required=False, default="PCM_16")
    parser.add_argument("--max-duration", type=float, required=False, default=20.0)
    return parser


def parse_args():
    return get_parser().parse_args()


def mp3_to_wav(df, dir, sr, sub_type):
    
    def F(row):
        src_path = row["path"]
        rel_path = os.path.relpath(src_path, os.path.dirname(os.path.dirname(os.path.dirname(src_path))))
        
        tgt_path = os.path.join(dir, "wavs", rel_path)
        tgt_path = os.path.splitext(tgt_path)[0] + ".wav"
        tgt_path = os.path.abspath(tgt_path)

        os.makedirs(os.path.dirname(tgt_path), exist_ok=True)
        
        audio = AudioSegment.from_file(src_path)
        audio = audio.set_frame_rate(sr)
        audio.export(tgt_path, format="wav")
        
        data, sampling_rate = sf.read(tgt_path)
        sf.write(tgt_path, data, sampling_rate, subtype=sub_type)

        return tgt_path

    df["wav_path"] = df.parallel_apply(F, axis=1)
    
    return df


def preprocess(df, dir, labels_df, max_duration):
    df = df[df.parallel_apply(lambda x: os.path.exists(x["path"]), axis=1)]
    df = mp3_to_wav(df, dir, args.sr, args.sub_type)
    print(df)
    print(df.iloc[-1])
    print(df.iloc[-1]["wav_path"])
    
    fid_to_row = {os.path.splitext(row["audio_path"])[0]: row for row in tqdm(labels_df.iloc, total=len(labels_df))}
    
    print("=" * 100)
    print(df)
    print(df.iloc[0])
    
    df = df[df.parallel_apply(lambda x: os.path.splitext(os.path.basename(x["wav_path"]))[0] in fid_to_row, axis=1)]
    df["speech_timings"] = df.parallel_apply(lambda x: fid_to_row[os.path.splitext(os.path.basename(x["wav_path"]))[0]]["speech_timings"], axis=1)
    
    df["duration"] = df.parallel_apply(lambda x: librosa.get_duration(path=x["wav_path"]), axis=1)

    df = df[df.parallel_apply(lambda x: x["duration"] <= max_duration, axis=1)]

    print("=" * 100)
    print(df)
    print(df.iloc[0])
    
    return df


def main(args):
    labels_df = pd.read_feather(os.path.join(args.dir, "common_voice.ru.en.fr.de.feather"))
    
    df_validation = pd.read_csv(os.path.join(args.dir, "common_voice_17_0_en.validation.tsv"), sep="\t")
    df_validation = preprocess(df_validation, args.dir, labels_df, args.max_duration)
    df_validation.to_csv(os.path.join(args.dir, "common_voice_17_0_en.validation.preprocessed.tsv"), sep="\t", index=False)

#df_train = pd.read_csv(os.path.join(args.dir, "common_voice_17_0_en.train.preprocessed.backup.tsv"), sep="\t")
#    df_train = preprocess(df_train, args.dir, labels_df, args.max_duration)
#   df_train.to_csv(os.path.join(args.dir, "common_voice_17_0_en.train.preprocessed.tsv"), sep="\t", index=False)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
