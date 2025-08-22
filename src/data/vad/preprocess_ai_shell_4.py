"""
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
import soundfile as sf
import librosa
import soundfile as sf
from collections import defaultdict
from textgrid import TextGrid


def get_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    parser.add_argument("--sr", type=int, required=False, default=16_000)
    parser.add_argument("--sub-type", type=str, required=False, default="PCM_16")
    parser.add_argument("--window-sec", type=float, required=False, default=15.0)
    parser.add_argument("--audio-dir-name", type=str, required=False, default="flac")
    parser.add_argument("--text-grid-dir-name", type=str, required=False, default="TextGrid")
    return parser


def parse_args():
    return get_parser().parse_args()


def parse_text_grid(text_grid_path):
    tg = TextGrid.fromFile(text_grid_path)
    segs = []
    for tier in tg:
        for seg in tier:
            if seg.mark:
                segs.append({"start": seg.minTime, "end": seg.maxTime})

    segs.sort(key=lambda x: [x["end"], -x["start"]])

    st = []
    for s in segs:
        assert s["start"] <= s["end"]
        l = s["start"]
        while len(st) > 0 and st[-1]["end"] >= l:
            l = min(l, st[-1]["start"])
            st.pop()
        
        st.append({"start": l, "end": s["end"]})

    for j, s in enumerate(st):
        assert s["start"] <= s["end"]
        if j + 1 < len(st):
            assert st[j]["end"] < st[j + 1]["start"]

    return st


def main(args):
    audio_dir = os.path.join(args.dir, args.audio_dir_name)
    text_grid_dir = os.path.join(args.dir, args.text_grid_dir_name)
    wavs_dir = os.path.join(args.dir, "wavs")
    save_manifest_path = os.path.join(args.dir, "manifest.tsv")

    os.makedirs(wavs_dir, exist_ok=True)

    file_id_to_audio_path = {
        os.path.splitext(f)[0]: os.path.abspath(os.path.join(audio_dir, f))
        for f in os.listdir(audio_dir)
    }
    
    file_id_to_text_grid_path = {
        os.path.splitext(f)[0]: os.path.abspath(os.path.join(text_grid_dir, f))
        for f in os.listdir(text_grid_dir) if f.endswith(".TextGrid")
    }
    
    file_ids = set(file_id_to_audio_path.keys()) & set(file_id_to_text_grid_path.keys())
    
    window_frames = round(args.window_sec * args.sr)

    data = defaultdict(list)

    for file_id in tqdm(file_ids, total=len(file_ids)):

        audio_path = file_id_to_audio_path[file_id]
        text_grid_path = file_id_to_text_grid_path[file_id]

        segs = parse_text_grid(text_grid_path)
        n_segs = len(segs)
        
        segs_ptr = 0

        wav, sr = librosa.load(audio_path, sr=args.sr)
        wav_frames = len(wav)
        for l in range(0, wav_frames, window_frames):
            r = min(wav_frames, l + window_frames)
            l_sec = round(l / args.sr, 2)
            r_sec = round(r / args.sr, 2)
            
            save_path = os.path.join(wavs_dir, f"{file_id}.{l_sec}.{r_sec}.wav")
            sf.write(save_path, wav[l: r], args.sr, subtype=args.sub_type)

            data["wav_path"].append(os.path.abspath(save_path))
            data["duration"].append((r - l) / args.sr)
            speech_timings = []

            while segs_ptr < n_segs and segs[segs_ptr]["end"] <= l_sec:
                segs_ptr += 1

            while segs_ptr < n_segs:
                if segs[segs_ptr]["start"] >= r_sec:
                    break

                speech_timings.append({
                    "start": max(l_sec, segs[segs_ptr]["start"]) - l_sec,
                    "end": min(r_sec, segs[segs_ptr]["end"]) - l_sec
                })
                
                if segs[segs_ptr]["end"] > r_sec:
                    break
                
                segs_ptr += 1
                
            data["speech_timings"].append(speech_timings)

    df = pd.DataFrame.from_dict(data)
    print(df)
    print(df.iloc[0])
    df.to_csv(save_manifest_path, sep="\t", index=False)
    


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
