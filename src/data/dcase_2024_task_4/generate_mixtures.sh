#!/bin/bash

python3 src/data/dcase_2024_task_4/generate_mixtures.py \
    --splitted-dir data/dcase_2024/task_4/desed_v3/splitted/train/audioset_strong/ \
    --save-dir data/dcase_2024/task_4/desed_v3/mix/train/audioset_strong \
    --n-samples 10 ;
