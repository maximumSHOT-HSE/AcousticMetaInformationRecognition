#!/bin/bash

export PYTHONPATH=$PYTHONPATH:/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/:/home/ezhemchuzhina/mks/EfficientAT/:/home/ezhemchuzhina/mks/cvxpy
export SED_DATA_ROOT_DIR=/home/ezhemchuzhina/mks/AcousticMetaInformationRecognition/data/dcase_2024/task_4/

cd $SED_DATA_ROOT_DIR

python3 ../../../src/data/dcase_2024_task_4/generate_mixtures.py \
    --splitted-dir desed_v3/splitted/train/audioset_strong/ \
    --save-dir desed_v3/mix/train/audioset_strong \
    --n-samples 100000 ;

python3 ../../../src/data/dcase_2024_task_4/generate_mixtures.py \
    --splitted-dir desed_v3/splitted/validation/ \
    --save-dir desed_v3/mix/validation \
    --n-samples 20000 ;
