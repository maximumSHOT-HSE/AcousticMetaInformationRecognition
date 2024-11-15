#!/bin/bash

# python3 src/data/parse_tb_plot.py \
#     --tf-events-paths \
#         data/experiments/dcase_2024/task_14/mtl_kd_crnn/soft.10_sec/crnn.soft.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704352.cn-011.176182.0 \
#         data/experiments/dcase_2024/task_14/mtl_kd_crnn/hard.10_sec/crnn.hard.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704352.cn-019.62050.0 \
#         data/experiments/dcase_2024/task_14/mtl_kd_crnn/nash.10_sec/crnn.nash.asc_from_passt.sed_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704352.cn-016.87996.0 \
#     --exp-names \
#         "SOFT MTL (tiny)" \
#         "HARD MTL (tiny)" \
#         "NASH MTL (tiny)" \
#     --colors \
#         blue \
#         green \
#         orange \
#     --save-png-path \
#         mtl_kd.all.64.png ;


# python3 src/data/parse_tb_plot.py \
#     --tf-events-paths \
#         data/experiments/dcase_2024/task_14/mtl_kd_crnn/soft.10_sec/crnn.soft.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725667027.cn-006.14866.0 \
#         data/experiments/dcase_2024/task_14/mtl_kd_crnn/hard.10_sec/crnn.hard.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725667298.cn-028.74441.0 \
#         data/experiments/dcase_2024/task_14/mtl_kd_crnn/nash.10_sec/crnn.nash.asc_from_passt.sed_from_cpjku.init_from_asc.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725667298.cn-028.74769.0 \
#     --exp-names \
#         "SOFT MTL (small)" \
#         "HARD MTL (small)" \
#         "NASH MTL (small)" \
#     --colors \
#         blue \
#         green \
#         orange \
#     --save-png-path \
#         mtl_kd.all.64_128.png ;


python3 src/data/parse_tb_plot.py \
    --tf-events-paths \
        data/experiments/dcase_2024/task_1/passt.10_sec/passt/split100/logs/PASST/version_2/events.out.tfevents.1725419626.cn-008.84659.0 \
        data/experiments/dcase_2024/task_1/passt.10_sec/passt_b_f128_p16_s16_ap_459/split100/logs/PASST/version_1/events.out.tfevents.1725419731.cn-013.104235.0 \
        data/experiments/dcase_2024/task_1/passt.10_sec/passt_l_kd_p16_128_ap47/split100/logs/PASST/version_1/events.out.tfevents.1725419758.cn-028.58640.0 \
        data/experiments/dcase_2024/task_1/passt.10_sec/passt_s_swa_p16_128_ap476/split100/logs/PASST/version_1/events.out.tfevents.1725419792.cn-028.59532.0 \
        data/experiments/dcase_2024/task_1/passt.10_sec/passt_u600_f128_p16_s16_ap_460/split100/logs/PASST/version_1/events.out.tfevents.1725419827.cn-029.90435.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/single_task/asc_from_passt.10_sec.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725663534.cn-007.212914.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/single_task/asc_from_passt.10_sec.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704000.cn-020.39417.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/single_task/sed_from_cpjku.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_CPJKU/version_0/events.out.tfevents.1725749251.cn-025.117175.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/single_task/sed_from_cpjku.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_CPJKU/version_0/events.out.tfevents.1725749251.cn-025.117174.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/soft.10_sec/crnn.soft.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725667027.cn-006.14866.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/soft.10_sec/crnn.soft.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704352.cn-011.176182.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/hard.10_sec/crnn.hard.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725667298.cn-028.74441.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/hard.10_sec/crnn.hard.asc_0.5_from_passt.sed_0.5_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704352.cn-019.62050.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/nash.10_sec/crnn.nash.asc_from_passt.sed_from_cpjku.init_from_asc.relu_norm/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725667298.cn-028.74769.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/nash.10_sec/crnn.nash.asc_from_passt.sed_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725704352.cn-016.87996.0 \
        data/experiments/dcase_2024/task_14/mtl_kd_crnn/nash.1_sec/crnn.nash.asc_from_passt.sed_from_cpjku.init_from_asc.relu_norm.sed_64/logs/MTL_CRNN_DISTILLED_FROM_PASST_AND_CPJKU/version_0/events.out.tfevents.1725733704.cn-002.24872.0 \
    --exp-names \
        passt_s_kd_p16_128_ap486 \
        passt_b_f128_p16_s16_ap_459 \
        passt_l_kd_p16_128_ap47 \
        passt_s_swa_p16_128_ap476 \
        passt_u600_f128_p16_s16_ap_460 \
        crnn.asc.64_128 \
        crnn.asc.64 \
        crnn.sed.64_128 \
        crnn.sed.64 \
        crnn.mtl.soft.64_128 \
        crnn.mtl.soft.64 \
        crnn.mtl.hard.64_128 \
        crnn.mtl.hard.64 \
        crnn.mtl.nash.64_128 \
        crnn.mtl.nash.64 \
        crnn.mtl.nash.64.1_sec \
    --colors \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
        green \
    --save-png-path \
        mtl_kd.all.png ;
