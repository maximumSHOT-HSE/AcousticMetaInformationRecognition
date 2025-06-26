import client_lib
import argparse
import json
from omegaconf import OmegaConf
import os
from pydantic.utils import deep_update


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-config-yaml", type=str, required=True)
    parser.add_argument("--override-config-yaml", type=str, required=False, default=None)
    parser.add_argument("--exp-dir", type=str, required=True)
    parser.add_argument("--script-path", type=str, required=False, default="train.py")
    parser.add_argument("--desc", type=str, required=False, default="")
    return parser.parse_args()


def main(args):
    base_cfg = OmegaConf.to_container(OmegaConf.load(args.base_config_yaml), resolve=False)
    if args.override_config_yaml is not None:
        override_cfg = OmegaConf.to_container(OmegaConf.load(args.override_config_yaml), resolve=False)
        base_cfg = deep_update(base_cfg, override_cfg)

    base_cfg["exp_dir"] = os.path.abspath(args.exp_dir)
    base_cfg["model"]["exp_dir"] = os.path.abspath(args.exp_dir)
    base_cfg["trainer"]["logger"]["save_dir"] = os.path.abspath(os.path.join(
        args.exp_dir,
        base_cfg["trainer"]["logger"]["save_dir"]
    ))
    for cb in base_cfg["trainer"]["callbacks"]:
        if cb["_target_"] == "pytorch_lightning.callbacks.ModelCheckpoint":
            cb["dirpath"] = os.path.abspath(os.path.join(
                args.exp_dir,
                cb["dirpath"]
            ))

    os.makedirs(args.exp_dir, exist_ok=True)
    config_path = os.path.join(args.exp_dir, "config.yaml")
    OmegaConf.save(base_cfg, config_path)

    repo_path = os.path.dirname(__file__)
    script = os.path.join(repo_path, "local_rank.py") + " " + \
        os.path.join(repo_path, args.script_path) + " " + \
        f"-cp {os.path.dirname(config_path)} -cn {os.path.basename(config_path)}"

    cfg = OmegaConf.load(config_path)

    job = client_lib.Job(
        base_image="cr.ai.cloud.ru/daa7ce76-3b13-4d5f-bc61-f3d47c8808f5/nemo-custom-1.20:test-greedy-inference-v1.2-for-h100-v3",
        script=script,
        n_workers=cfg.trainer.num_nodes,
        flags={},
        preflight_check=False,
        in_communal_cluster=False,
        env_variables={
            "PYTHONPATH": repo_path,
            "PYTHONIOENCODING": "utf-8",
            "LC_ALL": "en_US.UTF-8",
            "TF_CUDNN_USE_AUTOTUNE": 0,
            "PL_IN_DDP_SUBPROCESS": 1,
            "NUMBA_CACHE_DIR": "/home/jovyan/.cache/numba",
            "TRANSFORMERS_CACHE": "/home/jovyan/.cache/huggingface",
            "HYDRA_FULL_ERROR": 1,
        },
        job_desc=args.desc + " | " + args.script_path + " | " + cfg.submit.user_name + " " + cfg.submit.exp_name + " #gigachat.audio #prod",
        instance_type=f'a100plus.{cfg.trainer.gpus}gpu.80vG.{cfg.trainer.gpus * 12}C.{cfg.trainer.gpus * 182}G',
        type="pytorch2",
        region="SR008",
        elastic_min_workers=cfg.trainer.num_nodes,
        elastic_max_workers=cfg.trainer.num_nodes,
        pytorch_use_env=True,
    )

    message = job.submit()
    with open(os.path.join(args.exp_dir, "submit.log"), "w") as fd:
        fd.write(message)

    print(message)


if __name__ == "__main__":
    args = parse_args()
    print(json.dumps(vars(args), indent=2))
    main(args)
