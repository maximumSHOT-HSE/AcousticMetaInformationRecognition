from hydra.utils import instantiate
from nemo.core.config import hydra_runner
from pytorch_lightning.utilities.seed import seed_everything
from omegaconf import OmegaConf
from tqdm import tqdm


def get_trainer_and_model(cfg):
    trainer = instantiate(cfg.trainer)
    print("global_rank = ", trainer.global_rank)

    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    
    if model_cfg["train_dl"] is not None:
        for i, ds in enumerate(model_cfg["train_dl"]["dataset"]["datasets"]):
            if "sampler" in ds and ds["sampler"] is not None:
                ds["sampler"]["rank"] = trainer.global_rank
                ds["sampler"]["num_replicas"] = trainer.world_size

    model = instantiate(model_cfg)

    return trainer, model


@hydra_runner(
    config_path="configs/train_configs/vad",
    config_name="crnn"
)
def main(cfg):
    seed_everything(cfg.seed, True)
    trainer, model = get_trainer_and_model(cfg)
    trainer.fit(model=model)


if __name__ == "__main__":
    main()
