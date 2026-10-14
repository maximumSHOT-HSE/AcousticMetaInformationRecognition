"""Report wall-clock throughput, including data loading and validation."""
import time
import torch
from pytorch_lightning.callbacks import Callback


class SpeedMonitor(Callback):
    def __init__(self, every_n_steps=150):
        self.every_n_steps = every_n_steps

    def on_train_start(self, trainer, pl_module):
        self.step = trainer.global_step
        self.started = time.perf_counter()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        steps = trainer.global_step - self.step
        if steps < self.every_n_steps:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize(pl_module.device)
        now = time.perf_counter()
        rate = steps / (now - self.started)
        trainer.logger.log_metrics({
            "speed/optimizer_steps_per_second": rate,
            "speed/seconds_per_optimizer_step": 1 / rate,
        }, step=trainer.global_step)
        print(f"[speed] step={trainer.global_step} {rate:.4f} optimizer steps/s", flush=True)
        self.started, self.step = now, trainer.global_step
