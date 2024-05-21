import numpy as np
import torch


class LinearIncPlateauDecScheduler:
    
    def __init__(self, optimizer=None, inc_steps=3_500, plateau_steps=20_000, dec_steps=4_000, peak_value=1e-3):
        super().__init__()
        self.optimizer = optimizer
        self.inc_steps = inc_steps
        self.plateau_steps = plateau_steps
        self.dec_steps = dec_steps
        self.peak_value = peak_value
        self.current_step = 0

    def get_step_num(self):
        return self.current_step

    def _initial_step(self):
        """Initialize step counts and performs a step"""
        if self.optimizer is not None:
            self.optimizer._step_count = 0
        self._step_count = 0
        self.step()

    def zero_grad(self):
        if self.optimizer is not None:
            self.optimizer.zero_grad()

    def _get_lr(self):
        if self.get_step_num() < self.inc_steps:
            return (self.get_step_num() / self.inc_steps) * self.peak_value
        elif self.get_step_num() < self.inc_steps + self.plateau_steps:
            return self.peak_value
        else:
            current_dec_steps = min(self.dec_steps, self.get_step_num() - self.inc_steps - self.plateau_steps)
            current_dec_steps /= self.dec_steps
            return self.peak_value - current_dec_steps * self.peak_value * 0.5

    def _set_lr(self, lr):
        if self.optimizer is not None:
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = lr

    def step(self, *args, **kwargs):
        self.current_step += 1
        lr = self._get_lr()
        self._set_lr(lr)

    def load_state_dict(self, state_dict):
        """Loads the schedulers state.

        Args:
            state_dict (dict): scheduler state. Should be an object returned
                from a call to :meth:`state_dict`.
        """
        self.__dict__.update(state_dict)
    
    def state_dict(self):
        """Returns the state of the scheduler as a :class:`dict`.

        It contains an entry for every variable in self.__dict__ which
        is not the optimizer.
        """
        return {key: value for key, value in self.__dict__.items() if key != 'optimizer'}
    
    def as_tensor(self, start=0, stop=100_000):
        lr_list = []
        for _ in range(start, stop):
            self.step_num += 1
            lr_list.append(self._get_lr())
        self.step_num = 0
        return torch.tensor(lr_list)
