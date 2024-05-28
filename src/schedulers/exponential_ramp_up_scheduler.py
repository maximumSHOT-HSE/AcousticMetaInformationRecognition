import numpy as np
import torch


class ExponentialRampUpScheduler:
    
    def __init__(
        self,
        optimizer=None,
        ramp_up_steps=5000,
        start_annealing=10_000,
        max_steps=40_000,
        exp_factor=0.999,
        max_value=2,
        min_value=0
    ):
        super().__init__()
        self.optimizer = optimizer
        self.ramp_up_steps = ramp_up_steps
        self.start_annealing = start_annealing
        self.max_steps = max_steps
        self.current_step = 0
        self.exp_factor = exp_factor
        self.max_value = max_value
        self.min_value = min_value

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
        if self.current_step >= self.start_annealing:
            one_steps = self.current_step - self.start_annealing
            zero_steps = self.max_steps - self.start_annealing
            return max(self.min_value, np.cos(one_steps * np.pi / (2 * zero_steps)) * self.max_value)
        else:
            x = np.clip(self.current_step, 0, self.ramp_up_steps) / self.ramp_up_steps
            y = self.exp_factor * ((1 - x) ** 2)
            return np.exp(y) * self.max_value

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
