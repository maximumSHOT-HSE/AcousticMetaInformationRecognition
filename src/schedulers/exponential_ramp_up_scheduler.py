import numpy as np


class ExponentialRampUpScheduler:
    
    def __init__(self, ramp_up_steps: int, exp_factor: float, max_value: float):
        super().__init__()
        self.ramp_up_steps = ramp_up_steps
        self.current_step = 0
        self.exp_factor = exp_factor
        self.max_value = max_value
    
    def step(self):
        self.current_step += 1
        
    def get_value(self):
        x = np.clip(self.current_step, 0, self.ramp_up_steps) / self.ramp_up_steps
        y = self.exp_factor * ((1 - x) ** 2)
        return np.exp(y) * self.max_value
