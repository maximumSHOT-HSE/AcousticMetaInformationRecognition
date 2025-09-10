import torch
import torch.nn as nn


# def set_task_id_forward_pre_hook(module, input):
    


class MTL_Model(nn.Module):

    def __init__(
        self,
        common: dict,
        task_specific: list
    ):
        super().__init__()
        self.common = common
        self.task_specific = task_specific
        self.task_id = 0
    
    def set_task_id(self, task_id: int = 0):  
        # important for mtl pruning
        # call before forward for correct work of forward_pre_hooks
        self.task_id = task_id
        for name, param in self.named_parameters():
            setattr(param, "task_id", task_id)

    def forward(self, task_id=None, *args, **kwargs) -> torch.tensor:
        """
        x: tensor of shape [batch_size, C, T, F]
        """
        common_output = self.common(*args, **kwargs)  # dict
        kwargs.update(common_output)
        if task_id is not None:
            return self.task_specific[task_id](*args, **kwargs) if task_id < len(self.task_specific) else None
        return [
            task_model(*args, **kwargs)
            for task_model in self.task_specific
        ]

    def prepare_input_data(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].prepare_input_data(*args, **kwargs)

    def calculate_loss(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].calculate_loss(*args, **kwargs)

    def validate(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].validate(*args, **kwargs)
    
    def predict(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].predict(*args, **kwargs)

    def collect_validation_metrics(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].collect_validation_metrics(*args, **kwargs)

    def calculate_distillation_loss(self, task_id, *args, **kwargs):
        return self.task_specific[task_id].calculate_distillation_loss(*args, **kwargs)

    def get_task_ids_by_class_type(self, class_type):
        return [i for i, model in enumerate(self.task_specific) if isinstance(model, class_type)]

    def post_process_predictions(self, predictions: list, datasets: list, *args, **kwargs):
        assert len(self.task_specific) == len(datasets)
        for i, (head, dataset) in enumerate(zip(self.task_specific, datasets)):
            head.post_process_predictions(
                dataset_id=i,
                dataset=dataset,
                predictions=[p.get(i) for p in predictions if i in p], *args, **kwargs
            )

    def get_shared_parameters(self):
        return self.common.parameters()
