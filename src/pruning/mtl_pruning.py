class MTLPruningMethod:

    _tensor_name: str

    def __call__(self, module, inputs):
        setattr(module, self._tensor_name, self.apply_mask(module))

    def apply_mask(self, module):
        assert self._tensor_name is not None, f"Module {module} has to be pruned"
        orig = getattr(module, self._tensor_name + "_orig")
        mask = getattr(module, self._tensor_name + "_mask_" + str(orig.task_id))
        pruned_tensor = mask.to(dtype=orig.dtype) * orig
        return pruned_tensor

    @classmethod
    def apply(cls, module, name, *args, **kwargs):

        # module already has to contains masks for each task

        def _get_composite_method(cls, module, name, *args, **kwargs):
            method = cls(*args, **kwargs)
            method._tensor_name = name
            return method

        method = _get_composite_method(cls, module, name, *args, **kwargs)

        orig = getattr(module, name)

        module.register_parameter(name + "_orig", orig)
        del module._parameters[name]

        setattr(module, name, method.apply_mask(module))
        module.register_forward_pre_hook(method)

        return method

    def remove(self, module):
        assert self._tensor_name is not None, f"Module {module} has to be pruned before pruning can be removed"

        weight = self.apply_mask(module)

        if hasattr(module, self._tensor_name):
            delattr(module, self._tensor_name)
            
        orig = module._parameters[self._tensor_name + "_orig"]
        orig.data = weight.data
        del module._parameters[self._tensor_name + "_orig"]
        
        buffer_names_to_delete = [
            name for name, buf in module._buffers.items()
            if name.startswith(self._tensor_name + "_mask_")
        ]
        for buf_name in buffer_names_to_delete:
            del module._buffers[buf_name]
        
        setattr(module, self._tensor_name, orig)


def mtl_unstructed(module, name):
    MTLPruningMethod.apply(module, name)
    return module
