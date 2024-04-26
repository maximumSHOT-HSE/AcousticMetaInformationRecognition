from copy import deepcopy


def load_class_by_path(path):
    pieces = path.split(".")
    module_path = ".".join(pieces[:-1])
    class_name = pieces[-1]
    return getattr(__import__(module_path, fromlist=[class_name]), class_name)


def load_class_by_config(config):
    return load_class_by_path(config.class_name)(config)


def load_class_by_args(config, add_args={}):
    args = {k: v for k, v in config.items() if k != "class_name"}
    for k, v in add_args.items():
        args[k] = v
    return load_class_by_path(config.class_name)(**args)
