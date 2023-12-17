def load_class_by_path(path):
    pieces = path.split(".")
    module_path = ".".join(pieces[:-1])
    class_name = pieces[-1]
    return getattr(__import__(module_path, fromlist=[class_name]), class_name)


def load_class_by_config(config):
    return load_class_by_path(config.class_name)(config)
