import yaml
import os


def load_config(path):

    if not os.path.exists(path):
        parent_path = os.path.join('..', path)
        if os.path.exists(parent_path):
            path = parent_path

    with open(path) as f:
        return yaml.safe_load(f)


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)