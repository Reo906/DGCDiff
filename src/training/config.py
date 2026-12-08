from pathlib import Path

import yaml


def load_config(path):
    with Path(path).expanduser().open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def save_config(config, path):
    with Path(path).open("w", encoding="utf-8") as file:
        yaml.safe_dump(config, file, sort_keys=False, allow_unicode=True)
