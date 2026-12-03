# Copyright 2026 The BenthicSage Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared helpers: JSON I/O, hashing and the benchmark configuration."""

import hashlib
import json
import os
from pathlib import Path

import yaml


REPO = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO / "configs/benchmark.yaml"
# Config keys that hold paths: relative paths are resolved against the repository root.
REPO_PATHS = ("taxonomy", "levels", "macro_classes", "label_maps", "frozen", "survey_regions")
# Raw-source keys that hold paths: relative paths are resolved against ``media_root``.
SOURCE_PATHS = ("root", "manifest", "license_table", "train_manifest", "val_manifest", "test_manifest")


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def expand(value):
    text = os.path.expandvars(str(value))
    if "$" in text:
        raise ValueError(f"Unset environment variable in config path: {value}")
    return Path(text).expanduser()


def load_config(path=DEFAULT_CONFIG):
    """The benchmark configuration with every path resolved.

    ``media_root`` is the dataset folder that all image paths are relative to (``BENTHIC_VLBENCH_ROOT``), and
    ``output_dir`` the benchmark folder inside it. Raw-source paths, used only to rebuild the records, are relative
    to ``media_root`` unless absolute.
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    config["path"] = Path(path)
    for key in REPO_PATHS:
        value = expand(config[key])
        config[key] = value if value.is_absolute() else REPO / value
    for key in ("media_root", "output_dir"):
        value = expand(config[key])
        config[key] = value if value.is_absolute() else Path.cwd() / value
    for section in config.get("sources", {}).values():
        for key in SOURCE_PATHS:
            if key in section:
                value = expand(section[key])
                section[key] = value if value.is_absolute() else config["media_root"] / value
    return config
