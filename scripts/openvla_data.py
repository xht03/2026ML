"""Read local RLDS datasets with the action bins used by the base model."""
from pathlib import Path
import copy
import json

import tensorflow_datasets as tfds
from prismatic.vla.datasets import RLDSDataset


def local_bridge_builder(name, data_dir=None, **kwargs):
    if name == "bridge_subset":
        root = Path(data_dir) / name
        for version in ("0.2.0", "0.1.0"):
            if (root / version / "dataset_info.json").is_file():
                return tfds.builder_from_directory(str(root / version))
        raise FileNotFoundError(f"No prepared Bridge subset in {root}")
    return original_builder(name, data_dir=data_dir, **kwargs)


original_builder = tfds.builder
tfds.builder = local_bridge_builder


class FixedActionBinsDataset(RLDSDataset):
    def __init__(self, *args, base_config=None, norm_key="bridge_orig", **kwargs):
        self.base_statistics = None
        if base_config is not None:
            with open(base_config, encoding="utf-8") as f:
                self.base_statistics = json.load(f)["norm_stats"][norm_key]
        super().__init__(*args, **kwargs)

    def make_dataset(self, config):
        if self.base_statistics is not None:
            for dataset in config["dataset_kwargs_list"]:
                statistics = copy.deepcopy(self.base_statistics)
                counts_file = Path(dataset["data_dir"]) / "sample_counts.json"
                with counts_file.open(encoding="utf-8") as f:
                    counts = json.load(f)["train" if config["train"] else "val"]
                statistics["num_trajectories"] = counts["trajectories"]
                statistics["num_transitions"] = counts["transitions"]
                dataset["dataset_statistics"] = statistics
        return super().make_dataset(config)
