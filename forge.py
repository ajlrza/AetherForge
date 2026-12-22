import numpy as np

import torch, orjson, sys

from dataclasses import dataclass

from typing import Literal

from datasets.dataset_dict import Dataset, DatasetDict
from datasets.load import DatasetNotFoundError

from datasets import (
    get_dataset_config_names, 
    load_dataset,
    concatenate_datasets,
    get_dataset_default_config_name
)

@dataclass(slots=True)
class DatasetPipe:
    datasets: list[Dataset]
    unlisted: list[DatasetNotFoundError]

def _memory_cleaner(to_clean: list) -> None:

    if len(to_clean) > 1:
        for object in to_clean:
            del object

    del to_clean[0]

    torch.cuda.empty_cache()

    for i in range(torch.cuda.device_count()):

        device_name: str = torch.cuda.get_device_name(i)
        free_mem, total_mem = torch.cuda.mem_get_info(i)

        used_mem: int = total_mem - free_mem
        allocated: int = torch.cuda.memory_allocated(i)

        reserved: int = torch.cuda.memory_reserved(i)
        to_gb: float = lambda b: b / (1024 ** 3)
        
        print(f"GPU {i}: {device_name}")
        print(f"Memory Used : {to_gb(used_mem):.2f} GB / {to_gb(total_mem):.2f} GB")
        print(f"Memory Allocated   : {to_gb(allocated):.2f} GB")
        print(f"Memory Reserved    : {to_gb(reserved):.2f} GB\n")

    return

def _config_iter(dataset_repo: str, configs: list[str], cols_remove: list[str) -> list[Dataset] | tuple[list[Dataset], list[DatasetNotFoundError]]:

    datasets: list[Dataset] = []
    unlisted: list[DatasetNotFoundError] = []
    
    for config in configs:

        try:
    
            loaded_ds: DatasetDict | DatasetNotFoundError = load_dataset(dataset_repo, config, None)
    
            train_ds: Dataset = strip_ds.remove_columns(cols_remove)
            #WIP generalized pre-process 
            datasets.append(train_ds)
    
        except Exception as e:
    
            print(e)
            unlisted.append(config)

    return (datasets, unlisted)

def dataset_pipeline(dataset_repo: str) -> DatasetPipe | Literal[False]:

    configs: list[str] = get_dataset_config_names(dataset_repo)    
    datasets: list[Dataset] | Dataset = []
    unlisted: list[DatasetNotFoundError] = []

    if len(configs) == 0:

        config_name: str | None = get_dataset_default_config_name(dataset_repo)

        if (config_name == None):
            return False

        datasets: Dataset = load_dataset(dataset_repo, config_name)

    elif len(configs) == 1:
        datasets: Dataset = load_dataset(dataset_repo, configs[0])

    else:

        iterated_configs = _config_iter(dataset_repo, configs)

        if isinstance(iterated_configs, tuple):
            datasets, unlisted = iterated_configs
        elif isinstance(iterated_configs, list):
            datasets = iterated_configs

    return DatasetPipe(
        datasets=datasets,
        unlisted=unlisted
        )
     
   
    with open("results.json", "w", encoding="utf-8") as f:
        for row in results:
            f.write(orjson.dumps(row, ensure_ascii=False) + "\n")
