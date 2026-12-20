import numpy as np

import torch, orjson, sys

from dataclasses import dataclass

from typing import Literal

from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer, 
    set_seed, 
    BitsAndBytesConfig,
    PreTrainedModel,
)

from transformers.tokenization_utils_tokenizers import TokenizersBackend
from transformers.trainer_utils import TrainOutput

from datasets.dataset_dict import Dataset, DatasetDict
from datasets.load import DatasetNotFoundError

from datasets import (
    get_dataset_config_names, 
    load_dataset,
    concatenate_datasets,
    get_dataset_default_config_name
)

from peft import (
    LoraConfig, 
    TaskType, 
    get_peft_model, 
    PeftModel, 
    PeftModelForCausalLM
)

from trl import (
    SFTTrainer,
    SFTConfig
)

@dataclass(slots=True)
class SFTInit:
    base_model: PreTrainedModel
    tokenizer: TokenizersBackend
    peft_model: PeftModel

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

def sft_model_init(
    model: str, 
    tokenizer: str, 
    adapter: str, 
    quantize_8: bool = False, 
    quantize_4: bool = False
) -> SFTInit | Literal[False]:

    if (quantize_8 and quantize_4):
        print("Cannot quantize with two formats at the same time")
        return False
        
    quantize_config: BitsAndBytesConfig = BitsAndBytesConfig(load_in_8bit=quantize_8, load_in_4bit=quantize_4)

    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(student, quantization_config=quantize_config, device_map="auto")
    tokenizer: TokenizersBackend = AutoTokenizer.from_pretrained(student)
    peft_model = get_peft_model(model, lora_config, adapter_name=adapter)

    return SFTModelsInit(
        base_model=model,
        tokenizer=tokenizer,
        peft_model=peft_model
    )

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
        ug_physics_datasets=datasets,
        ug_physics_unlisted=unlisted
        )

def sft_train(
    model: PreTrainedModel, 
    ds: Dataset, 
    tokenizer, 
    quantize=None,
    config: SFTConfig
):

    sft_trainer: SFTTrainer = SFTTrainer(
        model=student_model,
        args=config,
        train_dataset=ds
    )

    trained: TrainOutput = sft_trainer.train()

def generate(model, tokenizer, dataset, target_col: str, feat_cols: list):

    tokenizer.padding_side = "left"

    feat_col_dict = {}
    target_n_rows: int = 0
    target_col = dataset[target_col]
    target_n_rows = len(dataset[col])

    for col in feat_col:
        feat_col_dict[col] = dataset[col]

    results = []
    
    for start in range(0, n):

        target_rows = target_col[start:start + target_n_rows]
#        topics = topic_all[start:start + n]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=1024,   
                do_sample=False,                 
                pad_token_id=tokenizer.pad_token_id,
            )

        texts = tokenizer.batch_decode(
            out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True
        )

        for topic, problem, answer in zip(
            topic_all[start:start + n],
            prompts, 
            texts
        ):
            results.append({
                "topic": topic,
                "problem": problem,
                "answer": answer,         
            })

    tokenizer.padding_side = "right"     
   
    with open("results.json", "w", encoding="utf-8") as f:
        for row in results:
            f.write(orjson.dumps(row, ensure_ascii=False) + "\n")
