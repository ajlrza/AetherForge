​# hf-config-inspector 

hf-config-inspector is a focused pre-training data staging utility built around typed slots=True pipeline contracts (DatasetPipe). 

Instead of crashing when a single Hugging Face subset fails to load or has unexpected structure, it branches cleanly on config cardinality (0, 1, or multiple configs), applies column filtering per subset, and separates valid Dataset objects from failed/unlisted configs so ingestion issues are visible up front.

​Key Features

``​Multi-config discovery``: Automatically handles repos with zero, single, or multiple configs (falling back to the default config name when needed).

``​Fault-tolerant subset loading``: Captures failed configs in a separate unlisted quarantine list instead of aborting the entire ingestion run.

``​Typed stage contract``: Uses @dataclass(slots=True) (DatasetPipe) to pass loaded splits and failure records cleanly downstream.

​``Fast JSONL export``: Uses orjson to serialize processed records to newline-delimited JSON.


# Motivation
Whilst trying to build the training codebase
for fine-tuning Qwen, I thought that it takes a lot of time
and engineering effort to properly build one — where time is wasted
on data structures and implementing logic rather than managing
the training dynamics and hyperparameters. I decided to build
a generalized dataset utility tool instead for training or inferencing. Since, I faced
dataset loading errors, an inspector would do probe first instead of causing a runtime crash.
