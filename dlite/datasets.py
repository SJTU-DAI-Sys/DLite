"""Dataset loaders for DLite evaluation benchmarks."""

from __future__ import annotations

import json
import random
from pathlib import Path

SHORT_TEXT_SAMPLE_COUNTS = {
    "gsm8k": 128,
    "math500": 128,
    "humaneval": 164,
    "mbpp": 128,
    "livecodebench": 128,
    "mt-bench": 80,
    "alpaca": 128,
}


def _load_livecodebench():
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    files = [
        hf_hub_download(
            repo_id="livecodebench/code_generation_lite",
            filename=f"test{suffix}.jsonl",
            repo_type="dataset",
        )
        for suffix in ("", "2", "3", "4", "5", "6")
    ]
    return load_dataset("json", data_files={"test": files})["test"]


def _format_livecodebench(row):
    system = (
        "You are an expert Python programmer. You will be given a question "
        "(problem specification) and will generate a correct Python program that "
        "matches the specification and passes all tests. You will NOT return "
        "anything except for the program"
    )
    if row.get("starter_code"):
        format_message = "### Format: Use the following code structure:"
        code = f"```python\n{row['starter_code']}\n```"
    else:
        format_message = "### Format: Write your code in the following format:"
        code = "```python\n# YOUR CODE HERE\n```"
    return (
        f"{system}\n\n### Question:\n{row['question_content']}\n\n"
        f"{format_message}\n{code}\n\n"
        "### Answer: (use the provided format with backticks)"
    )


def _load_short_dataset(name: str):
    from datasets import load_dataset

    if name == "gsm8k":
        data = load_dataset("openai/gsm8k", "main", split="test")
        return [
            {
                "turns": [
                    f"{row['question']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
                ]
            }
            for row in data
        ]
    if name == "math500":
        data = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [
            {
                "turns": [
                    f"{row['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
                ]
            }
            for row in data
        ]
    if name == "aime25":
        data = load_dataset("MathArena/aime_2025", split="train")
        return [
            {
                "turns": [
                    f"{row['problem']}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
                ]
            }
            for row in data
        ]
    if name == "humaneval":
        data = load_dataset("openai/openai_humaneval", split="test")
        return [
            {
                "turns": [
                    "Write a solution to the following problem and make sure that it passes the tests:\n```python\n"
                    + row["prompt"]
                    + "\n```"
                ]
            }
            for row in data
        ]
    if name == "mbpp":
        data = load_dataset("google-research-datasets/mbpp", "sanitized", split="test")
        return [{"turns": [row["prompt"]]} for row in data]
    if name == "livecodebench":
        return [
            {"turns": [_format_livecodebench(row)]} for row in _load_livecodebench()
        ]
    if name == "mt-bench":
        data = load_dataset("HuggingFaceH4/mt_bench_prompts", split="train")
        return [{"turns": list(row["prompt"])} for row in data]
    if name == "alpaca":
        data = load_dataset("tatsu-lab/alpaca", split="train")
        return [
            {
                "turns": [
                    f"{row['instruction']}\n\nInput:\n{row['input']}"
                    if row["input"]
                    else row["instruction"]
                ]
            }
            for row in data
        ]
    raise ValueError(f"Unsupported short-text dataset: {name}")


def _resolve_dataset_path(name: str, dataset_path_file: Path | None) -> Path:
    direct = Path(name)
    if direct.exists():
        return direct
    if dataset_path_file is None:
        raise ValueError(f"Dataset {name!r} requires --dataset-path-file")
    paths = json.loads(dataset_path_file.read_text(encoding="utf-8"))
    if name not in paths:
        raise KeyError(f"Dataset {name!r} is missing from {dataset_path_file}")
    return Path(paths[name])


def _load_long_dataset(name: str, dataset_path_file: Path | None):
    path = _resolve_dataset_path(name, dataset_path_file)
    if path.suffix == ".jsonl":
        serialized = path.read_text(encoding="utf-8")
        if serialized.lstrip("\ufeff").lstrip().startswith("["):
            rows = json.loads(serialized)
        else:
            rows = [
                json.loads(line) for line in serialized.splitlines() if line.strip()
            ]
    elif path.suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported long-text dataset file: {path}")
    return [
        {"turns": [f"{row['context']}\n\nQuestion: {row['question']}"]} for row in rows
    ]


def load_dataset_records(
    *,
    dataset: str | None,
    prompts: Path | None,
    dataset_path_file: Path | None,
    max_samples: int | None,
):
    if prompts is not None:
        with prompts.open(encoding="utf-8") as handle:
            records = []
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row.get("image") or row.get("images"):
                        raise ValueError("This benchmark accepts text inputs; image evaluation requires a vision-aware entrypoint.")
                    if row.get("turns"):
                        records.append(row)
                    elif "prompt" in row:
                        records.append({**row, "turns": [row["prompt"]]})
                    else:
                        messages = row["messages"]
                        records.append({**row, "messages": messages[:-1], "turns": [messages[-1]["content"]]})
        dataset_name = prompts.stem
    elif dataset in SHORT_TEXT_SAMPLE_COUNTS:
        dataset_name = str(dataset)
        records = _load_short_dataset(dataset_name)
        if max_samples is None:
            max_samples = SHORT_TEXT_SAMPLE_COUNTS[dataset_name]
    elif dataset and dataset.startswith("longbench_v2_"):
        dataset_name = dataset
        records = _load_long_dataset(dataset_name, dataset_path_file)
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}")
    if max_samples is not None and len(records) > max_samples:
        indices = list(range(len(records)))
        random.Random(0).shuffle(indices)
        records = [records[index] for index in indices[:max_samples]]
    return dataset_name, records
