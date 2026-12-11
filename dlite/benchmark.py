"""Reproducible target-vs-DLite benchmark for standard evaluation datasets."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import DynamicCache

from .datasets import SHORT_TEXT_SAMPLE_COUNTS, load_dataset_records
from .engine import DLiteEngine, render_messages
from .modeling.kv_cache import make_target_cache
from .utils import sample_logits


def _cuda_time(device: torch.device) -> float:
    import time

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _new_target_cache(target):
    try:
        return DynamicCache(config=target.config)
    except TypeError:
        return DynamicCache()


def _sample(logits: torch.Tensor, temperature: float, top_p: float = 1.0) -> torch.Tensor:
    return sample_logits(logits, temperature, top_p)


@torch.inference_mode()
def target_generate(
    target, input_ids, max_new_tokens, stop_token_ids, temperature,
    preallocate_kv_cache=False,
    top_p=1.0,
):
    batch_size = input_ids.shape[0]
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    positions = torch.arange(max_length, device=input_ids.device).unsqueeze(0)
    positions = positions.expand(batch_size, -1)
    cache = (
        make_target_cache(target, max_length)
        if preallocate_kv_cache else _new_target_cache(target)
    )
    output = target(
        input_ids,
        position_ids=positions[:, :num_input_tokens],
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=False,
    )
    next_token = _sample(output.logits, temperature, top_p)
    started = _cuda_time(target.device)
    cur_len = num_input_tokens
    stop_token_ids = set(stop_token_ids or ())
    while cur_len < max_length:
        cur_len += 1
        if stop_token_ids and all(
            token_id in stop_token_ids for token_id in next_token.view(-1).tolist()
        ):
            break
        if cur_len >= max_length:
            break
        output = target(
            next_token,
            position_ids=positions[:, cur_len - 1 : cur_len],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=False,
        )
        next_token = _sample(output.logits, temperature, top_p)
    elapsed = _cuda_time(target.device) - started
    return SimpleNamespace(
        num_output_tokens=cur_len - num_input_tokens,
        decode_seconds=elapsed,
    )



def _render_messages(tokenizer, messages, *, enable_thinking=False, reasoning_effort=None):
    return render_messages(tokenizer, messages, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark DLite against target-only decoding"
    )
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompts", type=Path)
    source.add_argument("--dataset")
    parser.add_argument("--dataset-path-file", type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--reasoning-effort", choices=["off", "low", "medium", "high", "xhigh"])
    parser.add_argument("--target-device-map", choices=["auto", "balanced", "balanced_low_0", "sequential"])
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--attention-backend",
        default="auto",
        choices=["auto", "eager", "sdpa", "flash_attention_2"],
    )
    parser.add_argument(
        "--verification-mode", default="greedy", choices=["greedy", "rejection"]
    )
    parser.add_argument("--compile-sequential-head", action="store_true")
    parser.add_argument(
        "--preallocate-kv-cache", action="store_true",
        help="Preallocate target KV during prefill for both baseline and DLite.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be at least 1")

    if not 0 < args.top_p <= 1:
        parser.error("--top-p must be in (0, 1]")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dataset_name, records = load_dataset_records(
        dataset=args.dataset,
        prompts=args.prompts,
        dataset_path_file=args.dataset_path_file,
        max_samples=args.max_samples,
    )
    engine = DLiteEngine.from_pretrained(
        args.target_model,
        args.draft_model,
        attention_backend=args.attention_backend,
        target_device_map=args.target_device_map,
        trust_remote_code=args.trust_remote_code,
    )
    stop_token_ids = [
        token_id for token_id in [engine.tokenizer.eos_token_id] if token_id is not None
    ]

    warmup_ids = _render_messages(
        engine.tokenizer, [{"role": "user", "content": "Warmup."}],
        enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort,
    ).to(engine.target.device)
    target_generate(
        engine.target,
        warmup_ids,
        min(16, args.max_new_tokens),
        stop_token_ids,
        args.temperature,
        args.preallocate_kv_cache,
        top_p=args.top_p,
    )
    engine.draft.spec_generate(
        target=engine.target,
        input_ids=warmup_ids,
        max_new_tokens=min(16, args.max_new_tokens),
        stop_token_ids=stop_token_ids,
        temperature=args.temperature,
        top_p=args.top_p,
        verification_mode=args.verification_mode,
        compile_serial_head=args.compile_sequential_head,
        target_cache=(
            make_target_cache(
                engine.target,
                warmup_ids.shape[1] + min(16, args.max_new_tokens) + engine.draft.block_size,
            ) if args.preallocate_kv_cache else None
        ),
    )
    torch.cuda.empty_cache()

    turns = []
    acceptance_lengths = []
    for sample_index, record in enumerate(records):
        messages = list(record.get("messages", []))
        for turn_index, question in enumerate(record["turns"]):
            messages.append({"role": "user", "content": question})
            input_ids = _render_messages(engine.tokenizer, messages, enable_thinking=args.enable_thinking, reasoning_effort=args.reasoning_effort).to(
                engine.target.device
            )
            baseline = target_generate(
                engine.target,
                input_ids,
                args.max_new_tokens,
                stop_token_ids,
                args.temperature,
                args.preallocate_kv_cache,
                top_p=args.top_p,
            )
            speculative_ids = engine.draft.spec_generate(
                target=engine.target,
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                stop_token_ids=stop_token_ids,
                temperature=args.temperature,
                top_p=args.top_p,
                verification_mode=args.verification_mode,
                compile_serial_head=args.compile_sequential_head,
                target_cache=(
                    make_target_cache(
                        engine.target,
                        input_ids.shape[1] + args.max_new_tokens + engine.draft.block_size,
                    ) if args.preallocate_kv_cache else None
                ),
            )
            generated = speculative_ids[:, input_ids.shape[1] :]
            stats = engine.draft.get_last_decode_stats()
            num_tokens = int(generated.shape[1])
            acceptance_lengths.extend(stats.get("accept_lengths", []))
            output_text = engine.tokenizer.decode(
                generated[0], skip_special_tokens=True
            )
            raw_text = engine.tokenizer.decode(generated[0], skip_special_tokens=False)
            # for Qwen3/3.5
            if "</think>" in raw_text:
                reasoning, body = raw_text.split("</think>", 1)
                for token in ("<|im_end|>", "<|endoftext|>"):
                    body = body.removesuffix(token)
                messages.append({"role": "assistant", "content": body, "reasoning_content": reasoning.removeprefix("<think>")})
            # for Qwen4
            elif args.enable_thinking and engine.target.config.model_type == "qwen4_moe":
                reasoning = raw_text.removeprefix("<think>")
                for token in ("<|im_end|>", "<|endoftext|>"):
                    reasoning = reasoning.removesuffix(token)
                messages.append({"role": "assistant", "content": "", "reasoning_content": reasoning})
            else:
                messages.append({"role": "assistant", "content": output_text})
            turn = {
                "sample": sample_index,
                "id": record.get("id", f"{dataset_name}:{sample_index}"),
                "output_ids": generated[0].tolist(),
                "text": output_text,
                "turn": turn_index,
                "input_tokens": int(input_ids.shape[1]),
                "output_tokens": num_tokens,
                "baseline_output_tokens": int(baseline.num_output_tokens),
                "accept_lengths": list(stats.get("accept_lengths", [])),
            }
            turns.append(turn)
            print(json.dumps(turn, ensure_ascii=False), flush=True)

    report = {
        "dataset": dataset_name,
        "samples": len(records),
        "mean_accept_length": sum(acceptance_lengths) / max(len(acceptance_lengths), 1),
        "turn_results": turns,
    }
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
