"""High-level DLite inference API."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

from .modeling import DLiteDraftModel
from .modeling.target_adapter import load_target


@dataclass(frozen=True)
class GenerationResult:
    text: str
    token_ids: torch.Tensor
    stats: dict


def _resolve_attention(attention_backend: str) -> str:
    if attention_backend != "auto":
        return attention_backend
    try:
        import flash_attn  # noqa: F401
    except ImportError:
        return "sdpa"
    return "flash_attention_2"


def render_messages(tokenizer, messages, *, enable_thinking=False, reasoning_effort=None):
    options = {"enable_thinking": enable_thinking}
    if reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort
    ids = tokenizer.apply_chat_template(
        list(messages), tokenize=True, add_generation_prompt=True,
        return_dict=False, **options,
    )
    return torch.tensor([ids], dtype=torch.long)


class DLiteEngine:
    """A target model and DLite draft model ready for speculative decoding."""

    def __init__(self, target, draft: DLiteDraftModel, tokenizer) -> None:
        if not draft.is_student:
            raise ValueError("The inference release requires a student checkpoint.")
        self.target = target
        self.draft = draft
        self.tokenizer = tokenizer

    @classmethod
    def from_pretrained(
        cls,
        target_model: str,
        draft_model: str,
        *,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        attention_backend: str = "auto",
        trust_remote_code: bool = False,
        target_device_map: str | None = None,
    ) -> DLiteEngine:
        attention = _resolve_attention(attention_backend)
        common = {
            "attn_implementation": attention,
            "dtype": dtype,
            "trust_remote_code": trust_remote_code,
        }
        draft = DLiteDraftModel.from_pretrained(draft_model, **common).to(device).eval()
        target = load_target(
            target_model,
            draft,
            device=device,
            attention_backend=attention_backend,
            target_device_map=target_device_map,
            **common,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            target_model, trust_remote_code=trust_remote_code
        )
        return cls(target, draft, tokenizer)

    @torch.inference_mode()
    def generate(
        self,
        prompt: str | Sequence[Mapping[str, str]],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        top_p: float = 1.0,
        verification_mode: str = "greedy",
        compile_sequential_head: bool = False,
        verify_block_size: int | None = None,
    ) -> GenerationResult:
        if isinstance(prompt, str):
            messages: Iterable[Mapping[str, str]] = (
                {"role": "user", "content": prompt},
            )
        else:
            messages = prompt
        input_ids = render_messages(
            self.tokenizer, list(messages), enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        ).to(self.draft.device)
        output_ids = self.draft.spec_generate(
            target=self.target,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            stop_token_ids=[self.tokenizer.eos_token_id],
            temperature=temperature,
            top_p=top_p,
            verification_mode=verification_mode,
            compile_serial_head=compile_sequential_head,
            verify_block_size=verify_block_size,
        )
        generated = output_ids[:, input_ids.shape[1] :]
        text = self.tokenizer.decode(generated[0], skip_special_tokens=True)
        return GenerationResult(text, output_ids, self.draft.get_last_decode_stats())


__all__ = ["DLiteEngine", "GenerationResult"]
