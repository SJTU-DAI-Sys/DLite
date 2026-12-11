import logging
from collections.abc import Callable

import torch
from torch import nn
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
)

from ..utils import (
    cuda_sync_time,
    gather_pivot_hidden_states,
    rejection_sample_verify,
    sample_logits,
    validate_verification_mode,
)
from .qwen3dlitelayer import Qwen3DLiteDecoderLayer
from .sequential_head import SEQUENTIAL_HEAD_TYPES, DLiteSequentialHead

DLITE_ARCHITECTURE_VERSIONS = ("dlite_v1", "dlite_v2")
DLITE_ARCHITECTURE_VERSION = "dlite_v2"
DLITE_MODEL_ROLE = "student"


def _new_target_cache(target: nn.Module):
    try:
        return DynamicCache(config=target.config)
    except TypeError:
        return DynamicCache()


def _crop_target_cache(cache, *, current_length: int, tokens_to_remove: int) -> None:
    tokens_to_remove = int(tokens_to_remove)
    if tokens_to_remove < 0:
        raise ValueError("tokens_to_remove must be non-negative")
    if hasattr(cache, "is_croppable"):
        cache.crop(-tokens_to_remove)
    else:
        cache.crop(int(current_length) - tokens_to_remove)


class DLiteDraftModel(Qwen3PreTrainedModel):
    config_class = Qwen3Config
    _no_split_modules = ["Qwen3DLiteDecoderLayer"]

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        dlite_config = getattr(config, "dlite_config", {}) or {}
        architecture_version = dlite_config.get(
            "architecture_version", DLITE_ARCHITECTURE_VERSION
        )
        if architecture_version not in DLITE_ARCHITECTURE_VERSIONS:
            raise ValueError(
                "Incompatible DLite checkpoint/config architecture_version: "
                f"expected one of {DLITE_ARCHITECTURE_VERSIONS}, got "
                f"{architecture_version!r}."
            )
        self.architecture_version = str(architecture_version)
        self.model_role = str(dlite_config.get("model_role", "")).lower()
        if self.model_role != DLITE_MODEL_ROLE:
            raise ValueError(
                f"The inference package requires model_role={DLITE_MODEL_ROLE!r}, got "
                f"{self.model_role!r}."
            )
        required = {
            "model_role",
            "chs_num_layers",
            "target_layer_ids",
            "sequential_head",
            "sequential_rank",
        }
        missing = sorted(required - dlite_config.keys())
        if missing:
            raise ValueError(f"dlite_config is missing required fields: {missing}")
        self.chs_num_layers = int(dlite_config["chs_num_layers"])
        self.target_layer_ids = [
            int(value) for value in dlite_config["target_layer_ids"]
        ]
        if len(self.target_layer_ids) != self.chs_num_layers:
            raise ValueError(
                "target_layer_ids length must equal chs_num_layers: "
                f"{len(self.target_layer_ids)} != {self.chs_num_layers}."
            )
        if self.target_layer_ids != sorted(set(self.target_layer_ids)):
            raise ValueError("target_layer_ids must be unique and strictly increasing.")
        invalid_layer_ids = [
            layer_id
            for layer_id in self.target_layer_ids
            if not 0 <= layer_id < int(config.num_target_layers)
        ]
        if invalid_layer_ids:
            raise ValueError(
                f"target_layer_ids {invalid_layer_ids} are outside [0, "
                f"{int(config.num_target_layers) - 1}]."
            )
        dlite_config["architecture_version"] = self.architecture_version
        dlite_config["model_role"] = self.model_role
        self.sequential_head_type = str(dlite_config["sequential_head"]).lower()
        self.sequential_rank = int(dlite_config["sequential_rank"])
        if self.sequential_head_type not in SEQUENTIAL_HEAD_TYPES:
            raise ValueError(
                f"Unknown sequential_head={self.sequential_head_type!r}; expected "
                f"one of {SEQUENTIAL_HEAD_TYPES}."
            )
        if self.sequential_rank <= 0:
            raise ValueError(
                f"sequential_rank must be positive, got {self.sequential_rank}."
            )
        self.sequential_head = DLiteSequentialHead(
            head_type=self.sequential_head_type,
            vocab_size=config.vocab_size,
            sequential_rank=self.sequential_rank,
            hidden_size=config.hidden_size,
            max_prediction_length=config.block_size - 1,
        )
        self._compiled_serial_sampler_cache: dict[tuple[float, float], Callable] = {}
        config.dlite_config = dlite_config

        self.layers = nn.ModuleList(
            [
                Qwen3DLiteDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.block_size = config.block_size
        self.mask_token_id = dlite_config.get("mask_token_id", None)
        self.mask_embedding_mode = "vocab_row"
        self._last_decode_stats = {}

        h = config.hidden_size
        self.layer_depth_embedding = nn.Embedding(config.num_target_layers, h)
        self.context_norm = Qwen3RMSNorm(h, eps=config.rms_norm_eps)
        self.register_buffer(
            "_target_layer_ids",
            torch.tensor(self.target_layer_ids, dtype=torch.long),
            persistent=False,
        )
        logging.getLogger(__name__).info(
            f"DLite: architecture_version={self.architecture_version}, "
            f"model_role={self.model_role}, "
            f"chs_num_layers={self.chs_num_layers}, "
            f"target_layer_ids={self.target_layer_ids}, "
            f"sequential_head={self.sequential_head_type}, "
            f"sequential_rank={self.sequential_rank}"
        )

        self.post_init()

    @property
    def is_student(self) -> bool:
        return True

    @property
    def proposal_length(self) -> int:
        """Draft tokens proposed after the anchor; total span is block_size."""
        return self.block_size - 1

    @property
    def max_verify_block_size(self) -> int:
        """Anchor-inclusive target verification window (equals config block_size)."""
        return self.block_size

    def get_last_decode_stats(self) -> dict:
        return dict(self._last_decode_stats)

    def build_block_position_ids(
        self,
        anchor_positions: torch.Tensor,
        token_position_ids: torch.Tensor,
        token_keep_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return local student context and query RoPE ids."""
        if token_position_ids.shape != token_keep_mask.shape:
            raise ValueError("token positions and keep mask must have equal shapes")
        bsz = anchor_positions.shape[0]
        # Query offset is 1 by default; dlite_v1 (offset 0) is kept for legacy draft checkpoints.
        offset = 0 if self.architecture_version == "dlite_v1" else 1
        pivot = (anchor_positions - 1).clamp(min=0)
        first_valid = token_position_ids.masked_fill(
            ~token_keep_mask, torch.iinfo(token_position_ids.dtype).max
        ).amin(dim=-1)
        origin = torch.where(token_keep_mask.any(dim=-1), first_valid, pivot)
        ctx_pos = (
            (pivot - origin)
            .clamp(min=0)
            .unsqueeze(-1)
            .expand(-1, -1, self.chs_num_layers)
        )
        tok_pos = torch.where(
            token_keep_mask, token_position_ids - origin.unsqueeze(-1) + offset, 0
        )
        mask_offsets = torch.arange(1, self.block_size, device=anchor_positions.device)
        mask_pos = (anchor_positions - origin + offset).unsqueeze(-1) + mask_offsets
        return ctx_pos.reshape(bsz, -1), torch.cat([tok_pos, mask_pos], dim=-1).reshape(
            bsz, -1
        )

    def _inference_position_ids(
        self, batch_size: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Constant local RoPE ids for single-anchor inference: ctx=0, draft=offset..offset+B-1."""
        # Query offset is 1 by default; dlite_v1 (offset 0) is kept for legacy draft checkpoints.
        offset = 0 if self.architecture_version == "dlite_v1" else 1
        ctx_pos = torch.zeros(
            batch_size, self.chs_num_layers, dtype=torch.long, device=device
        )
        draft_pos = (
            torch.arange(offset, offset + self.block_size, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        return draft_pos, torch.cat([ctx_pos, draft_pos], dim=-1)

    def _mask_query_embeddings(
        self, embed_tokens: nn.Module, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Precompute the repeated MASK query embeddings once per generate call."""
        if self.mask_token_id is None:
            raise ValueError("mask_token_id must be set in dlite_config for inference.")
        weight = getattr(embed_tokens, "weight", None)
        if weight is not None and self.mask_token_id >= weight.shape[0]:
            if self.mask_embedding_mode == "vocab_row":
                raise ValueError(
                    "Checkpoint requires vocab_row MASK embeddings, but "
                    f"mask_token_id={self.mask_token_id} is outside the provided "
                    f"embedding with {weight.shape[0]} rows."
                )
            mask_vec = weight.detach().mean(dim=0)
        else:
            mask_id = torch.tensor([self.mask_token_id], dtype=torch.long, device=device)
            mask_vec = embed_tokens(mask_id)[0]
        return mask_vec.view(1, 1, -1).expand(batch_size, self.proposal_length, -1)

    def _fuse_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        """Add layer-depth embeddings and flatten CHS slots to (B, N*S, H)."""
        bsz, n_blk, s_len, h = target_hidden.shape
        if s_len != self.chs_num_layers:
            raise ValueError(
                f"Expected {self.chs_num_layers} current CHS slots, got {s_len}."
            )
        depth_emb = self.layer_depth_embedding(self._target_layer_ids).view(
            1, 1, self.chs_num_layers, h
        )
        return self.context_norm(target_hidden + depth_emb).reshape(
            bsz, n_blk * s_len, h
        )

    def forward(
        self,
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        noise_embedding: torch.Tensor | None = None,
        target_hidden: torch.Tensor | None = None,
        rotary_position_ids: torch.LongTensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = noise_embedding
        if target_hidden is None or target_hidden.ndim != 4:
            raise ValueError("target_hidden must have shape (B,N,S,H).")
        target_hidden = self._fuse_target_hidden(target_hidden)
        noise_len = hidden_states.shape[1]
        draft_pos = (
            position_ids[:, -noise_len:]
            if position_ids.shape[1] != noise_len
            else position_ids
        )
        rotary_pos = (
            rotary_position_ids if rotary_position_ids is not None else draft_pos
        )
        # Qwen3RotaryEmbedding only reads x.device and x.dtype, so reuse the
        # activation instead of allocating a dense dummy tensor.
        position_embeddings = self.rotary_emb(hidden_states, rotary_pos)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden=target_hidden,
                attention_mask=attention_mask,
                position_ids=draft_pos,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        return self.norm(hidden_states)

    def sample_draft_tokens(
        self,
        *,
        draft_hidden: torch.Tensor,
        first_prev_token_ids: torch.Tensor,
        temperature: float = 0.0,
        top_p: float = 1.0,
        compile_serial_head: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample standard DLite draft positions using configured head semantics."""
        if compile_serial_head:
            cache_key = (float(temperature), float(top_p))
            compiled_sampler = self._compiled_serial_sampler_cache.get(cache_key)
            if compiled_sampler is None:
                sequential_head = self.sequential_head
                fixed_temperature = float(temperature)
                fixed_top_p = float(top_p)

                def serial_sampler(
                    hidden_states: torch.Tensor,
                    previous_ids: torch.Tensor,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    return sequential_head.sample_block_tokens(
                        hidden_states=hidden_states,
                        first_prev_token_ids=previous_ids,
                        temperature=fixed_temperature,
                        top_p=fixed_top_p,
                    )

                compiled_sampler = torch.compile(
                    serial_sampler,
                    mode="reduce-overhead",
                    fullgraph=True,
                )
                self._compiled_serial_sampler_cache[cache_key] = compiled_sampler
            return compiled_sampler(draft_hidden, first_prev_token_ids)
        return self.sequential_head.sample_block_tokens(
            hidden_states=draft_hidden,
            first_prev_token_ids=first_prev_token_ids,
            temperature=temperature,
            top_p=top_p,
        )

    @torch.inference_mode()
    def spec_generate(
        self,
        target: nn.Module,
        input_ids: torch.LongTensor,
        max_new_tokens: int,
        stop_token_ids: list[int],
        temperature: float,
        decode_timing_after_first_token: bool = False,
        verify_block_size: int | None = None,
        verification_mode: str = "greedy",
        compile_serial_head: bool = False,
        top_p: float = 1.0,
        target_cache=None,
    ):
        self.eval()
        verification_mode = validate_verification_mode(verification_mode)
        self._last_decode_stats = {
            "accept_lengths": [],
            "decode_wall_time": 0.0,
            "target_total_time": 0.0,
            "draft_total_time": 0.0,
            "steps": 0,
            "verification_mode": verification_mode,
            "compile_serial_head": bool(compile_serial_head),
        }
        bsz = input_ids.shape[0]
        use_rejection_sampling = (
            temperature >= 1e-5 and verification_mode == "rejection"
        )
        if use_rejection_sampling and bsz != 1:
            raise ValueError(
                "stochastic rejection sampling currently requires batch size 1."
            )
        num_input_tokens = input_ids.shape[1]
        max_length = num_input_tokens + max_new_tokens

        proposal_length = self.proposal_length
        verify_block_size = (
            self.block_size if verify_block_size is None else int(verify_block_size)
        )
        if not 1 <= verify_block_size <= self.block_size:
            raise ValueError(
                f"verify_block_size must be in [1, {self.block_size}], got "
                f"{verify_block_size}"
            )
        output_ids = torch.full(
            (bsz, max_length + self.block_size),
            self.mask_token_id,
            dtype=torch.long,
            device=target.device,
        )
        position_ids = (
            torch.arange(output_ids.shape[1], device=target.device)
            .unsqueeze(0)
            .expand(bsz, -1)
        )
        past_key_values_target = (
            _new_target_cache(target) if target_cache is None else target_cache
        )

        # Prefill stage
        output = target(
            input_ids,
            position_ids=position_ids[:, :num_input_tokens],
            past_key_values=past_key_values_target,
            use_cache=True,
            logits_to_keep=1,
            output_hidden_states=True,
        )
        output_ids[:, :num_input_tokens] = input_ids
        output_ids[:, num_input_tokens : num_input_tokens + 1] = sample_logits(
            output.logits, temperature, top_p
        )
        target_hidden = gather_pivot_hidden_states(
            output.hidden_states,
            self.target_layer_ids,
            -1,
            self.config.num_target_layers,
        )

        embed_tokens = target.get_input_embeddings()
        mask_embeddings = self._mask_query_embeddings(
            embed_tokens, bsz, output_ids.device
        )
        draft_pos, rotary_pos = self._inference_position_ids(bsz, target_hidden.device)
        draft_temperature = temperature if use_rejection_sampling else 0.0

        # Decode stage
        decode_start: float | None = (
            None if decode_timing_after_first_token else cuda_sync_time(target.device)
        )
        start = num_input_tokens
        while start < max_length:
            anchor_ids = output_ids[:, start : start + 1]
            noise_embedding = torch.cat(
                [embed_tokens(anchor_ids), mask_embeddings], dim=1
            )
            block_hidden = self(
                target_hidden=target_hidden,
                noise_embedding=noise_embedding,
                position_ids=draft_pos,
                rotary_position_ids=rotary_pos,
                is_causal=False,
            )
            sampled_draft_tokens, draft_logits = self.sample_draft_tokens(
                draft_hidden=block_hidden[:, -proposal_length:, :],
                first_prev_token_ids=anchor_ids[:, 0],
                temperature=draft_temperature,
                top_p=top_p,
                compile_serial_head=compile_serial_head,
            )
            verify_output_ids = torch.cat([anchor_ids, sampled_draft_tokens], dim=1)[
                :, :verify_block_size
            ]
            verify_position_ids = position_ids[:, start : start + verify_block_size]
            if hasattr(past_key_values_target, "activate_past_recording"):
                past_key_values_target.activate_past_recording(
                    recurrent_states_to_keep=verify_block_size
                )
            output = target(
                verify_output_ids,
                position_ids=verify_position_ids,
                past_key_values=past_key_values_target,
                use_cache=True,
                output_hidden_states=True,
            )

            if use_rejection_sampling:
                proposal_count = verify_block_size - 1
                acceptance_length, next_token = rejection_sample_verify(
                    proposed_tokens=verify_output_ids[:, 1:],
                    draft_logits=draft_logits[:, :proposal_count, :],
                    target_logits=output.logits,
                    temperature=temperature,
                    top_p=top_p,
                )
            else:
                posterior = sample_logits(output.logits, temperature, top_p)
                acceptance_lengths_per_row = (
                    (verify_output_ids[:, 1:] == posterior[:, :-1])
                    .cumprod(dim=1)
                    .sum(dim=1)
                )
                acceptance_length = int(acceptance_lengths_per_row.min().item())
                next_token = posterior[:, acceptance_length]
            kept_verify_tokens = acceptance_length + 1
            output_ids[:, start : start + kept_verify_tokens] = verify_output_ids[
                :, :kept_verify_tokens
            ]
            output_ids[:, start + kept_verify_tokens] = next_token
            _crop_target_cache(
                past_key_values_target,
                current_length=start + verify_block_size,
                tokens_to_remove=verify_block_size - kept_verify_tokens,
            )
            start += kept_verify_tokens
            pivot_index = min(acceptance_length, output.hidden_states[0].shape[1] - 1)
            target_hidden = gather_pivot_hidden_states(
                output.hidden_states,
                self.target_layer_ids,
                pivot_index,
                self.config.num_target_layers,
            )
            self._last_decode_stats["accept_lengths"].append(kept_verify_tokens)
            self._last_decode_stats["steps"] += 1

            if decode_timing_after_first_token and decode_start is None:
                decode_start = cuda_sync_time(target.device)

            if stop_token_ids is not None and any(
                stop_token_id in output_ids[:, num_input_tokens:]
                for stop_token_id in stop_token_ids
            ):
                break
        if decode_start is None:
            decode_start = cuda_sync_time(target.device)
        decode_wall_time = cuda_sync_time(target.device) - decode_start
        self._last_decode_stats["decode_wall_time"] = decode_wall_time
        # Aggregate timing fields; this path does not split target and draft events.
        self._last_decode_stats["target_total_time"] = decode_wall_time
        self._last_decode_stats["draft_total_time"] = 0.0

        output_ids = output_ids[:, :max_length]
        output_ids = output_ids[:, output_ids[0] != self.mask_token_id]
        if stop_token_ids is not None:
            stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
            stop_token_indices = torch.isin(
                output_ids[0][num_input_tokens:], stop_token_ids
            ).nonzero(as_tuple=True)[0]
            if stop_token_indices.numel() > 0:
                output_ids = output_ids[
                    :, : num_input_tokens + stop_token_indices[0] + 1
                ]

        return output_ids
