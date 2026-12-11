"""Target model loading and architecture-specific feature adapters."""

from __future__ import annotations

from functools import partial

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM


class Qwen4Target(nn.Module):
    """Expose pre-attention gated-mixture inputs instead of wide residual states."""

    model_type = "qwen4_moe"
    default_attention = "sdpa"

    @staticmethod
    def auto_model_class():
        from transformers import AutoModelForImageTextToText

        return AutoModelForImageTextToText

    def __init__(self, target, layer_ids, device):
        super().__init__()
        self.target = target
        self.config = target.config
        self._device = torch.device(device)
        self.layer_ids = tuple(layer_ids)
        self._features = {}
        self._capture = False
        self._last_only = False
        language_model = target.model.language_model
        for index in self.layer_ids:
            language_model.layers[index].attn_hyper_connection.register_forward_hook(
                partial(self._capture_input, index)
            )

    @property
    def device(self):
        return self._device

    def get_input_embeddings(self):
        return self.target.get_input_embeddings()

    def _capture_input(self, index, module, inputs, output):
        if self._capture:
            features = output[0]
            if self._last_only:
                features = features[:, -1:, :]
            self._features[index] = features.detach().to(self.device)

    def forward(self, *args, output_hidden_states=False, **kwargs):
        self._features.clear()
        self._capture = bool(output_hidden_states)
        self._last_only = kwargs.get("logits_to_keep") == 1
        try:
            output = self.target(*args, output_hidden_states=False, **kwargs)
        finally:
            self._capture = False
        output.logits = output.logits.to(self.device)
        if output_hidden_states:
            features = [None] * self.config.get_text_config().num_hidden_layers
            for index in self.layer_ids:
                features[index] = self._features[index]
            output.hidden_states = tuple(features)
        self._features.clear()
        return output


TARGET_ADAPTERS: dict[str, type[nn.Module]] = {
    Qwen4Target.model_type: Qwen4Target,
}


def load_target(
    target_model: str,
    draft,
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    attention_backend: str = "auto",
    attn_implementation: str,
    trust_remote_code: bool = False,
    target_device_map: str | None = None,
):
    config = AutoConfig.from_pretrained(target_model, trust_remote_code=trust_remote_code)
    adapter_cls = TARGET_ADAPTERS.get(config.model_type)
    target_cls = (
        adapter_cls.auto_model_class()
        if adapter_cls is not None and hasattr(adapter_cls, "auto_model_class")
        else AutoModelForCausalLM
    )
    options = {
        "attn_implementation": (
            adapter_cls.default_attention
            if adapter_cls is not None
            and attention_backend == "auto"
            and getattr(adapter_cls, "default_attention", None) is not None
            else attn_implementation
        ),
        "dtype": dtype,
        "trust_remote_code": trust_remote_code,
        # Keep offline native evaluation independent of optional Hub kernel downloads.
        "use_kernels": False,
    }
    if target_device_map is not None:
        options["device_map"] = target_device_map
        options["max_memory"] = {
            i: max(1, torch.cuda.get_device_properties(i).total_memory - 10 * 1024**3)
            for i in range(torch.cuda.device_count())
        }
    target = target_cls.from_pretrained(target_model, **options)
    if target_device_map is None:
        target = target.to(device)
    target.eval()
    if adapter_cls is not None:
        return adapter_cls(target, draft.target_layer_ids, draft.device)
    return target


__all__ = ["Qwen4Target", "TARGET_ADAPTERS", "load_target"]
