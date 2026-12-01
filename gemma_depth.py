"""Text-only depth experiments using Gemma 4's native KV-sharing layers."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration


@dataclass
class PreparedTokens:
    hidden: torch.Tensor
    layer_inputs: dict
    last_writer_inputs: tuple | None = None


class GemmaDepth:
    def __init__(self, model: Gemma4ForConditionalGeneration):
        self.model = model
        self.text = model.model.language_model
        self.device = self.text.embed_tokens.weight.device
        self.layers = self.text.layers
        self.capture_last_writer = False
        self.shared = tuple(i for i, layer in enumerate(self.layers) if layer.self_attn.is_kv_shared_layer)
        if not self.shared or self.shared != tuple(range(self.shared[0], len(self.layers))):
            raise ValueError("Expected a contiguous suffix of KV-sharing layers")
        self.donors = {
            layer.self_attn.layer_type: i
            for i, layer in enumerate(self.layers)
            if layer.self_attn.store_full_length_kv
        }
        if not all(self.layers[i].self_attn.layer_type in self.donors for i in self.shared):
            raise ValueError("A KV-sharing layer has no active donor")

    @classmethod
    def load(cls, path: Path, device: str, attention: str):
        model = Gemma4ForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": device},
            attn_implementation=attention, local_files_only=True,
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return cls(model), tokenizer

    def _validate(self, skipped):
        invalid = set(skipped).difference(self.shared)
        if invalid:
            raise ValueError(f"Cannot skip layers that own KV state: {sorted(invalid)}")

    @contextmanager
    def skip_layers(self, skipped, capture=None):
        self._validate(skipped)
        with ExitStack() as stack:
            for index in skipped:
                def bypass(hidden, per_layer_input, *, layer_index=index, **kwargs):
                    if capture is not None:
                        capture(layer_index, hidden, per_layer_input, kwargs)
                    return hidden

                stack.enter_context(patch.object(self.layers[index], "forward", bypass))
            yield

    def forward(self, input_ids, *, skipped=(), cache=None, logits_to_keep=1):
        with self.skip_layers(skipped):
            return self.model(
                input_ids=input_ids, past_key_values=cache, use_cache=True,
                logits_to_keep=logits_to_keep, return_shared_kv_states=True,
            )

    def prepare(self, input_ids):
        """Run the cache-writing prefix once and capture native inputs for the suffix."""
        layer_inputs = {}
        boundary = None

        def capture(index, hidden, per_layer_input, kwargs):
            nonlocal boundary
            if index == self.shared[0]:
                boundary = hidden
            # The suffix reads the native donor K/V and never receives a writable cache.
            layer_inputs[index] = (per_layer_input, {**kwargs, "past_key_values": None})

        writer_inputs = None

        def save_writer_inputs(module, args, kwargs):
            nonlocal writer_inputs
            writer_inputs = (args, {**kwargs, "shared_kv_states": dict(kwargs["shared_kv_states"])})

        with ExitStack() as stack:
            if self.capture_last_writer:
                hook = self.layers[self.shared[0] - 1].register_forward_pre_hook(save_writer_inputs, with_kwargs=True)
                stack.callback(hook.remove)
            stack.enter_context(self.skip_layers(self.shared, capture))
            self.text(input_ids=input_ids, use_cache=False)
        return PreparedTokens(boundary, layer_inputs, writer_inputs)

    def run_layer(self, prepared, hidden, index):
        per_layer_input, kwargs = prepared.layer_inputs[index]
        return self.layers[index](hidden, per_layer_input, **kwargs)

    def project(self, hidden, score=slice(None)):
        # Match native Gemma: normalize the full sequence before selecting positions.
        logits = self.model.lm_head(self.text.norm(hidden)[:, score])
        cap = self.text.config.final_logit_softcapping
        if cap is not None:
            logits = torch.tanh(logits / cap) * cap
        return logits

    def evaluate(self, prepared, skipped=(), score=slice(None)):
        self._validate(skipped)
        hidden = prepared.hidden
        for index in self.shared:
            if index not in skipped:
                hidden = self.run_layer(prepared, hidden, index)
        return self.project(hidden[:, score])
