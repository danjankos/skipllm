"""Progressively compress the first three shared-KV blocks into one native Gemma block."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


class DistilledBlock:
    def new_student(self):
        block = deepcopy(self.native_student())
        for param in block.parameters():
            param.data = param.data.float()
        return block.requires_grad_(True)

    def frozen_student(self, state):
        block = deepcopy(self.native_student()).requires_grad_(False)
        block.load_state_dict(state)
        return block


class SharedGroup(DistilledBlock):
    def __init__(self, probe, size=3):
        self.probe = probe
        self.group = probe.shared[:size]
        if size < 2 or len(self.group) != size:
            raise ValueError(f"Expected {size} KV-sharing blocks")
        self.anchor = self.group[-1]
        self.fade_layers = self.group[:-1]

    def teacher_hidden(self, prepared):
        hidden = prepared.hidden
        for index in self.group:
            hidden = self.probe.run_layer(prepared, hidden, index)
        return hidden

    def student_hidden(self, prepared, block, stage, alpha, *, train_master=False):
        hidden = prepared.hidden
        for offset, index in enumerate(self.group[:-1], start=1):
            weight = 0.0 if offset < stage else alpha if offset == stage else 1.0
            if weight == 0.0:
                continue
            output = self.probe.run_layer(prepared, hidden, index)
            if weight == 1.0:
                hidden = output
            else:
                hidden = torch.lerp(hidden.float(), output.float(), weight).to(hidden.dtype)
        ple, kwargs = prepared.layer_inputs[self.anchor]
        if train_master:
            # Keep Adam's master parameters in FP32, matching native BF16 in the forward pass.
            weights = {name: p.to(hidden.dtype) for name, p in block.named_parameters()}
            return torch.func.functional_call(block, weights, (hidden, ple), kwargs)
        return block(hidden, ple, **kwargs)

    def logits(self, prepared, hidden, score):
        for index in range(self.anchor + 1, len(self.probe.layers)):
            hidden = self.probe.run_layer(prepared, hidden, index)
        return self.probe.project(hidden[:, score])[0]

    def native_student(self):
        return self.probe.layers[self.anchor]

    @contextmanager
    def online(self, block, router, threshold, stage):
        """Use a single causal decision at the first shared block for one cached decode token."""
        state = {"short": False}
        with ExitStack() as stack:
            for index in self.group:
                layer = self.probe.layers[index]
                native = layer.forward

                def dispatch(hidden, *args, index=index, native=native, **kwargs):
                    if index == self.group[0]:
                        if hidden.shape[:2] != (1, 1):
                            raise ValueError("Route one token at a time after native prefill")
                        state["short"] = bool((router(hidden).squeeze() <= threshold).item())
                    if state["short"]:
                        if index in self.group[:stage]:
                            return hidden
                        if index == self.anchor:
                            return block(hidden, *args, **kwargs)
                    return native(hidden, *args, **kwargs)

                stack.enter_context(patch.object(layer, "forward", dispatch))
            yield state


class RiskRouter(nn.Module):
    """Predict log(1 + short-path KL) from the residual before the first shared block."""

    def __init__(self, hidden_size, width=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_size, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, hidden):
        hidden = F.normalize(hidden.float(), dim=-1) * hidden.shape[-1] ** 0.5
        return self.net(hidden).squeeze(-1)
