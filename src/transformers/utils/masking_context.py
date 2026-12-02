# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Call-local position metadata shared by model forwards and attention mask builders."""

import inspect
from functools import wraps
from threading import local

import torch

from .import_utils import is_torch_greater_or_equal, is_torchdynamo_compiling, is_torchdynamo_exporting


class _MaskingContext(local):
    def __init__(self):
        self.frames = ()


_masking_context = _MaskingContext()
_supports_compiled_mask_skip = is_torch_greater_or_equal("2.14")


def _track_position_ids_for_masking(forward):
    """Preserve position provenance before a model fills in its default positions."""
    parameters = inspect.signature(forward).parameters
    has_position_ids = "position_ids" in parameters

    positional_names = [
        name
        for name, parameter in parameters.items()
        if name != "self" and parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
    ]
    argument_indices = {
        name: positional_names.index(name) if name in positional_names else None
        for name in ("input_ids", "inputs_embeds", "position_ids", "seq_idx", "cu_seq_lens_q", "cu_seq_lens_k")
    }

    def get_argument(name, args, kwargs):
        index = argument_indices[name]
        return args[index] if index is not None and len(args) > index else kwargs.get(name)

    @wraps(forward)
    def wrapper(self, *args, **kwargs):
        if is_torchdynamo_exporting() or torch.jit.is_tracing():
            return forward(self, *args, **kwargs)
        # Older Dynamo versions cannot trace the thread-local state used here.
        if not _supports_compiled_mask_skip and is_torchdynamo_compiling():
            return forward(self, *args, **kwargs)

        input_tensor = get_argument("input_ids", args, kwargs)
        if input_tensor is None:
            input_tensor = get_argument("inputs_embeds", args, kwargs)
        input_shape = tuple(input_tensor.shape[:2]) if isinstance(input_tensor, torch.Tensor) else None
        check_packing = not has_position_ids or any(
            get_argument(name, args, kwargs) is not None
            for name in ("position_ids", "seq_idx", "cu_seq_lens_q", "cu_seq_lens_k")
        )

        previous_frames = _masking_context.frames
        _masking_context.frames = (*previous_frames, (self.config, check_packing, input_shape))
        try:
            return forward(self, *args, **kwargs)
        finally:
            _masking_context.frames = previous_frames

    return wrapper


def _can_skip_packed_sequence_detection(config, inputs_embeds):
    """Skip only for default positions in an unchanged input sequence layout."""
    if is_torchdynamo_exporting() or torch.jit.is_tracing():
        return False
    if not _supports_compiled_mask_skip and is_torchdynamo_compiling():
        return False
    for model_config, check_packing, input_shape in reversed(_masking_context.frames):
        if model_config is config:
            return not check_packing and input_shape is not None and input_shape == tuple(inputs_embeds.shape[:2])
    return False
