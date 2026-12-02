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

import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Event

from transformers.testing_utils import is_torch_available, require_torch


if is_torch_available():
    import torch

    from transformers import LlamaConfig, PreTrainedModel
    from transformers.masking_utils import create_causal_mask

    class MaskingModel(PreTrainedModel):
        config_class = LlamaConfig
        _supports_sdpa = True

        def forward(
            self,
            input_ids,
            position_ids=None,
            *,
            seq_idx=None,
            repack=False,
            fail=False,
            entered=None,
            resume=None,
        ):
            if entered is not None:
                entered.set()
                if not resume.wait(timeout=10):
                    raise TimeoutError("The concurrent forward did not resume")
            if fail:
                raise ValueError("forward failed")
            inputs_embeds = input_ids.unsqueeze(-1).float()
            if position_ids is None:
                position_ids = torch.arange(input_ids.shape[-1]).expand_as(input_ids)
            if seq_idx is not None:
                offsets = torch.where(seq_idx != seq_idx.roll(1, -1), position_ids, 0).cummax(-1).values
                position_ids = position_ids - offsets
            if repack:
                inputs_embeds = inputs_embeds.reshape(1, -1, 1)
                position_ids = position_ids.reshape(1, -1)
            return create_causal_mask(self.config, inputs_embeds, None, cache=None, position_ids=position_ids)

    class NestedMaskingModel(MaskingModel):
        def __init__(self, config):
            super().__init__(config)
            self.child = MaskingModel(config)

        def forward(self, input_ids, position_ids=None, *, child_position_ids=None, fail=False):
            child_mask = self.child(input_ids, position_ids=child_position_ids, fail=fail)
            if position_ids is None:
                position_ids = torch.arange(input_ids.shape[-1]).expand_as(input_ids)
            parent_mask = create_causal_mask(
                self.config, input_ids.unsqueeze(-1).float(), None, cache=None, position_ids=position_ids
            )
            return child_mask, parent_mask

    class PositionlessMaskingModel(MaskingModel):
        def forward(self, input_ids):
            half = input_ids.shape[-1] // 2
            position_ids = torch.arange(half).repeat(2).unsqueeze(0)
            return create_causal_mask(
                self.config, input_ids.unsqueeze(-1).float(), None, cache=None, position_ids=position_ids
            )


@require_torch
class MaskingContextTest(unittest.TestCase):
    def setUp(self):
        self.config = LlamaConfig()
        self.config._attn_implementation = "sdpa"
        self.input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        self.positions = torch.tensor([[0, 1, 2, 0, 1, 2]])
        self.expected = torch.tril(torch.ones((6, 6), dtype=torch.bool))
        self.expected[3:, :3] = False

    def assert_packed_mask(self, mask):
        self.assertIsNotNone(mask)
        torch.testing.assert_close(mask[0, 0], self.expected)

    def test_position_arguments_hooks_and_internal_repacking(self):
        model = MaskingModel(self.config)
        self.assertIsNone(model(self.input_ids))
        self.assert_packed_mask(model(self.input_ids, self.positions))
        self.assert_packed_mask(model.forward(self.input_ids, position_ids=self.positions))
        self.assert_packed_mask(model(self.input_ids, seq_idx=torch.tensor([[0, 0, 0, 1, 1, 1]])))
        self.assert_packed_mask(model(self.input_ids.reshape(2, 3), repack=True))

        def provide_packed_positions(module, args, kwargs):
            return args, {**kwargs, "position_ids": self.positions}

        with model.register_forward_pre_hook(provide_packed_positions, with_kwargs=True):
            self.assert_packed_mask(model(self.input_ids))

    def test_nested_calls_and_exception_cleanup(self):
        model = NestedMaskingModel(self.config)
        child_mask, parent_mask = model(self.input_ids, child_position_ids=self.positions)
        self.assert_packed_mask(child_mask)
        self.assertIsNone(parent_mask)
        child_mask, parent_mask = model(self.input_ids, position_ids=self.positions)
        self.assertIsNone(child_mask)
        self.assert_packed_mask(parent_mask)

        with self.assertRaisesRegex(ValueError, "forward failed"):
            model(self.input_ids, fail=True)
        self.assert_packed_mask(
            create_causal_mask(
                self.config, self.input_ids.unsqueeze(-1).float(), None, cache=None, position_ids=self.positions
            )
        )

    def test_nested_model_without_position_parameter(self):
        class ParentModel(MaskingModel):
            def __init__(self, config):
                super().__init__(config)
                self.child = PositionlessMaskingModel(config)

            def forward(self, input_ids, position_ids=None):
                return self.child(input_ids)

        self.assert_packed_mask(ParentModel(self.config)(self.input_ids))

    def test_concurrent_calls_on_shared_model(self):
        model = MaskingModel(self.config)
        ordinary_entered, ordinary_resume = Event(), Event()
        packed_entered, packed_resume = Event(), Event()
        with ThreadPoolExecutor(max_workers=2) as executor:
            ordinary = executor.submit(model, self.input_ids, entered=ordinary_entered, resume=ordinary_resume)
            self.assertTrue(ordinary_entered.wait(timeout=10))
            packed = executor.submit(
                model,
                self.input_ids,
                position_ids=self.positions,
                entered=packed_entered,
                resume=packed_resume,
            )
            try:
                self.assertTrue(packed_entered.wait(timeout=10))
                ordinary_resume.set()
                self.assertIsNone(ordinary.result(timeout=10))
                packed_resume.set()
                self.assert_packed_mask(packed.result(timeout=10))
            finally:
                ordinary_resume.set()
                packed_resume.set()
        self.assert_packed_mask(
            create_causal_mask(
                self.config, self.input_ids.unsqueeze(-1).float(), None, cache=None, position_ids=self.positions
            )
        )
