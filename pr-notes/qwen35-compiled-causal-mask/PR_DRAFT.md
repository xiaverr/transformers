# PR title

[Qwen3.5] Avoid unnecessary causal mask for compiled text attention

Affiliation: NIO

# What does this PR do?

This PR removes an unnecessary explicit mask from ordinary Qwen3.5 text attention under `torch.compile`. The numerical experiment checks whether that mask changes the SDPA path and creates differences in forward outputs and parameter gradients relative to eager, and whether the fix restores the eager path and matching results in the FX-captured graph.

When the caller omits `position_ids`, `Qwen3_5TextModel` generates consecutive positions for RoPE and also passes them to `create_causal_mask` for packed-sequence detection. During `torch.compile` graph capture, that detection cannot use tensor values to decide that the mask can be omitted, so an explicit mask remains in the graph. For ordinary unpadded input without a cache, it evaluates to the usual causal lower-triangular mask. Attention remains causal: the constraint is supplied by `attn_mask`, and `is_causal=False` means SDPA is not asked to add an implicit causal mask. The unnecessary explicit mask can nevertheless change kernel dispatch.

Track whether the caller supplied the positions before generating any defaults. Internally generated consecutive positions cannot contain packed-sequence boundaries, so they do not need packed-sequence detection. Keep those positions for RoPE and recurrent attention, but pass text positions to `create_causal_mask` only when the caller supplied them. Ordinary inputs can then reach SDPA with `attn_mask=None, is_causal=True`. Caller-supplied packed positions still produce a block-causal mask for the full-attention layers.

On an NVIDIA RTX 3090 with BF16, the unpatched FX-captured graph selects memory-efficient SDPA, while eager and the patched FX-captured graph select Flash SDPA. Against the same eager reference, the measured hidden-state and parameter-gradient relative L2 differences go from 0.2471% and 0.4154% before the fix to 0% for both after the fix in this experiment.

Related: #44928. This PR is an initial fix for this class of SDPA dispatch issues, addressing the unnecessary causal mask produced from internally generated position IDs under `torch.compile`.

## CPU reproducer: compiled SDPA arguments

The following checks whether ordinary input reaches compiled SDPA with `attn_mask=None, is_causal=True`. It runs the full 24-layer text architecture using the published `Qwen/Qwen3.5-0.8B` configuration and randomly initialized weights, downloading only the configuration. A custom `torch.compile` backend records the SDPA arguments in the captured graph on CPU. With PyTorch 2.14.1, the assertion fails on `main` (`attn_mask=(1, 1, 6, 6), is_causal=False` for each of six full-attention layers) and passes with this patch (`attn_mask=None, is_causal=True` for all six).

<details>
<summary>Reproducer</summary>

```python
"""Assert mask-free compiled SDPA using Qwen3.5-0.8B's published config, no model weights."""
import torch
from transformers import AutoConfig, Qwen3_5TextModel

torch.set_num_threads(2)
torch.manual_seed(0)
config = AutoConfig.from_pretrained("Qwen/Qwen3.5-0.8B").text_config
model = Qwen3_5TextModel._from_config(config, attn_implementation="sdpa", dtype=torch.bfloat16).eval()
calls = []


class Recorder(torch.fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target is torch.nn.functional.scaled_dot_product_attention:
            mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
            causal = kwargs.get("is_causal", args[5] if len(args) > 5 else False)
            calls.append((None if mask is None else tuple(mask.shape), causal))
        return super().call_function(target, args, kwargs)


def backend(graph_module, example_inputs):
    return lambda *args: Recorder(graph_module).run(*args)


compiled = torch.compile(model, backend=backend, fullgraph=True)
with torch.no_grad():
    compiled(torch.tensor([[1, 2, 3, 4, 5, 6]]), use_cache=False)
print("SDPA calls:", calls)
assert len(calls) == 6 and all(mask is None and causal is True for mask, causal in calls)
```
</details>

## NVIDIA: SDPA dispatch and numerical comparison

This experiment checks whether the unnecessary mask introduces a different SDPA path and measurable output/gradient differences, and whether removing it restores the eager path and matching results in the captured graph. It makes two comparisons against the same unpatched eager reference:

- **Unpatched compiled graph vs unpatched eager:** measure the dispatch change and numerical differences when compilation retains the explicit mask.
- **Patched compiled graph vs the same unpatched eager reference:** check whether the fix restores Flash SDPA and eliminates those differences in the captured graph.

All runs use an RTX 3090 (driver 555.42.02, PyTorch 2.14.1+cu126) and the same one-layer BF16 model with four query heads, two KV heads, and sequence length 256. Random weights, input tokens, and loss weights are fixed across runs; SHA-256 fingerprints of all three are checked. The compiled runs use a custom FX interpreter backend to execute the Dynamo graph and record the actual SDPA arguments. The profiler records SDPA operators in both forward and backward.

| Run | SDPA arguments | SDPA forward / backward | Hidden-state relative L2 vs eager | All-parameter-gradient relative L2 vs eager |
| --- | --- | --- | ---: | ---: |
| Unpatched eager (reference) | `attn_mask=None`, `is_causal=True`, native GQA | Flash / Flash | reference | reference |
| Unpatched compiled (FX backend) | explicit causal mask, `is_causal=False`, expanded K/V | efficient / efficient | 0.2471% | 0.4154% |
| Patched compiled (FX backend) | `attn_mask=None`, `is_causal=True`, native GQA | Flash / Flash | 0% | 0% |

Both error columns use `||X_FX - X_eager||₂ / ||X_eager||₂`. For the hidden-state column, `X` is the final hidden state. For the gradient column, `X` is the concatenation of all parameter gradients from the same scalar loss. The eager reference was repeated in a separate process and matched exactly.

The following self-contained script compares eager and FX-captured execution for the Transformers checkout being tested. Run it against the unpatched and patched checkouts with the fixed seeds shown below:

<details>
<summary>NVIDIA BF16 reproducer</summary>

```python
"""Compare eager and compiled Qwen3.5 attention on CUDA using random weights."""
import torch
import torch.nn.functional as F
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel

torch.set_num_threads(2)
torch.manual_seed(314159)
config = Qwen3_5TextConfig(
    vocab_size=256, hidden_size=128, intermediate_size=256,
    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
    head_dim=32, layer_types=["full_attention"], use_cache=False,
    attention_dropout=0.0,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1]},
)
model = Qwen3_5TextModel._from_config(config, attn_implementation="sdpa").to("cuda", torch.bfloat16).eval()
input_ids = (torch.arange(256).reshape(1, -1) % 255 + 1).cuda()
torch.manual_seed(271828)
upstream = torch.randn((1, 256, 128), dtype=torch.float32).cuda()
calls = []


class Capture(torch.fx.Interpreter):
    def call_function(self, target, args, kwargs):
        if target is F.scaled_dot_product_attention:
            mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
            causal = kwargs.get("is_causal", args[5] if len(args) > 5 else False)
            calls.append((None if mask is None else tuple(mask.shape), causal, kwargs.get("enable_gqa", False)))
        return super().call_function(target, args, kwargs)


def backend(gm, example_inputs):
    return lambda *args: Capture(gm).run(*args)


def measure(forward):
    def step():
        model.zero_grad(set_to_none=True)
        out = forward(input_ids=input_ids, use_cache=False).last_hidden_state
        ((out.float() * upstream).sum() / out.numel()).backward()
        return out

    step()  # warmup
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        out = step()
        torch.cuda.synchronize()
    gradients = torch.cat([p.grad.detach().float().flatten() for _, p in sorted(model.named_parameters()) if p.grad is not None])
    ops = sorted(x.key for x in prof.key_averages() if x.key.startswith("aten::_scaled_dot_product"))
    return out.detach().float(), gradients, ops


eager_output, eager_grad, eager_ops = measure(model)
compiled = torch.compile(model, backend=backend, fullgraph=True)
compiled_output, compiled_grad, compiled_ops = measure(compiled)


def metrics(reference, actual):
    diff = actual - reference
    return {"max_abs": diff.abs().max().item(), "relative_l2": (diff.norm() / reference.norm()).item()}


print("PyTorch:", torch.__version__, "device:", torch.cuda.get_device_name())
print("SDPA args (mask shape, is_causal, enable_gqa):", calls[-1])
print("eager operators:", eager_ops)
print("compiled operators:", compiled_ops)
print("hidden-state difference:", metrics(eager_output, compiled_output))
print("parameter-gradient difference:", metrics(eager_grad, compiled_grad))
```
</details>

## Default Inductor: SDPA dispatch check

To verify that the backend change also occurs under the default optimizing compiler, the same NVIDIA model was profiled with `torch.compile(model, fullgraph=True)`. The profiler recorded memory-efficient SDPA in both forward and backward before the fix, and Flash SDPA in both after the fix.

## Tests

- Added a `torch.compile` regression test with an FX interpreter backend using the model tester's small configuration. On both CPU and CUDA it checks SDPA arguments, verifies that packed inputs retain their block-causal mask and match a separately run segment, and compares eager and compiled outputs and parameter gradients. The test requires PyTorch >= 2.14 for mask skipping during compilation.
- On CPU with PyTorch 2.14.1, ran:

  ```bash
  PYTHONPATH=src python -m pytest -q \
    tests/models/qwen3_5/test_modeling_qwen3_5.py::Qwen3_5TextModelTest::test_compiled_sdpa_mask_and_packed_sequence_isolation \
    tests/models/qwen3_5/test_modeling_qwen3_5.py::Qwen3_5TextModelTest::test_linear_attention_multi_token_cached_forward_matches_single_token
  ```

  Both passed. The new regression test fails against unmodified `main`. The compiled SDPA test was also run and passed on RTX 3090 with PyTorch 2.14.1+cu126:

  ```bash
  CUDA_VISIBLE_DEVICES=1 PYTHONPATH=src python -m pytest -q \
    tests/models/qwen3_5/test_modeling_qwen3_5.py::Qwen3_5TextModelTest::test_compiled_sdpa_mask_and_packed_sequence_isolation
  ```
- `make fix-repo` passed all 17 fix-mode checks, including `make style`, with the repository-pinned Ruff version (`0.14.10`).

## Who can review?

Anyone in the community is free to review the PR once the tests have passed. Feel free to tag
members/contributors who may be interested in your PR.
