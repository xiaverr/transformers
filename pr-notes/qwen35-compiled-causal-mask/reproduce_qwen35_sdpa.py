"""Reproduce Qwen3.5's torch.compile SDPA mask behavior on CPU.

Tested with the patched Transformers main checkout and PyTorch 2.14.1. No weights are downloaded.
The `simulated old` run supplies internally generated positions to the mask
constructor in the ordinary input case. The checkout contains the actual fix.
"""

import torch
import torch.nn.functional as F

import transformers
import transformers.models.qwen3_5.modeling_qwen3_5 as modeling
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel


torch.set_num_threads(1)
torch.manual_seed(42)
config = Qwen3_5TextConfig(
    vocab_size=64,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=4,
    head_dim=16,
    layer_types=["full_attention"],
    use_cache=False,
    attention_dropout=0.0,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 0]},
)
config._attn_implementation = "sdpa"
model = Qwen3_5TextModel(config).eval()
ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
packed_positions = torch.tensor([[0, 1, 2, 0, 1, 2]])


class SDPARecorder(torch.fx.Interpreter):
    def __init__(self, graph_module, calls):
        super().__init__(graph_module)
        self.calls = calls

    def call_function(self, target, args, kwargs):
        if target is F.scaled_dot_product_attention:
            mask = kwargs.get("attn_mask", args[3] if len(args) > 3 else None)
            causal = kwargs.get("is_causal", args[5] if len(args) > 5 else False)
            self.calls.append((None if mask is None else mask.detach().clone(), causal))
        return super().call_function(target, args, kwargs)


def run_compiled(position_ids=None, simulate_old=False):
    calls = []

    def backend(graph_module, example_inputs):
        return lambda *args: SDPARecorder(graph_module, calls).run(*args)

    # Recreate the old mask argument for this no-cache case. The model still
    # generates positions for RoPE. Explicit packed positions are unchanged.
    original = modeling.create_causal_mask
    if simulate_old and position_ids is None:

        def mask_with_generated_positions(**kwargs):
            inputs = kwargs["inputs_embeds"]
            kwargs["position_ids"] = torch.arange(inputs.shape[1], device=inputs.device).unsqueeze(0)
            return original(**kwargs)

        modeling.create_causal_mask = mask_with_generated_positions
    try:
        torch._dynamo.reset()
        compiled = torch.compile(model, backend=backend, fullgraph=True)
        model.zero_grad(set_to_none=True)
        output = compiled(input_ids=ids, position_ids=position_ids, use_cache=False).last_hidden_state
        loss = (output * torch.linspace(-1, 1, output.numel()).reshape_as(output)).sum()
        loss.backward()
        grad = model.embed_tokens.weight.grad.detach().clone()
    finally:
        modeling.create_causal_mask = original
    assert len(calls) == 1, f"Expected one SDPA call, got {len(calls)}"
    return output.detach(), grad, calls[0]


def show(label, call):
    mask, causal = call
    print(
        f"{label}: attn_mask={'None' if mask is None else str(tuple(mask.shape)) + ' ' + str(mask.dtype)}, is_causal={causal}"
    )
    if mask is not None:
        print(mask[0, 0].to(torch.int32))


print(f"torch={torch.__version__}, transformers={transformers.__version__}")
old_out, old_grad, old_call = run_compiled(simulate_old=True)
fixed_out, fixed_grad, fixed_call = run_compiled()
packed_out, _, packed_call = run_compiled(position_ids=packed_positions)
show("simulated old / ordinary compiled", old_call)
show("fixed / ordinary compiled", fixed_call)
show("fixed / packed compiled", packed_call)
assert old_call[0] is not None and old_call[1] is False
assert fixed_call == (None, True)
mask, causal = packed_call
expected = torch.tensor(
    [
        [1, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [1, 1, 1, 0, 0, 0],
        [0, 0, 0, 1, 0, 0],
        [0, 0, 0, 1, 1, 0],
        [0, 0, 0, 1, 1, 1],
    ],
    dtype=torch.bool,
)
assert mask is not None and causal is False and torch.equal(mask[0, 0], expected)
with torch.no_grad():
    second = model(input_ids=ids[:, 3:], use_cache=False).last_hidden_state
assert torch.allclose(packed_out[:, 3:], second, atol=1e-5, rtol=1e-5)
print(f"ordinary max |output difference| = {(old_out - fixed_out).abs().max().item():.9g}")
print(f"ordinary max |embedding gradient difference| = {(old_grad - fixed_grad).abs().max().item():.9g}")
print(
    f"packed second segment max |output difference vs standalone| = {(packed_out[:, 3:] - second).abs().max().item():.9g}"
)
print("All checks passed.")
