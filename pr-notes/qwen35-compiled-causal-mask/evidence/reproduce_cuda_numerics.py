"""Compare eager and compiled Qwen3.5 attention on CUDA using random weights."""

import torch
import torch.nn.functional as F

from transformers import Qwen3_5TextConfig, Qwen3_5TextModel


torch.set_num_threads(2)
torch.manual_seed(314159)
config = Qwen3_5TextConfig(
    vocab_size=256,
    hidden_size=128,
    intermediate_size=256,
    num_hidden_layers=1,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=32,
    layer_types=["full_attention"],
    use_cache=False,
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
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        out = step()
        torch.cuda.synchronize()
    gradients = torch.cat(
        [p.grad.detach().float().flatten() for _, p in sorted(model.named_parameters()) if p.grad is not None]
    )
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
