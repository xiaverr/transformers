"""Capture SDPA dispatch and outputs/gradients for a deterministic tiny Qwen3.5.

Run in separate processes against baseline and patched source trees. The `fx`
backend executes Dynamo's graph through an FX interpreter, making it possible to
capture the actual SDPA parameters without monkeypatching the compiled graph.
The `inductor` backend is the actual PyTorch optimizing compiler.
"""

import argparse
import contextlib
import hashlib
import json
from unittest.mock import patch

import torch
import torch.nn.functional as F

import transformers
from transformers import Qwen3_5TextConfig, Qwen3_5TextModel


parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
parser.add_argument("--mode", choices=["eager", "fx", "inductor"], required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--length", type=int, default=256)
args = parser.parse_args()

torch.set_num_threads(2)
torch.manual_seed(314159)
torch.use_deterministic_algorithms(False)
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
model = (
    Qwen3_5TextModel._from_config(config, attn_implementation="sdpa")
    .to(device=args.device, dtype=getattr(torch, args.dtype))
    .eval()
)
ids = (torch.arange(args.length).reshape(1, -1) % 255 + 1).to(args.device)
torch.manual_seed(271828)
upstream = torch.randn((1, args.length, 128), dtype=torch.float32).to(device=args.device)
calls = []
original_sdpa = F.scaled_dot_product_attention


def tensor_bytes(tensor):
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()


weights_hash = hashlib.sha256()
for name, parameter in model.named_parameters():
    weights_hash.update(name.encode())
    weights_hash.update(tensor_bytes(parameter))
fingerprints = {
    "weights_sha256": weights_hash.hexdigest(),
    "input_sha256": hashlib.sha256(tensor_bytes(ids)).hexdigest(),
    "upstream_sha256": hashlib.sha256(tensor_bytes(upstream)).hexdigest(),
}


def record(args_, kwargs):
    mask = kwargs.get("attn_mask", args_[3] if len(args_) > 3 else None)
    causal = kwargs.get("is_causal", args_[5] if len(args_) > 5 else False)
    calls.append(
        {
            "query_shape": list(args_[0].shape),
            "key_shape": list(args_[1].shape),
            "value_shape": list(args_[2].shape),
            "enable_gqa": kwargs.get("enable_gqa", False),
            "attn_mask": None if mask is None else list(mask.shape),
            "is_causal": causal,
        }
    )


def eager_sdpa(*a, **kw):
    record(a, kw)
    return original_sdpa(*a, **kw)


class Recorder(torch.fx.Interpreter):
    def call_function(self, target, a, kw):
        if target is original_sdpa:
            record(a, kw)
        return super().call_function(target, a, kw)


def capture_backend(graph_module, example_inputs):
    return lambda *a: Recorder(graph_module).run(*a)


if args.mode == "eager":
    forward = model
    interception = patch.object(F, "scaled_dot_product_attention", eager_sdpa)
elif args.mode == "fx":
    forward = torch.compile(model, backend=capture_backend, fullgraph=True)
    interception = contextlib.nullcontext()
else:
    forward = torch.compile(model, backend="inductor", fullgraph=True)
    interception = contextlib.nullcontext()


def step():
    model.zero_grad(set_to_none=True)
    result = forward(input_ids=ids, use_cache=False).last_hidden_state
    loss = (result.float() * upstream).sum() / result.numel()
    loss.backward()
    return result


with interception:
    step()  # warm up graph capture and kernels; excluded from the profile
    calls.clear()
    if args.device == "cuda":
        torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU]
    if args.device == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with torch.profiler.profile(activities=activities) as prof:
        result = step()
        if args.device == "cuda":
            torch.cuda.synchronize()

ops = sorted({ev.key for ev in prof.key_averages() if "attention" in ev.key.lower()})
parameters = {name: p.grad.detach().float().cpu() for name, p in model.named_parameters() if p.grad is not None}
metadata = {
    "torch": str(torch.__version__),
    "transformers": transformers.__version__,
    "device": args.device,
    "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
    "dtype": args.dtype,
    "mode": args.mode,
    "length": args.length,
    **fingerprints,
    "sdpa_arguments": calls if args.mode != "inductor" else "use fx mode to inspect arguments",
    "attention_profiler_ops": ops,
    "saved": args.output,
}
torch.save({"output": result.detach().float().cpu(), "grads": parameters, "metadata": metadata}, args.output)
with open(args.output + ".json", "w", encoding="utf-8") as outfile:
    json.dump(metadata, outfile, indent=2)
print(json.dumps(metadata, indent=2))
