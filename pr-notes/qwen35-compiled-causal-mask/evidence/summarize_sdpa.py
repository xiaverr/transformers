"""Compare saved runs, requiring identical initial weights, input and loss gradient."""

import argparse
import json

import torch


parser = argparse.ArgumentParser()
parser.add_argument("reference")
parser.add_argument("comparison", nargs="+")
args = parser.parse_args()
with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
    reference = torch.load(args.reference, map_location="cpu", weights_only=True)


def stats(x, y):
    x, y = x.float(), y.float()
    delta = x - y
    return {
        "max_abs": delta.abs().max().item(),
        "relative_l2": (torch.linalg.vector_norm(delta) / torch.linalg.vector_norm(x).clamp_min(1e-30)).item(),
        "nonfinite_count": int((~torch.isfinite(y)).sum()),
    }


for path in args.comparison:
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        sample = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("weights_sha256", "input_sha256", "upstream_sha256"):
        if reference["metadata"][key] != sample["metadata"][key]:
            raise ValueError(f"{path}: {key} differs from reference")
    common = set(reference["grads"]) & set(sample["grads"])
    assert common == set(reference["grads"]) == set(sample["grads"])
    all_ref = torch.cat([reference["grads"][name].flatten() for name in sorted(common)])
    all_cmp = torch.cat([sample["grads"][name].flatten() for name in sorted(common)])
    result = {
        "comparison": path,
        "output": stats(reference["output"], sample["output"]),
        "all_parameter_gradients": stats(all_ref, all_cmp),
        "selected_gradients": {},
    }
    for name in (
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "embed_tokens.weight",
    ):
        result["selected_gradients"][name] = stats(reference["grads"][name], sample["grads"][name])
    print(json.dumps(result, indent=2))
