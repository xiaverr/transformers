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
