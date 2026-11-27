# CPU and NVIDIA validation: Qwen3.5 compiled SDPA

The baseline's explicit mask evaluates to the correct causal lower triangle. Its unnecessary construction changes SDPA dispatch under `torch.compile`. The patch uses the source of position IDs to skip packed-sequence detection for internally generated consecutive positions.

## Setup

- Numerical experiments used Transformers `main` baseline `04925af08a729b479998d6ad57886a748d51d878` and a patched worktree based on that commit. The submitted fix is `f5ccf24924eadad41988b895cb625a44dbfe71c1`, rebased onto upstream `1c9278519d5e6fcc1d13044bed63e4ab3448be28`.
- CPU: Intel Xeon E5-2680 v4; PyTorch `2.14.1+cpu`.
- NVIDIA: GeForce RTX 3090, driver `555.42.02`, PyTorch `2.14.1+cu126`, Triton `3.8.0`.
- Model: one full-attention Qwen3.5 text layer, 4 query heads / 2 KV heads, sequence length 256, no padding or cache, dropout 0; randomly initialized weights. FP32 and BF16 were tested separately.
- Each comparison uses the same initial weights, input tokens and upstream loss weights. The SHA-256 fingerprints stored with each run were checked before comparing tensors. The scalar loss is the mean of the final hidden state multiplied by fixed random weights. All parameter gradients are concatenated for the gradient relative-L2 metric.
- `relative L2 = ||comparison - eager||₂ / ||eager||₂`. Maximum absolute differences and per-parameter results are retained in the evidence files. The output is the model's final hidden state, not logits.
- Profiler names identify the PyTorch attention operations selected in the forward and backward.

## CUDA: captured graph with SDPA executed directly

For these rows, `torch.compile(fullgraph=True)` uses an FX interpreter backend. It runs the captured graph and SDPA on the GPU, while recording the arguments. It deliberately avoids Inductor's additional operator transformations.

| BF16 run | SDPA arguments | Profiler forward / backward | Hidden-state relative L2 vs eager | All-parameter gradient relative L2 vs eager |
| --- | --- | --- | ---: | ---: |
| Baseline eager | mask `None`, `is_causal=True`, GQA on | Flash / Flash | reference | reference |
| Baseline compiled | boolean `[1, 1, 256, 256]`, `is_causal=False`, GQA off | efficient / efficient | 0.2471% | 0.4154% |
| Patched compiled | mask `None`, `is_causal=True`, GQA on | Flash / Flash | 0% | 0% |

The baseline compiled graph expands K/V from 2 to 4 heads and disables `enable_gqa`; the other two use 2 KV heads with GQA enabled. The eager BF16 reference was repeated in a separate process and produced identical outputs and gradients.

For the NVIDIA FP32 case, all three captured-graph runs selected efficient attention; their outputs and parameter gradients were identical.

## Default Inductor compiler

These runs use `torch.compile(..., backend="inductor", fullgraph=True)`, including its forward and backward graph transformations. Relative L2 values compare with the same uncompiled eager run as above.

| Device / dtype | Baseline compiled: output / gradients | Patched compiled: output / gradients | Profiled SDPA forward / backward, baseline → patch |
| --- | --- | --- | --- |
| RTX 3090 / BF16 | 0.4341% / 0.5996% | 0.4371% / 0.6014% | efficient / efficient → Flash / Flash |
| RTX 3090 / FP32 | 1.265e-7 / 2.477e-7 | 1.265e-7 / 2.454e-7 | efficient / efficient → efficient / efficient |
| CPU / BF16 | 0.4356% / 0.5967% | 0.4356% / 0.5927% | CPU Flash / CPU Flash → CPU Flash / CPU Flash |
| CPU / FP32 | 1.717e-7 / 3.172e-7 | 1.717e-7 / 3.176e-7 | CPU Flash / CPU Flash → CPU Flash / CPU Flash |

Percent signs are shown only in the BF16 rows; FP32 values are fractions. In separate-process repeats, the RTX 3090 BF16 baseline and patched Inductor runs each reproduced their own outputs and gradients exactly. On this CPU, the Flash CPU operator was selected for both mask forms. The CPU FX-interpreter BF16 comparison had 0% output and 0.2263% gradient relative L2 before the patch, and 0% / 0% after it.

## Reproduce

Run from the repository root on the documentation branch, using the Python environment prepared in [README.md](README.md). Create a separate checkout of the measured baseline:

```bash
git worktree add --detach ../transformers-qwen35-baseline 04925af08a729b479998d6ad57886a748d51d878
```

`compare_sdpa.py` writes tensors to `.pt` and SDPA arguments, profiler operations and fingerprints to `.pt.json`. The following commands regenerate the BF16 CUDA FX comparison from the baseline and patched source trees:

```bash
QWEN35_NOTES=pr-notes/qwen35-compiled-causal-mask
mkdir -p "$QWEN35_NOTES/results"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=../transformers-qwen35-baseline/src \
  .venv/bin/python "$QWEN35_NOTES/evidence/compare_sdpa.py" \
  --device cuda --dtype bfloat16 --mode eager --output "$QWEN35_NOTES/results/baseline-eager.pt"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=../transformers-qwen35-baseline/src \
  .venv/bin/python "$QWEN35_NOTES/evidence/compare_sdpa.py" \
  --device cuda --dtype bfloat16 --mode fx --output "$QWEN35_NOTES/results/baseline-fx.pt"
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src \
  .venv/bin/python "$QWEN35_NOTES/evidence/compare_sdpa.py" \
  --device cuda --dtype bfloat16 --mode fx --output "$QWEN35_NOTES/results/patched-fx.pt"
.venv/bin/python "$QWEN35_NOTES/evidence/summarize_sdpa.py" \
  "$QWEN35_NOTES/results/baseline-eager.pt" \
  "$QWEN35_NOTES/results/baseline-fx.pt" "$QWEN35_NOTES/results/patched-fx.pt"
```

For the default compiler comparison, run both source trees with `--mode inductor` and compare against the same eager reference. For CPU runs use `--device cpu`; for FP32 use `--dtype float32`.

The repository regression test was also run using the CPU and CUDA PyTorch environments. It checks compiled SDPA arguments, packed full-attention isolation, and eager-versus-compiled hidden states and parameter gradients in FP32. The tests use randomly initialized weights.
