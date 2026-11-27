# Qwen3.5 compiled SDPA：PR 文档与迁移入口

此分支包含已验证的修复代码，以及 PR 草稿、提交正文、复现脚本和 CPU/NVIDIA 验证记录。

## 在远端服务器检出

```bash
git clone --branch docs/qwen35-compiled-causal-mask \
  https://github.com/xiaverr/transformers.git transformers-qwen35-pr
cd transformers-qwen35-pr
```

已有 fork 克隆时：

```bash
git fetch origin docs/qwen35-compiled-causal-mask
git switch --track origin/docs/qwen35-compiled-causal-mask
```

后续命令均在仓库根目录执行。

## 分支与版本

- 修复分支：`fix/qwen35-compiled-causal-mask`，当前提交 `beddd8cc6738099efadcb49c51fa7adba2d3f9d1`；功能修复提交为 `f5ccf24924eadad41988b895cb625a44dbfe71c1`。
- 文档分支：`docs/qwen35-compiled-causal-mask`，同步上述修复分支并保存迁移资料。
- 功能修复的上游基线：`1c9278519d5e6fcc1d13044bed63e4ab3448be28`。
- 原始数值实验的未修复基线：`04925af08a729b479998d6ad57886a748d51d878`。

## 文件入口

| 文件 | 用途 |
| --- | --- |
| [PR_DRAFT.md](PR_DRAFT.md) | PR 标题和完整草稿 |
| [PR_BODY.md](PR_BODY.md) | 可直接粘贴到 GitHub 的 PR 正文 |
| [PR_TITLE.txt](PR_TITLE.txt) | PR 标题 |
| [PR_CREATE_URL.txt](PR_CREATE_URL.txt) | 预填标题的跨仓库 PR 创建链接 |
| [HANDOFF.md](HANDOFF.md) | 修复背景、当前状态和后续提交说明 |
| [VALIDATION_CPU_NVIDIA.md](VALIDATION_CPU_NVIDIA.md) | CPU/NVIDIA 环境、前后对比结果和复现命令 |
| [reproduce_qwen35_sdpa.py](reproduce_qwen35_sdpa.py) | CPU 小模型复现，检查普通输入、packed mask 和梯度 |
| [evidence/reproduce_published_config.py](evidence/reproduce_published_config.py) | 使用官方 0.8B 配置、随机权重捕获 SDPA 参数 |
| [evidence/reproduce_cuda_numerics.py](evidence/reproduce_cuda_numerics.py) | NVIDIA BF16 前向输出、梯度及 SDPA 算子对比 |
| [evidence/compare_sdpa.py](evidence/compare_sdpa.py) | 保存 eager、FX、Inductor 的输出、梯度和元数据 |
| [evidence/summarize_sdpa.py](evidence/summarize_sdpa.py) | 校验权重与输入指纹，比较运行结果 |
| [evidence/](evidence/) | 历史验证日志、JSON 元数据、比较结果和配置 |

## 准备 Python 环境

验证使用 Python 3.11 和 PyTorch 2.14.1。先创建环境：

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
```

CPU 环境安装：

```bash
.venv/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cpu
```

NVIDIA 环境安装：

```bash
.venv/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
```

选好 CPU 或 NVIDIA 版本后，安装当前源码和测试依赖：

```bash
.venv/bin/python -m pip install -e '.[testing]'
```

## 运行验证

CPU 小模型复现：

```bash
PYTHONPATH=src .venv/bin/python pr-notes/qwen35-compiled-causal-mask/reproduce_qwen35_sdpa.py
```

官方 0.8B 配置的 CPU 复现会下载配置并随机初始化权重：

```bash
PYTHONPATH=src .venv/bin/python pr-notes/qwen35-compiled-causal-mask/evidence/reproduce_published_config.py
```

CPU 回归测试：

```bash
TRANSFORMERS_TEST_DEVICE=cpu PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/models/qwen3_5/test_modeling_qwen3_5.py::Qwen3_5TextModelTest::test_compiled_sdpa_mask_and_packed_sequence_isolation \
  tests/models/qwen3_5/test_modeling_qwen3_5.py::Qwen3_5TextModelTest::test_linear_attention_multi_token_cached_forward_matches_single_token
```

NVIDIA 回归测试和 BF16 复现，使用服务器上的第 0 张可见显卡：

```bash
CUDA_VISIBLE_DEVICES=0 TRANSFORMERS_TEST_DEVICE=cuda PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/models/qwen3_5/test_modeling_qwen3_5.py::Qwen3_5TextModelTest::test_compiled_sdpa_mask_and_packed_sequence_isolation
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src .venv/bin/python \
  pr-notes/qwen35-compiled-causal-mask/evidence/reproduce_cuda_numerics.py
```

完整的 baseline/patched 对比命令见 [验证说明](VALIDATION_CPU_NVIDIA.md#reproduce)。

## 迁移记录

`evidence/` 保留实验时的原始日志和元数据，其中的旧绝对路径用于标识当时保存的结果。迁移后的运行路径以本说明中的命令为准。新的张量结果写入 `results/`，由复现脚本重新生成；Git 分支保存文本记录和脚本。

校验迁移文件：

```bash
cd pr-notes/qwen35-compiled-causal-mask
sha256sum -c MANIFEST.sha256
```
