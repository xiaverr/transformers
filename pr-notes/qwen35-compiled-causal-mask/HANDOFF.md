# 远端继续工作的上下文

## 修复内容

Qwen3.5 文本模型在省略 `position_ids` 时，会自行生成连续位置供 RoPE 使用。旧实现也把这些位置交给因果 mask 的 packed 序列检测，导致 `torch.compile` 保留显式 mask。修复记录位置是否由调用方提供，只将调用方提供的文本位置交给 `create_causal_mask`。RoPE 和 recurrent attention 继续使用完整的位置数据。

普通无 padding、无 cache 的输入恢复 `attn_mask=None, is_causal=True`；调用方传入 packed 位置时继续生成分段因果 mask。

## 已完成

- 修复分支 `fix/qwen35-compiled-causal-mask` 已推送到 `xiaverr/transformers`，提交为 `a90b0a6a4fcf51a185acb1ebfda604ea537b8f3c`，功能修复和 `nio:` 注释已合并为一个提交。
- 同时修改 modular 源文件和由其生成的 modeling 文件。
- 在现有 Qwen3.5 测试文件中增加一项编译回归测试，覆盖普通输入、packed 序列隔离、前向输出和参数梯度。
- CPU 与 RTX 3090 验证通过，环境和数值结果见 `VALIDATION_CPU_NVIDIA.md`。
- `make fix-repo` 的 17 项 fix-mode 检查通过，提交前再次运行的 `make style` 通过。
- PR 标题、正文和网页创建入口均已准备好。网页提交后的 PR 编号需要以 GitHub 实际状态为准。

## 变更约定

- 修复分支保持一个 commit，commit message 最后一行使用 `Affiliation: NIO` 标明工作单位。

- 本次 PR 新增代码注释使用 `# nio:` 前缀；在 modular 源文件中修改后重新生成 modeling 文件。

- 验证说明使用 CPU 和 NVIDIA 的结果。
- 直接陈述问题、修复、实际观察到的后端变化和前向/反向数值差异。
- `PR_BODY.md` 与 `PR_DRAFT.md` 中从 `# What does this PR do?` 开始的正文保持一致。
- 继续使用已确认的 Related #44928 表述：这是此类 SDPA dispatch 问题的初步修复。

## 继续提交

浏览器打开 `PR_CREATE_URL.txt` 中的链接，将 `PR_BODY.md` 粘贴到描述框，然后创建面向 `huggingface/transformers:main` 的 PR。其来源分支应为 `xiaverr:fix/qwen35-compiled-causal-mask`。

在服务器上修改修复代码时，切回 `fix/qwen35-compiled-causal-mask` 分支；修改迁移资料时使用 `docs/qwen35-compiled-causal-mask` 分支。
