# 训练配置

- `pretrain.json`：随机初始化（`12L × 512d`），25,000 步，学习率 6e-4 → 3e-5。
- `pretrain-v2-w768.json`：`pretrain-v2` 主力从头预训练（`12L × 768d`），40,000 步、`micro_batch=8, accumulation=2`（每步 16 条），学习率 4e-4 → 2e-5，每 2,000 步保存并验证全风格 `validation`。
- `pretrain-continue.json`：已有基座补训，预算 2,000 步，学习率 3e-5 → 3e-6，微批量 8，每 250 步保存和验证。
- `conditional.json`：条件微调，1,000 步，学习率 3e-5 → 3e-6。
- `joint.json`：联合微调，1,000 步，学习率 1e-5 → 1e-6，微批量 1、累积 8 次。
- `tonal.json`：调性微调，376 步，学习率 1e-5 → 1e-6。

除明确标注为 `w768` 的配置外，默认阶段配置均使用 12 层、512 隐层、1024 上下文与 295 项词表。`micro_batch × accumulation` 为每次参数更新的样本数。
