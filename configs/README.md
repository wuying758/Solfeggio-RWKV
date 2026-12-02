# 训练配置

- `pretrain.json`：随机初始化，25,000 步，学习率 6e-4 → 3e-5。
- `pretrain-continue.json`：已有基座补训，预算 2,000 步，学习率 3e-5 → 3e-6，微批量 8，每 250 步保存和验证。
- `conditional.json`：条件微调，1,000 步，学习率 3e-5 → 3e-6。
- `joint.json`：联合微调，1,000 步，学习率 1e-5 → 1e-6，微批量 1、累积 8 次。
- `tonal.json`：调性微调，376 步，学习率 1e-5 → 1e-6。

四个阶段均使用 12 层、512 隐层、1024 上下文与 295 项词表。`micro_batch × accumulation` 为每次参数更新的样本数。
