# RWKV-7 视唱生成（新独立基线）

本目录为独立 Git 管理的 `RWKV-7` 净版工作区（仅保留主线训练、评测与数据处理代码，不含旧权重、历史运行日志及 Qwen 实验）。

## 环境与入口

```bash
cd /home/wuyinghao/Desktop/wq/new
source env.sh
```

| 入口 | 用途 |
| --- | --- |
| `train.py` | 预训练与微调（`pretrain` / `conditional` / `joint` / `tonal`） |
| `prepare.py` | 数据构建、重标、R5 候选生成与审核入库 |
| `generate.py` | 检查点采样生成 ABC |
| `evaluate.py` | 61 项固定生成评测 |
| `evaluate_grid.py` | 多随机种子 P×R 网格评测与基线对比 |
| `rescore.py` | 已有生成结果的离线重评 |
| `review.py` | 本地浏览器谱面与音频审核 |
| `tools/coverage_report.py` | 联合数据 `(mode, P, R)` 覆盖缺口统计 |
| `tools/unify_corpus.py` | 跨源去重并按 `v0.4.1` 统一标注为 `data/unified-v041/` |

## 数据链接与当前状态

- 完整数据资产盘点与统一分布见 [docs/DATA_INVENTORY.md](docs/DATA_INVENTORY.md)。
- `data/unified-v041/`：统一去重标注后的总单声部库（279,472 条 `classified` + 213,648 条 `uncovered`）。
- `data/pretrain-v1` → 复用 `../RWKV-7/data/pretrain-v1`（`dual-gradient-v0.4.1` 重标预训练语料，610,602 条训练样本；条件仅含 `major` / `natural_minor` 与 15% `*` 屏蔽）
- `data/joint-v041-r5` → 复用 `../RWKV-7/data/joint-v041-r5`（46,757 条联合微调数据，含 27 首 R5 候选）
- 当前尚未启动从头训练，无检查点。
