# Solfeggio-RWKV

[English](README.md) | **简体中文**

基于 **RWKV-7 (`x070`)** 的可控单声部视唱练耳与 ABC 乐谱生成模型，支持双梯度音高/节奏难度分级（`P1–P5 × R1–R5`，见 [standard-v0.4.1](source/solfege/rules/standard-v0.4.1.md)）、中国五声与文艺复兴中古调式支持（`gong/shang/jue/zhi/yu`、`dorian/phrygian/lydian/mixolydian`）、定制 BF16 CUDA 训练算子及 CUDAGraph 逐 token 循环推理。

## 项目结构

```text
Solfeggio-RWKV/
├── train.py / prepare.py              # 四阶段训练与微调数据准备入口
├── generate.py / evaluate.py          # 受控 ABC 采样与 61 项固定生成评测
├── evaluate_grid.py / rescore.py      # 多随机种子 P×R 网格评测与离线重评
├── review.py                          # 本地网页端乐谱与音频试听审核服务
├── configs/                           # 各阶段超参数配置（含 512d 与 768d）
├── docs/DATA_INVENTORY.md             # 多源语料盘点与 v0.4.1 统一标注分布
├── source/solfege/
│   ├── notation/                      # ABC 词法/语法解析、调性规则与 295 项无损事件词表
│   ├── rules/                         # dual-gradient-v0.4.1 自动难度定级引擎与规则文档
│   ├── backends/x070/                 # RWKV-7 模型实现与定制 BF16 CUDA 训练核
│   ├── generation/                    # v2 显式条件校验与 CUDAGraph 实时推理
│   ├── training/                      # pretrain / conditional / joint / tonal 四阶段数据流与训练循环
│   └── review/                        # 人工审核服务后端与静态页面
├── tools/                             # 语料去重统一、五声/中古恢复、无损 R5 切段、pretrain-v2 建库
└── tests/                             # 自动化单元测试与集成测试
```

## 快速开始

```bash
git clone https://github.com/wuying758/Solfeggio-RWKV.git
cd Solfeggio-RWKV

conda create -n rwkv-abc python=3.11 -y
conda activate rwkv-abc
pip install -r requirements.txt
source env.sh

# 运行纯 CPU 单元测试
CUDA_VISIBLE_DEVICES="" pytest tests -q
```

## 主要入口与功能

| 入口脚本 | 用途 |
| --- | --- |
| `tools/unify_corpus.py` | 对多来源原始 ABC 语料按音乐指纹去重，并统一按 `v0.4.1` 标注输出至 `data/unified-v041/`（支持 `--recover-dollar` 与 `--resume`） |
| `tools/ingest_rare_modes.py` | 自动恢复等长小节的 `chinese-folk-omr` 五声民歌与 `/2` 拍号缩放的 `jrp`/`project_1520s` 中古调式片段并合入 `data/unified-v041/` |
| `tools/ingest_lossless_r5.py` | 从非纯净父曲中无损切分 `4/8/16` 小节纯净 `R5` 片段补充进 `data/unified-v041/` |
| `tools/build_pretrain_v2.py` | 生成规划（`--plan-only`）、做 12 音滑窗双向防泄漏查重及留出隔离，并展开 13 个调写入 `data/pretrain-v2/`（支持 `--resume` 断点恢复） |
| `train.py` | 执行 `pretrain` / `conditional` / `joint` / `tonal` 训练（支持 `--config`、`--data`、`--out`、`--source`、`--resume`） |
| `generate.py` | 按指定 `(P, R, tonic, mode, B, M, Q)` 条件从检查点采样生成 ABC 乐谱 |
| `evaluate.py` / `evaluate_grid.py` | 运行固定 61 项评测或多随机种子 `P×R` 网格对比评测 |
| `prepare.py` / `review.py` | 准备后段微调数据集（`continue` / `conditional` / `joint` / `tonal` / `r5-candidates`）及启动本地审核界面 |

## 数据规模与训练说明

- **大体积文件与外部原始语料不入库**：`data/`、`models/`、`runs/` 与 `.cache/` 均已由 [`.gitignore`](.gitignore) 忽略。其中 `tools/unify_corpus.py`、`tools/ingest_rare_modes.py`、`tools/ingest_lossless_r5.py` 用于从原始多源 ABC/MusicXML 数据目录（及外部转换脚本 `xml2abc.py`）重建语料，默认读取同级工作目录 `../data/` 与 `../RWKV-7/data/`；第三方原始曲库需自行准备，本仓库不包含原始数据文件。
- **统一语料库（`data/unified-v041/`）**：共 `371,502` 条已分级单声部旋律（另含 `275,907` 条 `uncovered`），覆盖 26 个数据源，详见 [`docs/DATA_INVENTORY.md`](docs/DATA_INVENTORY.md)。
- **第二版预训练集（`data/pretrain-v2/`）**：覆盖 `222,935` 个独立音乐聚类，13 调展开后包含 `2,785,847` 条训练样本（约 `14.76 亿` 监督 tokens）、`1,779` 条全风格验证样本、`585` 条测试样本，以及独立留出的 `70` 组 / `368` 条五声、中古调式与自然 `R5` 评测集。
- **训练配置**：详见 [`configs/README.md`](configs/README.md)（其中 [`configs/pretrain-v2-w768.json`](configs/pretrain-v2-w768.json) 为 `12L × 768d` 主力预训练配置，`micro_batch=8, accumulation=2`，共 `40,000` 步）。

## 开源许可

本项目采用 **Apache License 2.0** 开源，详见根目录 [`LICENSE`](LICENSE)、[`LICENSES.md`](LICENSES.md) 与上游声明 [`source/solfege/backends/x070/LICENSE.upstream`](source/solfege/backends/x070/LICENSE.upstream)。
