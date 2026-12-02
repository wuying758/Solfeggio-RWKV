# 现有数据全盘整理与统一说明

> 统一产物目录：`new/data/unified-v041/`（被 `.gitignore` 忽略，不进 Git）  
> 统一构建工具：[tools/unify_corpus.py](../tools/unify_corpus.py)  
> 统一标注标准：`dual-gradient-v0.4.1`（见 [standard-v0.4.1.md](../source/solfege/rules/standard-v0.4.1.md)）

---

## 一、统一前各目录都是什么、各自有什么标注

硬盘上原本存在 4 类共 10 余个数据集目录，彼此存在大量来源重合与标准差异：

| 位置 | 大小 | 内容与来源 | 原有标注 / 格式 | 当前定位 |
| --- | ---: | --- | --- | --- |
| `RWKV-7/data/pretrain-v1/` | 3.1 GB | 10 个老来源 55,536 首原曲 × 13 移调（训练 610,602 / 验证 367 / 测试 596） | `deepear-abc-corpus-v2`，已重标 `v0.4.1`；**仅含 `major` / `natural_minor` / `*`（15% 随机屏蔽）**，无五声/教会调式，R5 原曲仅 13 首 | **已合入统一库**（保留其验证/测试切分防泄漏） |
| `RWKV-7/data/joint-v041-r5/` | 1.8 GB | 46,757 条联合微调数据（`replay` 45,541 + `fact` 916 + `supplemental` 143 + `rhythm5` 27） | `rwkv-joint-condition-release-v1`（`v2` 条件格式，含 9 类特殊调式目标与 27 首 Claude 读谱审核 R5） | **已合入统一库**；也是当前唯一现成微调 release |
| `RWKV-7/data/qwen-*` | — | `qwen-pilot-v1`（2,048）、`qwen-instructions-v1`（1,216） | Qwen 分词与中文指令子集 | 废弃支线（不再使用） |
| `data/processed/` | 150 MB | 10 个早期来源 336,548 条原始单声部 ABC（IrishMAN、The Session、Humdrum、Norbeck、Lieder、Bach370、Nottingham） | **只有 `id`、`key`、`abc`**（保留原生 `K:Ador`/`K:Dmix`），**无 P/R 难度标** | **已合入统一库** |
| `data/yidiao/` + `.zip` | 1.9 GB | `data/processed/` 展开的 15 调移调单声部 | `id`、`key`、`abc`，无 P/R 标 | 衍生展开产物（建训练集时可再移调，不必作为独立源） |
| `data/raw/deep-ear-handoff/handoff/v-yidiao/` | 13 GB | 交接版 20 源单逻辑声部（含 `pdmx`、`essen`、`chinese_folk_anthology`、`jrp`、`dcml`、`asap`、`atepp`、`repair-*` 等，文档记 85.3 万声部 / 936 万移调） | `id`、`collection`、`key`、`abc`（多以 `C` 为参考大调），无 P/R 标 | **已合入统一库（`C/` 参考调全量扫描）** |
| `data/handoff-full-2026-09-26/` | 24 GB | 本机重跑的 22 源完整总谱 `v-1` + 单声部 `v-yidiao`（在上面基础上多出 `guqin` 71、`seils` 30、`mtd` 2,067、`chinese_folk_omr` 10,315、`thesession` 等） | `id`、`source`、`score_id`、`voice`、`key`、`abc`，无 P/R 标 | **已合入统一库（`C/` 参考调全量扫描）** |
| `data/handoff-repro/` & `handoff-converted/` | 1.0 GB | 早期小批复现与 DCML/OSSQ 中间 MusicXML | 中间产物 | 已被 `handoff-full` 覆盖 |
| `data/packages/Sight-Singing-Gen-data.zst` | 273 MB | 10 月底旧 `v0.2` 四阶段打包数据集 | 旧版 `v0.2` 标签 | 历史过时归档 |
| `data/raw/`（除 `deep-ear-handoff` 外） | 69 GB | 原始仓库与 ZIP（含未转 ABC 的 `lakh-midi`、`gigamidi`、`giantmidi-piano`、`maestro-v3.0.0`、`pop909`、`openewld`） | 原始格式，无难度标 | 原始存档（MIDI 演奏库暂未接入） |

---

## 二、统一整理结果（`new/data/unified-v041/`）

运行 `unify_corpus.py` 跨全部 5 个单声部源池共扫描 **934,108** 条非重复文本记录，按移调不变音乐指纹 `fingerprint` 去重 **92,735** 条后，统一按 `dual-gradient-v0.4.1` 标定为两个文件（共 **658 MB**）：

- `classified.jsonl`（352 MB）：**279,472 首** 唯一且完全可定级的单声部旋律（相比原 `pretrain-v1` 的 55,536 首扩大 **5.0 倍**）。
- `uncovered.jsonl`（306 MB）：**213,648 首** 语法合法但超出当前 v0.4.1 规则范围的旋律（保留 `holds` 原因）。
- 其余记录因含和弦/多声部叠置（如 PDMX 大量钢琴和弦）、OMR 断连延音线/拍子损坏（如 `chinese_folk_omr`）或语法符号 `$` 被拒。

### 1. 统一后每条记录包含哪些标注字段

- **身份与防泄漏切分**：`id`、`pool`（来源池）、`source`、`group_id`、`split`（原 `pretrain-v1` / `joint-v041-r5` 的 `validation` 430 / `test` 647 / `train` 50,504 原样保留；其余新汇入曲目统一标为 `candidate` 441,539）。
- **结构与长度**：`token_len`（其中 `classified` 中 **232,846** 条 ≤ 1,024 token）、`is_original_end`、`fp`（16 字节音乐指纹哈希）。
- **`label`（`dual-gradient-v0.4.1` 全套标注）**：
  - `pitch`（P1–P5）、`pitch_peak`（1–5）、`rhythm`（R1–R5）、`rhythm_peak`（1–5）、`level`
  - `tonality`（`tonic`、`mode`、`scale_compatible`、`melodic_minor_check`）
  - `length`（`target_bars`）、`meter`（`initial`、`sequence`）、`tempo`、`holds`
- **`compatible_modes`（本次补充标注）**：逐曲检查整曲音集兼容且末音落于主音的 9 类特殊调式（如 `["gong:C", "zhi:G"]`）。

### 2. 难度与调式分布（`classified.jsonl`，共 279,472 首）

- **P 分布**：`P1` 70,171 ｜ `P2` 60,069 ｜ `P3` 45,321 ｜ `P4` 73,845 ｜ `P5` 30,066
- **R 分布**：`R1` 94,092 ｜ `R2` 105,971 ｜ `R3` 54,724 ｜ **`R4` 24,477** ｜ **`R5` 208**（P1–P5 分别有 35 / 41 / 38 / 45 / 49 首，不再为 0！）
- **4/4、8 小节、无 hold、调式音阶兼容且 ≤1024 token 的高纯度核心子集**（P1–P5 × R1–R5）：
  - `P1`: `[911, 909, 300, 47, 14]`
  - `P2`: `[588, 587, 362, 46, 13]`
  - `P3`: `[520, 448, 214, 60, 0]`
  - `P4`: `[197, 325, 108, 46, 0]`
  - `P5`: `[126, 147, 77, 27, 0]`
  *(其中声明调式为 `major` 4,921、`natural_minor` 524、`dorian` 366、`mixolydian` 261)*
- **显式声明调式（全量 `classified`）**：`major` 231,580、`natural_minor` 24,976、**`dorian` 14,961**、**`mixolydian` 7,723**、`phrygian` 194、`lydian` 38（此前 `pretrain-v1` 仅有大/小调）。
- **音集兼容 + 末音主音的特殊调式（4/8/16 小节子集）**：
  `mixolydian` 16,623（含 R4:442, R5:22）、`dorian` 13,119（R4:354, R5:14）、`lydian` 6,292（R4:209, R5:8）、`phrygian` 6,078（R4:187, R5:2）、**`gong` 2,265**（R4:77, R5:4）、**`zhi` 1,874**（R4:58, R5:1）、**`shang` 1,552**（R4:48, R5:1）、**`yu` 1,460**（R4:41, R5:1）、**`jue` 958**（R4:16, R5:1）。
- **主要来源构成（`unique_classified`）**：`irishman_train` 117,174 + `irishman` 450 + `irishman_validation` 1,098、`pdmx` 76,067、`thesession` 28,834 + `the_session` 3,468、`humdrum` 19,438 + `humdrum_full` 13,800 + `humdrum_bach` 835 + `humdrum_corelli` 429、`essen` 7,068、`bach370` 2,994、`norbeck` 2,555、`openscore_lieder` 1,277 + `lieder` 966、`deep_ear_fact` 1,153、`mtd` 670、`dcml` 489、`nottingham` 202、`asap` 133、`seils` 111、`chinese_folk_anthology` 105、`chinese_folk_omr` 96、`r5-review` 27、`atepp` 24。

### 3. `uncovered.jsonl` 的主要卡点（213,648 首）

- `internal_pickup_uncovered`：82,428
- `jump_over_octave`：80,614
- `meter_change_uncovered`：26,138
- `meter_grouping_unresolved`：25,240
- `key_change_uncovered`：20,443
- `subdivision_uncovered`：8,560
- `undeclared_key`：4,941（其中**仅因未声明调号且节奏可判级的只有 555 条**，主要在 `irishman_train` 464、`humdrum_full` 57、`humdrum` 32）
- `unexpanded_ornament`：4,892
