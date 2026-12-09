# 现有数据全盘整理与统一说明

> 统一产物目录：`new/data/unified-v041/`（被 `.gitignore` 忽略，不进 Git）  
> 统一构建工具：[tools/unify_corpus.py](../tools/unify_corpus.py) 、[tools/ingest_rare_modes.py](../tools/ingest_rare_modes.py) 、[tools/ingest_lossless_r5.py](../tools/ingest_lossless_r5.py)  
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

运行 [unify_corpus.py](../tools/unify_corpus.py) 、[ingest_rare_modes.py](../tools/ingest_rare_modes.py) 与 [ingest_lossless_r5.py](../tools/ingest_lossless_r5.py) 依次完成：
1. **五源池主扫 + `--recover-dollar` 清理 `$` 换行符**：跨 934,108 条基础扫描与 386,038 条含 `$` 重扫，指纹去重后得 `339,374` 条 `classified`（挽回 `pdmx +59,295`、`dcml +274`、`seils +111` 等 `+59,902` 首）；
2. **稀有调式专向补量**：
   - **`chinese-folk-songs-omr` 等长小节全自动恢复**：从 `10,481` 份 `.musicxml` 中清掉单音自连音并仅筛取中间小节拍长严格一致（修正被错标为 `4/4` 的 `2/4`/`3/4`/`3/8` `<time>`）的乐曲，零手修合入 **`+1,335` 首**（其中 `1,300` 首进纯净 `B<=32` 池，严格 5 音五声占 `726` 首：`zhi 338`、`gong 157`、`yu 103`、`shang 94`、`jue 34`）；
   - **`jrp` + `project_1520s` 文艺复兴中古调式**：将古代 `2/1`、`3/1` 等全音符拍号按 `/2` 等比缩为 `2/2`、`3/2` 并从超长乐章中按同调同拍切出校验通过的 8/16 小节乐段（共享母曲 `group_id` 防泄漏），扫描 `8,616` 首合入 **`+30,643` 段**（`jrp +25,176`、`project_1520s +5,467`；其中 `17,756` 段进纯净 `B<=32` 池，严格 7 音中古调式新增 `dorian 1,800`、`mixolydian 1,646`、`phrygian 1,573`、`locrian 1,149`、`lydian 977`）。
3. **无损 `R5` 切片抢救（`lossless_r5`）**：从既有的 `classified` 非纯净 `R5` 与 `uncovered` 已含 `S5` 曲目（`724` 份母谱）中，按整小节无损切出 `4/8/16` 小节、无 `hold` 且不越反复/换调边界的完整 `R5` 片段（共享母曲 `group_id` 与切分），去重后净补入 **`+150` 段**（其中 `scale_compatible=True` 进纯净池 **`+90` 段**、对应新增 `70` 个独立纯净 `R5` 曲目组；`scale_compatible=False` **`+60` 段**，来自 `pdmx 49`、`irishman_train 43`、`humdrum_full 34`、`humdrum 22`、`irishman_validation 1`、`the_session 1`）。

最终按 `dual-gradient-v0.4.1` 标定为两个文件：

- `classified.jsonl`：**371,502 首/段** 唯一且完全可定级的单声部旋律（相比原 `pretrain-v1` 的 55,536 首扩大 **6.69 倍**）。
- `uncovered.jsonl`：**275,907 首** 语法合法但超出当前 v0.4.1 规则范围的旋律（保留 `holds` 原因）。
- 其余记录因含和弦/多声部叠置、`Bar 1` 等小节拍长异常、或 OMR 断连延音线/拍子损坏被拒。

### 1. 统一后每条记录包含哪些标注字段

- **身份与防泄漏切分**：`id`、`pool`（来源池）、`source`、`group_id`、`split`（`validation` 430 / `test` 647 / `train` 50,506 原样保留；其余新汇入曲目统一标为 `candidate` 595,826）。
- **结构与长度**：`token_len`（`classified` 中 **293,665** 条 ≤ 1,024 token）、`is_original_end`、`fp`（16 字节音乐指纹哈希）。
- **纯净条件可入池基数**：无 `holds` 且 `scale_compatible=True` 共 **227,506** 条；叠加 `1 <= target_bars <= 32` 与 `token_len <= 1024` 后共 **192,545** 条（其中 `R4` 16,437 条、`R5` **200** 条 / **180** 个独立曲目组）。
- **`label`（`dual-gradient-v0.4.1` 全套标注）**：
  - `pitch`（P1–P5）、`pitch_peak`（1–5）、`rhythm`（R1–R5）、`rhythm_peak`（1–5）、`level`
  - `tonality`（`tonic`、`mode`、`scale_compatible`、`melodic_minor_check`）
  - `length`（`target_bars`）、`meter`（`initial`、`sequence`）、`tempo`、`holds`
- **`compatible_modes`（本次补充标注）**：逐曲检查整曲音集兼容且末音落于主音的 9 类特殊调式（如 `["gong:C", "zhi:G"]`）。

### 2. 难度与调式分布（`classified.jsonl`，共 371,502 条）

- **P 分布**：`P1` 96,653 ｜ `P2` 71,545 ｜ `P3` 62,867 ｜ `P4` 106,986 ｜ `P5` 33,451
- **R 分布**：`R1` 112,490 ｜ `R2` 124,011 ｜ `R3` 73,250 ｜ **`R4` 61,379** ｜ **`R5` 372**（P1–P5 分别有 75 / 62 / 54 / 100 / 81 首）
- **纯净 `B <= 32` 池（192,545 条）P1–P5 × R1–R5**：
  - `P1`: `[25402, 25913, 10751, 6807, 58]`
  - `P2`: `[18521, 18257, 11037, 3947, 44]`
  - `P3`: `[15172, 14111, 8149, 4162, 43]`
  - `P4`: `[4833, 5705, 2156, 760, 12]`
  - `P5`: `[5789, 6269, 3843, 761, 43]`
- **4/4、8 小节、纯净核心子集（6,695 首）P1–P5 × R1–R5**：
  - `P1`: `[1052, 995, 337, 70, 17]`
  - `P2`: `[617, 616, 390, 50, 14]`
  - `P3`: `[611, 486, 228, 82, 0]`
  - `P4`: `[218, 347, 117, 53, 3]`
  - `P5`: `[127, 154, 82, 28, 1]`
  *(其中声明调式为 `major` 5,530、`natural_minor` 538、`dorian` 366、`mixolydian` 261)*
- **显式声明调式（全量 `classified`）**：`major` 322,559、`natural_minor` 26,025、**`dorian` 14,963**、**`mixolydian` 7,723**、`phrygian` 194、`lydian` 38。
- **`compatible_modes` 兼容调式（全量 `classified` / 纯净 `B<=32` 池）**：
  `mixolydian` 70,259 / 52,089、`dorian` 60,379 / 42,615、`phrygian` 44,389 / 28,958、`lydian` 34,738 / 22,862、**`zhi` 18,274 / 10,306**、**`gong` 17,994 / 10,000**、**`shang` 17,201 / 8,984**、**`yu` 16,590 / 8,642**、**`jue` 14,260 / 6,941**。
- **主要来源构成（`unique_classified`）**：`pdmx` 135,411、`irishman_train` 117,217 + `irishman` 450 + `irishman_validation` 1,099、`thesession` 28,838 + `the_session` 3,475、`jrp` 25,176、`humdrum` 19,460 + `humdrum_full` 13,834 + `humdrum_bach` 835 + `humdrum_corelli` 429、`essen` 7,068、`project_1520s` 5,467、`bach370` 2,994、`norbeck` 2,555、`openscore_lieder` 1,277 + `lieder` 1,045、`chinese_folk_omr` 1,431、`deep_ear_fact` 1,153、`dcml` 763、`mtd` 670、`asap` 227、`seils` 222、`nottingham` 202、`chinese_folk_anthology` 105、`atepp` 63、`r5-review` 27。

### 3. `uncovered.jsonl` 的主要来源（275,907 首）

- 前期基线（213,648 首时）主要 hold 分布为：`internal_pickup_uncovered` 82,428、`jump_over_octave` 80,614、`meter_change_uncovered` 26,138、`meter_grouping_unresolved` 25,240、`key_change_uncovered` 20,443、`subdivision_uncovered` 8,560、`undeclared_key` 4,941、`unexpanded_ornament` 4,892；`--recover-dollar` 又额外带回 62,259 首主要来自 `pdmx`（61,616）等的超纲/多拍/超八度旋律。其中的 `jrp`（7,699）与 `project_1520s`（921）已通过 `/2` 拍号缩放及安全切段提取为 `rare_mode_jrp` 合入 `classified.jsonl`。
