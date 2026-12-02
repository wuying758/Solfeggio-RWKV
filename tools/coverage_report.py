"""输出 (mode, P, R) 训练数据覆盖报告，标注缺口优先级。

用法：python3 tools/coverage_report.py [--src data/joint-v041-r5]

输出：runs/coverage-report-<数据目录名>.md
"""

import argparse
import collections
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODES = [
    "major", "natural_minor", "dorian", "mixolydian",
    "gong", "shang", "jue", "zhi", "yu",
    "phrygian", "lydian",
]
P_LEVELS = list(range(1, 6))
R_LEVELS = list(range(1, 6))

OK = 50          # >= 50 视为覆盖充分
SPARSE = 10      # 10-49 偏少
CRITICAL = 1     # 1-9 严重不足；0 缺失


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "data/joint-v041-r5")
    args = ap.parse_args()

    rows = []
    with open(args.src / "examples.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ex = row["example"]
            rows.append((row["split"], ex))

    counts = collections.Counter()
    for split, ex in rows:
        c = ex["conditions"]
        counts[(split, c["mode"], c["P"], c["R"])] += 1

    total = sum(counts.values())
    train = sum(n for (s, *_rest), n in counts.items() if s == "train")

    # ---- 汇总表: 每个 (mode, P, R) 组合在 train 中的样本数
    missing = []
    lines = []
    lines.append("# 联合微调数据覆盖报告\n")
    lines.append(f"- 数据目录：`{args.src}`")
    lines.append(f"- 总样本：{total}")
    lines.append(f"- 训练样本：{train}")
    lines.append(f"- 组合维度：(mode, P, R)，共 {len(MODES)} 个调式 × 5 级 P × 5 级 R = {len(MODES)*5*5} 格\n")

    lines.append("## 覆盖矩阵\n")
    lines.append("| mode | P | R | train | 状态 |")
    lines.append("| --- | --- | --- | ---: | --- |")
    for m in MODES:
        for p in P_LEVELS:
            for r in R_LEVELS:
                n = counts.get(("train", m, p, r), 0)
                if n == 0:
                    status = "缺失"
                    missing.append((m, p, r))
                elif n < SPARSE:
                    status = "严重不足"
                    missing.append((m, p, r))
                elif n < OK:
                    status = "偏少"
                else:
                    status = "充分"
                lines.append(f"| {m} | {p} | {r} | {n} | {status} |")

    # ---- 按 mode 汇总
    lines.append("\n## 按调式汇总\n")
    lines.append("| mode | 总样本 | 覆盖组合数 | 缺失组合数 |")
    lines.append("| --- | ---: | ---: | ---: |")
    for m in MODES:
        n = sum(v for (s, mm, _p, _r), v in counts.items() if s == "train" and mm == m)
        covered = sum(1 for (s, mm, _p, _r), v in counts.items() if s == "train" and mm == m and v >= SPARSE)
        miss = sum(1 for (s, mm, _p, _r), v in counts.items() if s == "train" and mm == m and v == 0)
        lines.append(f"| {m} | {n} | {covered} | {miss} |")

    ms = collections.Counter(mm for (mm, _p, _r) in missing)
    lines.append("\n## 优先补齐清单（缺失 + 严重不足）\n")
    lines.append(f"共 {len(missing)} 个组合需要补齐：\n")
    lines.append("| mode | P | R | 训练样本 | 建议补齐至 |")
    lines.append("| --- | --- | --- | ---: | ---: |")
    for m, p, r in sorted(missing):
        n = counts.get(("train", m, p, r), 0)
        lines.append(f"| {m} | {p} | {r} | {n} | 50+ |")

    out = ROOT / "runs" / f"coverage-report-{args.src.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"共 {len(missing)} 个组合需要补齐；缺失组合按调式分布: {dict(ms)}")


if __name__ == "__main__":
    main()
