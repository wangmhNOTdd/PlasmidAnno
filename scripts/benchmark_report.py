"""Render the primary test tables without ranking models or pooling unlike references."""

import argparse
import json
from pathlib import Path


def percent(x):
    return f"{100 * x:.2f}" if x is not None else "—"


def render(report):
    meta = report["meta"]
    lines = ["# 质粒注释测试结果", ""]
    if "cached" in meta:
        lines.extend(
            [
                "GENERanno、run005 和 run006 复用 run007 的原始预测。新版参考规则在查看旧结果后制定，留出序列与上轮相同。",
                "",
            ]
        )
    if "checkpoint" in meta:
        ck = meta["checkpoint"]
        lines.extend(
            [f"{ck['name']} 在第 {ck['step']:,} 步保存，权重文件 SHA-256 为 `{ck['sha256']}`。", ""]
        )
    lines.extend(
        [
            f"参考摘要为 `{meta['reference']}`。以下比率为百分数，分母为零记作 —。表中区间指同链连续覆盖段，阵列不分链。",
            "",
        ]
    )

    def tracks(section, title, by_length=False):
        rows = [r for r in report[section] if (r["bp"] != "all") == by_length]
        if not rows:
            return
        lines.extend(
            [
                "## " + title,
                "",
                "| 任务 | 长度 bp | 方法 | 输入 | 参考段 | 预测段 | 碱基精确率 | 碱基召回 | 碱基 F1 | 区间精确率 | 区间召回 | 区间 F1 |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in sorted(rows, key=lambda r: (r["task"], int(r["bp"]) if by_length else 0, r["method"])):
            values = [
                r["task"],
                r["bp"] if by_length else ("原长" if section == "whole_reference" else "合计"),
                r["method"],
                r["inputs"],
                r["reference_runs"],
                r["predicted_runs"],
            ]
            values.extend(
                percent(r[t + "_" + m]) for t in ("base", "exact") for m in ("precision", "recall", "f1")
            )
            lines.append("| " + " | ".join(map(str, values)) + " |")
        lines.append("")

    tracks("fragments", "RefSeq 随机片段")
    lines.extend(
        [
            "每个合格母记录在六档片长各贡献一个输入。各任务仅在有对应来源标注的母记录上计分。合计按计数汇总，分档结果见文末。",
            "",
        ]
    )
    lines.extend(
        [
            "### 随机片段的边界召回",
            "",
            "左端和右端按输入坐标定义。双端命中允许内部断开，精确命中还要求内部连续。",
            "",
            "| 任务 | 方法 | 左端 | 右端 | 双端 | 精确 |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for row in report["fragments"]:
        if row["bp"] == "all":
            cols = [row["task"], row["method"]]
            cols.extend(percent(row[k + "_recall"]) for k in ("start", "end", "boundary", "exact"))
            lines.append("| " + " | ".join(cols) + " |")
    lines.append("")
    lines.extend(
        [
            "## 完整质粒上的实验起点",
            "",
            "全部 11 条质粒按原长输入。实验只验证部分翻译起点，未验证的位置无法判定真伪。预测总数用于提示过度预测。",
            "",
            "| 方法 | 实验命中 | 预测起点 | 同链精确召回 |",
            "|---|---:|---:|---:|",
        ]
    )
    for m, r in sorted(report["gold_starts"]["overall"].items()):
        lines.append(
            f"| {m} | {r['hits']}/{r['verified']} | {r['predicted_starts']} | {percent(r['recall'])} |"
        )
    pairs = [
        r
        for r in report["paired"]
        if r["bp"] == "all" and r["b"] not in ("run005", "run006", "GENERanno-shared")
    ]
    if pairs:
        lines.extend(
            [
                "",
                "### 随机片段上相对各工具的差值",
                "",
                "单位为百分点。括号内为按母序列分组重采样的 95% 区间。只显示与原始工具预设的比较。分母为零的重采样不计入区间，组数少时需谨慎解释。",
                "",
                "| 任务 | 模型 | 对照工具 | 组数 | 碱基 F1 | 区间召回 | 区间 F1 |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
        )
        entries = {}
        for r in pairs:
            k = (r["task"], r["a"], r["b"], str(r["groups"]))
            entries.setdefault(k, {})[r["metric"]] = (
                f"{100 * r['difference']:+.2f} ({100 * r['lo']:+.2f}, {100 * r['hi']:+.2f})"
            )
        for k, values in entries.items():
            cols = [*k, *(values.get(t, "—") for t in ("base_f1", "exact_recall", "exact_f1"))]
            lines.append("| " + " | ".join(cols) + " |")
    lines.extend(
        [
            "",
            "## 数据库注释补充比较",
            "",
            "以下全长注释来自同一批完整质粒的 RefSeq 条目，实验依据仅覆盖上表起点。没有 tRNA 参考，只有一条质粒标有阵列。其他 GenBank 片段另表报告。",
            "",
        ]
    )
    tracks("whole_reference", "11 条完整质粒的 RefSeq 注释")
    tracks("genbank", "其他 GenBank 随机片段")
    tracks("fragments", "RefSeq 按片长分层", True)
    return "\n".join(lines)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    print(render(json.loads(args.report.read_text())), end="")
