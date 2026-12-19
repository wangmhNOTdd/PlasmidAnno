# 两套测试集如何计分

[旧预测回放报告](benchmark_replay.md)用于核验此协议，未使用 run008 权重。

这套协议用于测试已定型的模型。主比较有两项。第一项在 RefSeq 参考的随机片段上评估注释质量，第二项在 11 条完整质粒上检查 101 个有实验依据的翻译起点。两项分开报告，不合成总分。测试标签、指标和例数都不参与训练或选择检查点。协议在看过 [run007](../../qb4_runs/results_007.md) 后制定，仍用了那些留出序列，不能作为全新盲测。

## 大集合只测片段

沿用 [v1 的分组和冻结坐标](DATA.md)，只取有片段的 895 条母序列。17,896 个片段均短于母序列。计分前验证测试清单、序列、标签的指纹和各方法的输入集合。每条随机片段都计窗口内的全部参考和预测，保留没有阳性的位置和窗口。

| 报告字段 | 输入范围 | 用途 |
|---|---|---|
| `fragments` | 692 条 RefSeq 质粒，321 个分组，4,152 个随机片段 | 主表按任务和片长报告，并列出合计 |
| `genbank` | 203 条其他 GenBank 质粒，1,218 个随机片段 | 参考来源不同，另列 |
| `diagnostics` | 5,556 个完整目标窗口和 6,970 个截断目标窗口 | 旧 COMPASS 定点采样只定义窗口类别，不按旧目标计分，两个类别均不并入主表 |
| `paired` | 随机 RefSeq 片段 | 对同组全部窗口配对，按组有放回抽样 4,000 次，种子 20261219，给出差值的 2.5% 和 97.5% 分位数 |

片长为 256、512、1,024、2,048、4,096 和 8,192 bp。合计先汇总计数，长片段对碱基指标贡献更大。主表只在有该任务来源标注的母序列上评测。RefSeq 的 tRNA 来自 54 条母序列，阵列来自 20 条。GenBank 有 30 条母序列缺少 CDS 条目，另有 3 条所有 CDS 均被过滤，后者保留为背景。不能从缺少某类注释推断整条质粒都没有这类元件。

## 参考标签

依据 [GENERanno 预印本附录](https://doi.org/10.1101/2025.06.04.656517) 和[作者公开数据](https://huggingface.co/datasets/GenerTeam/cds-annotation)的筛选思路，从 [NCBI Nucleotide](https://www.ncbi.nlm.nih.gov/nuccore/) 按原始带版本登录号取 GenBank 格式的注释。NC_ 和 NZ_ 单列为 RefSeq。该集合是质粒留出集，和作者选取的参考基因组不相同。序列只接受 IUPAC 模糊码转 N 后逐碱基相同的记录，共转换 110 个位置。N 不计碱基，含 N 的连续段不计边界或区间。

- 对 CDS 排除带 `pseudo`、`pseudogene` 或通过 locus_tag 对应到假基因的条目，排除 product 中含单词 hypothetical 或缺少名称的条目。先过滤母序列注释，再投影到片段。被过滤区域按背景计分，和保留注释重叠的碱基仍按阳性计。这可能惩罚真实但功能未知的 CDS。
- 在 692 条 RefSeq 母序列上，83,103 条 CDS 中排除 9,826 条假基因和 17,571 条 hypothetical，保留 55,706 条。这是裁窗前条目数。RefSeq 含自动注释，产品名不能证明实验验证。
- tRNA 只读非假基因的 tRNA 条目，阵列只读 rpt_family 或 rpt_type 明确为 CRISPR 的 repeat_region。这两项是本项目的扩展。同链相邻或重叠区间合并，正负链独立，阵列无方向。

## 小集合逐条测全长

- `gold_starts` 使用[原始实验记录](GOLD.md)，只计算同链精确翻译起点的召回、命中数和预测总数，另列每条质粒、每个菌株和方法间的配对命中。反链取高坐标端，排除 Prodigal 的 Edge 起点。未验证起点不能用于计算金标精确率或 F1。
- `whole_reference` 在这 11 条相同的完整输入上另用过滤后的 RefSeq 评估覆盖和边界，保留 1,092 条 CDS，另有 1 条质粒标出 3 个阵列，没有可评的 tRNA。该表只衡量与数据库注释的一致性。完整质粒的实验金标仍只有上述起点。

## 评分和复现

按 [GENERanno 的 calc_acc](https://github.com/GenerTeam/GENERanno/blob/29a93db37ec8b9a44e41502de5dbb4e5cf630830/src/tasks/downstream/cds_annotation.py) 比较解码后的覆盖。每输入、每个方向单独提取连续段。线性坐标两端补零，切到输入边缘的可见段也计入。即使环状预测跨原点，覆盖表也按文件坐标展开，实验起点则按环状区间还原。五类指标分别报告精确率、召回率、F1 及原始计数。分母为零留空。

| 字段 | 判定 |
|---|---|
| base | 同链逐碱基覆盖 |
| start、end | 按坐标递增时由 0 到 1、由 1 到 0 的转换。反链的 start 不等于翻译起点 |
| boundary | 参考段的两个端点均有对应转换即命中，允许内部断开。计算精确率时交换参考和预测 |
| exact | 同链连续覆盖段两个端点相同且内部连续 |

先准备 [v1](RUNBOOK.md) 和 [starts101](GOLD.md)。参考数据保存在 Git 忽略目录 `data/external/benchmark/`，只将[版本校验和统计](../../configs/benchmark_reference.json)入库。已缓存 57 批 NCBI 记录时省去 `--fetch`。相同序列版本也可能更新注释。构建若与冻结摘要不符会停止，应保留匹配的缓存。

```bash
python -m pip install -r requirements-benchmark.txt
python -m scripts.benchmark_reference --fetch
```

按 [run007 工具环境](../../qb4_runs/results_007.md) 配好 PATH、MINCED_JAR 和 tRNAscan-SE，使用新目录生成五个传统工具的结果。Prodigal 用 meta 模式，ARAGORN 在片段上按线性输入，tRNAscan-SE 用细菌模式。PILER-CR 对每条输入单独运行。新旧混合批次在相同的 537 个片段中有 38 个区间结果不同，全部来自定向诊断面板。单条运行与旧批次比较，537 个共同片段中 147 个的输出有变化。将全部 632 条输入逆序逐条重跑，坐标完全一致。工具完成后可复用输出。第二条命令用本地缓存的 run007 预测复核新标签，第三条命令生成主表和分长度报告。两者都不需 GPU。

```bash
python -m scripts.bench_tools --ncbi --root runs/benchmark-v2/tools
python -m scripts.benchmark --run007 runs/compare --tools runs/benchmark-v2/tools \
  --out runs/benchmark-v2/replay.json
python -m scripts.benchmark_report runs/benchmark-v2/replay.json > runs/benchmark-v2/replay.md
```

在有 GPU 的评测环境可以直接运行已冻结的检查点与两种 GENERanno 解码，或用 `--run007 runs/compare` 替换 `--baseline` 复用旧推理。第一遍和验证选出的最佳模型分别报告。测试结果不能用来挑选两者。

```bash
python -m scripts.benchmark --device cuda --baseline --tools runs/benchmark-v2/tools \
  --checkpoint qb4_runs/artifacts_run008/epoch-01.pt --name run008-epoch01 \
  --out runs/benchmark-v2/run008-epoch01.json
```

`scripts.evaluate --split test` 默认也走新协议。若只复核旧版 COMPASS 评分，需显式加 `--legacy-test`。历史的 `scripts.bench_score`、`scripts.bench_pairs` 仍用于复现 run007 旧表。run008 的训练配置、验证集和验证选模函数保持原样。
