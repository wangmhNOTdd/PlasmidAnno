# GeneDetect v1

面向完整质粒和不同长度 contig 的多任务结构注释原型。五个独立的覆盖通道共享一个 GENERanno 编码器。已完成[平衡采样与多卡训练](docs/v1/BALANCED.md)和[两组 10 个采样 epoch 的验证](qb4_runs/results_005_006.md)。

| 任务 | 输出 |
|---|---|
| CDS | 正、负链编码区覆盖 |
| tRNA | 正、负链 tRNA 覆盖 |
| CRISPR array | 不区分方向的阵列覆盖 |

首版通过概率分窗合并、间隙和短段清理恢复区间，支持可选的 CDS 边缘修整。无独立起点或边界头。rRNA 留待探索。任务和坐标约定见 [CLAUDE.md](CLAUDE.md)。

## 入口

- [当前测试协议](docs/v1/BENCHMARK.md) 在大集合上只测片段，在 11 条完整质粒上评全部实验起点，另列全长参考注释。例数与标签摘要见[冻结清单](configs/benchmark_reference.json)。
- [run009 第 3 遍模型测试报告](qb4_runs/results_009.md) 比较随机片段和完整质粒上的实验起点，包含分长度结果和分组置信区间。
- [run008 全量训练与验证](docs/v1/COVERAGE.md) 每遍覆盖全部合格训练序列并验证 18,810 条输入。
- [历史 COMPASS 留出集与实验起点对比](qb4_runs/results_007.md) 包含 GENERanno、Prodigal、tRNA 和 CRISPR 阵列工具的对照结果与分组置信区间。
- [数据卡与局限](docs/v1/DATA.md) 说明标签质量、划分、防泄漏和评测集。
- [完整质粒实验起点基准](docs/v1/GOLD.md) 含 11 条完整质粒和 101 个实验支持的翻译起点。
- [环境、训练、断点续训与注释](docs/v1/RUNBOOK.md) 提供完整命令。
- [配置](configs/v1.json) 和 [CPU 验收结果](docs/v1/preflight.json) 记录实际参数和运行情况。
- 本地前四轮调研（`docs/research/README.md`） 保留原始研究稿、交互版、PDF 和旧审计程序。首版范围以本文为准。

## 工作区状态

已准备 COMPASS 来源 12,070 条母记录，按分组合并后划分为 train 9,845 条、val 1,054 条、test 1,171 条。数据和权重位于 `data/v1` 及 `artifacts/generanno`。原 COMPASS 测试集的 30 个阵列来自 12 个分组。现用 NCBI 注释重新标记测试片段，在 RefSeq 和其他 GenBank 记录上分别报告。数据库参考均含自动注释。尚无覆盖全任务的独立人工金标。

基座固定在 [原核 0.5B CDS 检查点](https://huggingface.co/GenerTeam/GENERanno-prokaryote-0.5b-cds-annotator/tree/f82bd1f782959cd9a30300a644fb0b57c2e32821)。末两层、末端归一化和新输出层共 35,238,405 个可训练参数。真实 CPU 8,192 bp 前向、三任务临时更新和检查点回读已通过。[原始 CDS 读出对照](docs/v1/cds_monitor.json)在 48 个验证监测窗口上的逐碱基 F1 为 0.7881。该面板刻意富集了目标及截断片段，分数不能外推为测试集表现。

## Qb4

集群部署见 [Qb4 首轮训练](docs/v1/RUNBOOK.md#五qb4-首轮训练)。GitHub 项目名为 PlasmidAnno，Python 包名保留 genedetect。

## 快速检查

在已准备好环境和数据的项目根目录执行。本工作区先执行 `source .venv/bin/activate`。首次从纯源码使用时请按[运行说明](docs/v1/RUNBOOK.md)下载和准备输入。

```bash
OMP_NUM_THREADS=4 python -m pytest -q
python -m scripts.preflight --long
```

如在 CUDA 主机上开始正式实验，两个运行使用相同的母记录采样计划，只有长短上下文一致性的权重不同。

```bash
python -m scripts.train --device cuda --out runs/v1-mixed --alpha 0
python -m scripts.train --device cuda --out runs/v1-consistency --alpha 0.2
```

迁移到其他主机时，`dist/GeneDetect-v1-ready.tar.zst` 含源码、文档、处理后的数据和初始权重。解包命令为 `tar --zstd -xf GeneDetect-v1-ready.tar.zst`。包内不含本地虚拟环境、临时检查点和原始数据库表。数据和权重仍适用原始来源的使用条款。仅需代码和文档时使用 `dist/GeneDetect-v1-source.zip`。
