# 完整质粒上的 CDS 翻译起点基准

当前[统一评测入口](BENCHMARK.md)使用全部 11 条完整输入和 101 个实验起点。下文保留单独复核起点的流程。

共 11 条完整质粒、101 个有 N 端证据的翻译起点。用相同版本完整 FASTA 比较模型与 Prodigal 的同链精确起点召回，分别报告 3 个菌株的结果和合计。该集合仅支持阳性位点评测。整条质粒未标注处不计假阳性，报告预测起点总数帮助识别过度预测。阈值、解码规则和检查点都在开发集上确定。

| 来源 | 质粒 | 起点 |
|---|---:|---:|
| *Roseobacter denitrificans* OCh 114 | 4 | 13 |
| *Deinococcus deserti* VCD115 | 3 | 43 |
| [*Synechocystis* sp. PCC 6803 的证据与筛选](GOLD_CYA.md) | 4 | 45 |

## 构建与隔离核验

在已就绪的 v1 项目环境运行。首次构建需要网络，已缓存后省略 `--fetch`。只下载论文附表及公开参考文件，没有下载模型预测结果。

```bash
python -m pip install -r requirements-gold.txt
python -m scripts.prepare_gold --fetch
```

[合并脚本](../../scripts/prepare_gold.py)将完整输入写入 `data/external/starts101/plasmids.fasta`，标签写入 `starts.tsv`。每行给出带版本登录号、链向、从 0 开始的第一个翻译碱基和来源。原始表、FASTA、逐位点数据都留在 Git 忽略目录。

[训练配置](../../configs/balanced.json)隔离 17 个相关分组，覆盖 23 条原训练记录与 1 条验证记录。前两种菌的 7 个组涉及 10 条记录。为防止不同菌株的近似序列进入训练，额外排除所有来源标为 Synechocystis 的质粒及其同组记录。原 48 个监测窗无须更换。用环形旋转、反向互补不变的整序列指纹及起点两侧各 50 bp 的双链精确匹配核验，24 条隔离记录中 15 条命中，剩余训练与验证记录中 0 条命中。该检查不能排除更远的同源关系或基座预训练重叠。

## 评分约定

不完整片段的主比较用 v1 的 random、intact、partial 面板，分开报告各长度，考察从短输入恢复整条质粒参考注释的能力。完整质粒只用上述 101 个实验起点评价与 Prodigal 的差异。参考中最短的完整质粒只有 5,824 bp，预先指定以 Prodigal 2.6.3 的 meta 模式统一处理，不用跨物种的多条质粒共同训练参数。按[作者的输入建议](https://github.com/hyattpd/Prodigal/wiki/Advice-by-Input-Type)记录程序版本和运行模式。按[输出定义](https://github.com/hyattpd/Prodigal/wiki/Understanding-the-Prodigal-Output)排除无起始密码子的 Edge。GeneDetect 用同链覆盖段的 5′ 端作起点估计，跨原点的两段算一次。起点偏 1 bp 也不命中。

下列命令在模型与解码参数冻结后运行。每个候选模型分别评分并保存输出。对无预测的质粒需先核实输入与执行是否完整，禁止直接去掉分母。

```bash
fa=data/external/starts101/plasmids.fasta
prodigal -i "$fa" -p meta -f gff -o runs/prodigal.gff
python -m scripts.annotate --checkpoint "$CHECKPOINT" --device cuda --fasta "$fa" --circular --out runs/model.tsv
python -m scripts.score_starts --genedetect runs/model.tsv --prodigal runs/prodigal.gff
```

## 前两种菌的参考起点

两套公开基准的质粒序列与本地 COMPASS 对应版本逐碱基一致。核验入口为 [gold_starts.py](../../scripts/gold_starts.py)。

| 菌株 | 完整质粒登录号 | 各质粒参考起点数 | 合计 |
|---|---|---|---:|
| *Roseobacter denitrificans* OCh 114 | NC_008386.1、NC_008387.1、NC_008388.1、NC_008389.1 | 4、6、1、2 | 13 |
| *Deinococcus deserti* VCD115 | NC_012527.1、NC_012528.1、NC_012529.1 | 15、12、16 | 43 |

## 实验依据

- [Bland 等](https://pmc.ncbi.nlm.nih.gov/articles/PMC4014292/)用 N 端肽质谱校验翻译起点。[GeneLM 表 3](https://academic.oup.com/bib/article/26/4/bbaf311/8182749)的 526 个参考起点中，按登录号从 [verified.gff](https://github.com/Bioinformatics-UM6P/GeneLM/blob/f05cabfd0be2f2b940612d24032880758b4da8a1/benchmark/results/Roseobacter_denitrificans_Och114/verified.gff) 取出上述 13 个。pTB4 的两个新位点各有一条标记肽支持。原文列出的较长开放阅读框与起点坐标有别，计分采用 GFF 的起点。可另报去掉 pTB4 的 11 个位点结果。
- [de Groot 等](https://academic.oup.com/gbe/article/6/4/932/545346)的[补充表 S3](https://pmc-oa-opendata.s3.amazonaws.com/PMC4007540.1/supp_evu069_deGroot_SupplementaryTables.xlsx)中，Proteome 列的 `(N)` 表示检测到 N 端肽。按基因编号、起止坐标和链向逐条核对，[MetaGeneMark-2 的 verified.gff](https://github.com/karlgem/metagenemark-2/blob/3389a6bb306acea87ab3ccb63c47281aadafb273/data/Deinococcus_deserti_VCD115_uid58615/verified.gff) 中 43 个质粒位点均有该标记，包括 GFF 标成 `ms=N` 的 4 个，故全部保留。

## 评测范围

原 v1 训练划分含这 7 条质粒。新实验须将其所在的 7 个分组（共 10 条母记录）全部排除在训练和选参之外，从原始基座重新微调。无法排除基座此前见过这些序列。

按登录号、链向及翻译起始碱基精确匹配，正链取 GFF 左端，负链取右端。每个参考位点最多记一次，分质粒和菌株报告命中数及分母。N 端证据只支持部分翻译起点，未独立验证全部终点，未列出的预测也不能一概算作误报。此基准可估计已验证起点的召回率，不能据此估计整条质粒的 CDS 精确率或 F1。
