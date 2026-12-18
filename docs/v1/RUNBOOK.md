# v1 运行和复现

## 一、环境与离线检查

所有命令均在项目根目录执行。本工作区已有独立的 Python 3.12 CPU 环境，执行 `source .venv/bin/activate` 即可。GPU 主机使用新虚拟环境，先安装适合驱动的 PyTorch 2.8.0 CUDA 版，再装项目依赖。若环境已有合适的 PyTorch，可直接使用现有环境。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
```

就绪包已包含 `data/v1/` 与 `artifacts/generanno/`。本地模型实现只加载固定配置、词表和 safetensors。模型下载固定为 [GenerTeam 原核 CDS 版 f82bd1f7](https://huggingface.co/GenerTeam/GENERanno-prokaryote-0.5b-cds-annotator/tree/f82bd1f782959cd9a30300a644fb0b57c2e32821)。以下均可离线执行。

```bash
python -m scripts.fetch_model --check
OMP_NUM_THREADS=4 python -m pytest -q
python -m scripts.preflight --long
```

预检验证文件、分组、全部评测窗口、训练采样计划、长输入和真实权重临时更新。512/128 bp 的三对输入用于检查三个任务，优化后在临时目录读回并比较输出。长输入单独跑 8,192 bp 前向。检查结果写到 `runs/preflight.json`。预检不创建正式模型。保留的 [本机报告](preflight.json) 和 [源数据清单](manifest.json) 可用于比对。

小模型命令只用于验证命令行和恢复流程，使用随机两层编码器、全配对采样和低置信门槛。新实验用一个空目录。

```bash
export OMP_NUM_THREADS=4
python -m scripts.train --tiny --out runs/smoke --until 1
python -m scripts.train --tiny --out runs/smoke --resume
python -m scripts.evaluate --checkpoint runs/smoke/best.pt --out runs/smoke/recheck.json
```

## 二、正式实验

[主配置](../../configs/v1.json) 是开发起点。训练入口默认 CPU，显式指定 CUDA 才在 GPU 上跑。第一条命令可用于验证实际显存与速度，停止时保留优化器状态，后续用相同参数续训。对照与主实验可以顺序执行。

```bash
python -m scripts.train --device cuda --out runs/v1-consistency --until 5
python -m scripts.train --device cuda --out runs/v1-consistency --resume
python -m scripts.train --device cuda --out runs/v1-mixed --alpha 0
```

- 两次运行均按同一随机种子和事件序号恢复采样顺序。默认 2,500 次更新，每次累积 4 个母记录采样事件。长、短和配对的目标比例为 40/30/30。60% 的事件先在任务间均匀选择，再选有标注的分组、母记录和目标。其余按组和记录取普通窗口。长视图最多 8,192 bp，短视图从 256 至 4,096 bp 五档选择，实际长度不超过母序列。允许已标环形的记录跨文件切点取样。定向裁切使用线性参考坐标。
- 训练最后两层、末端归一化和一个五通道线性层。CDS 两个通道分别继承原二分类权重之差，另外三个通道随机初始化。无 BOS、EOS。每个通道独立 sigmoid，损失用 logits 直接计算。每任务在已标位置上求均值，再对有效任务等权平均。两视图的损失各占一个配对事件的一半。
- 配对短侧目标为 0.8 倍原标签加 0.2 倍长侧概率。只在共同有监督、长侧与标签一致且置信度达到 0.8 的位置启用，并排除短窗口两端各 8 个位置。α=0 对照保持输入与算力计划相同。长侧自身保留监督梯度。
- AdamW，编码器学习率 1e-5，输出层 5e-4，预热 125 步，余弦衰减至起始学习率的 10%。CUDA 支持时使用 BF16 自动混合精度，其他情况使用 FP32。GPU 显存、速度、收敛和最佳阈值尚待实测。若修改窗口或学习率，保存为新配置并给对照实验做同样调整。
- 训练日志在 `steps.jsonl`。每 50 步或指定停止点保存 `last.pt`。每 250 步在验证集的 48 个开发窗口上计算三任务原始覆盖 F1 的宏平均，最高者保存为 `best.pt`。配置和数据版本改变会拒绝续训。检查点只保存可训练部分，需保留对应原始基座。

## 三、评测与注释

```bash
python -m scripts.evaluate --baseline-cds --device cuda --out runs/cds-monitor.json
python -m scripts.evaluate --checkpoint runs/v1-consistency/best.pt --device cuda \
  --split val --panels full random intact partial --out runs/v1-consistency/val.json
python -m scripts.evaluate --checkpoint runs/v1-consistency/best.pt --device cuda \
  --split test --panels full random intact partial --out runs/v1-consistency/test.json
python -m scripts.annotate --checkpoint runs/v1-consistency/best.pt --device cuda \
  --fasta input.fa --out calls.tsv --gff3 calls.gff3
```

训练及选参只用 train 和 val。测试集命令在模型、解码和阈值确定后执行。独立对照可换成 `runs/v1-mixed/best.pt`。原始 CDS 对照只评 CDS，在同一套分窗与后处理中比较。可用 `--refine 128` 单独检验 CDS 概率下降边缘修整。默认关闭，开启时限制在相邻覆盖区间之间，属于有界实现，与上游完整后处理选项有差异。

请分别读 `by_panel` 下的场景、长度及任务结果。总计混合了不同抽样策略，不能据此估计自然分布。原始覆盖分数位于 `base`，清理后覆盖在 `decoded_base`，原始区间一对一精确匹配在 `exact`。边缘接触与真实裁切分开，后者看 `clipped_recall`。无可用分母时输出 null。完整母记录和多条切片不能作为独立重复。

输入支持多记录 FASTA 和 .gz，默认线性。仅在文件内全是完整环形分子时加 `--circular`。窗口重叠 512 bp 并平均概率，环形输入额外跨原点推理。各通道按概率大于 0.5 标记，填补短于 4 bp 的内部间隙，再移除短于 4 bp 的片段。TSV 为半开区间。GFF3 统一输出 region，保留覆盖类别、链和触边信息，不生成翻译或功能注释。

## 四、从源码重建

仅有源码或需要核查原始记录时执行。就绪包无需重新下载。原始文件和处理结果较大，新建完整工作区建议预留 10 GB 以上空间。代码不会自动覆盖已有数据目录。

```bash
python -m scripts.fetch_model
python -m scripts.fetch_tables
python -m scripts.fetch_sequences
python -m scripts.prepare
python -m scripts.panels
diff -u docs/v1/manifest.json data/v1/manifest.json
diff -u docs/v1/panels.json data/v1/panels.json
```

已有 `data/v1` 时，可改用 `python -m scripts.prepare --out data/rebuilt` 和 `python -m scripts.panels --data data/rebuilt`。原始资源更新会引发校验失败，请另存新版本并复核数量和含义。不要直接将旧校验和替换成新下载文件的值。

## 五、Qb4 首轮训练

在集群工作盘建立独立检出，使用干净的 main 提交。在本地根目录用
`rsync -rtR data/v1 artifacts/generanno "$QB4_HOST:$QB4_ROOT/"`
单独传输输入。两个变量分别为 SSH 目标和集群仓库绝对路径。
在集群仓库根目录运行以下命令，事先将 QB4_ACCOUNT 设为有效的 Slurm allocation。
提交器使用 uv 创建 Python 3.12 环境，并将提交回执保存在 `qb4_runs/.state/`。

```bash
sinfo -s -p gpu4
bash scripts/qb4_submit.sh "${QB4_ACCOUNT:?}" 001 002
squeue -r -u "$(id -un)"
tail -F qb4_runs/log001.txt qb4_runs/log002.txt
```

001 为 α=0，002 为 α=0.2。每个作业申请 1 张 GPU、16 个 CPU 核、最长 6 小时。
计算节点核对提交版本及输入 SHA-256，先跑 5 步，再从同一个 last.pt 续至 2,500 步。
最终检查步号、验证分数和两个检查点，成功时打印 `stage=PASS exit=0`。
用 `sacct -j JOBID` 核对终态。训练只使用验证监测窗口，测试集保留。
运行期间保持检出和输入不变。作业产物在 `qb4_runs/artifacts_runNNN/`，
重要检查点需另行备份。遇到提交中断先核对回执和队列，避免重复扣费。
已运行的编号不再复用。原始日志仅在确认仓库私有、检查内容并得到授权后回传。


## 六、平衡采样与外部评测

run003 与 run004 使用 [balanced.json](../../configs/balanced.json)，从基座重新训练。[训练设计](BALANCED.md) 列出采样、权重、显存缓存及复现命令。先通过 [实验起点核验](GOLD.md) 确认完整质粒外测集合与训练、验证的隔离，避免旧模型混入新比较。旧版断点续训仍使用原配置。
