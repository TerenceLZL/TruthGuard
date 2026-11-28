# TruthGuard 五折交叉验证

在解压得到的 `TruthGuard` 目录中打开终端。程序直接读取已经分好的五个 JSON，每条记录包含 `body` 和 `label`，可保留 `source`。默认数据根目录为 `C:\Users\18303\Desktop\dataset`。

## 安装和运行

使用 Python 3.10 或以上版本。下面的命令安装项目、神经网络依赖及绘图工具，并下载固定版本的公开预训练编码器。已有编码器时，可在训练命令中用 `--model` 指向包含 `config.json`、`model.safetensors` 和分词器文件的本地目录，跳过下载。

```powershell
python -m pip install -e ".[neural,plot]"
python scripts/download_model.py
```

两条命令分别完成一套数据的五折训练、测试与汇总。默认在 CPU 运行。使用 NVIDIA GPU 编码时可加 `--encoder-device cuda:0`。GRU 和 Q 网络设备由 `--device` 单独设置。

```powershell
python -m phishing_chain.cli cv --dataset Enron-Phishing_Pot
python -m phishing_chain.cli cv --dataset Kaggle-PED
```

文件名遵循 `<数据根目录>/<数据集名>/<数据集名>_fold_1.json` 到 `_fold_5.json`。可以用 `--data-root` 更改父目录。可先运行下列检查，只读取 JSON，逐折显示角色数量、类别数量和跨池完全相同正文的数量。

```powershell
python -m phishing_chain.cli check-folds --dataset Enron-Phishing_Pot
python -m phishing_chain.cli check-folds --dataset Kaggle-PED
```

每次训练使用新的输出目录，默认是 `runs/<数据集名>`。再次运行时可用 `--output runs/experiment_2` 指定另一目录。原始邮件的冻结特征可以单独编码，随后用 `cv --cache <目录>` 复用。运行时保存各折的模型、预测及训练日志，方便复核。

## 每一折的训练顺序

1. 依次留出输入文件中的第 1 至第 5 折。每轮合并另外四折，以种子 42 按邮件类别分层随机分为检测器池和策略池。策略池取四折总数的四分之一，遇非整数向上取整。正文逐字符保留，原始文件和其中的记录均保留。每封邮件的身份由数据集、来源折和记录序号确定。
2. 用本折原始检测器池拟合参考 GRU。采用固定轮数，训练结束即冻结参考 GRU。冻结的 MiniLM 原始特征可跨轮缓存。同一轮由参考 GRU、类型分组、最终 GRU 和策略拟合产生的参数分别保存在本折目录。
3. 用本折原始检测器池构建 24 个类型原型。对每封命中邮件，先平均该类型的片段向量，再在命中该类型的邮件间等权平均。将所得向量与类型描述向量按 1:1 混合后 L2 归一化。缺少命中邮件的类型只用其描述向量。每折独立用 K-means 聚为 6 组。图二的分组表是单折示例，实际分组由当折数据计算。
4. 在两个原始训练池内分别为每封具有合格位置的邮件尝试两种操作。每个候选变体只选一处已匹配片段内的词间普通空格，替换为两个普通空格或一个不换行空格（U+00A0）。排除 URL、引用行、代码围栏及其内容、邮件头及其续行，以及 HTML 标签内的位置。检查变体与原文的空白规范化结果相等，继承父邮件的类别与角色，再从变体正文重新提取线索并编码。正文送入规则前保留原始空白。
5. 固定参考 GRU，输入变体**全部可用类型**，按词表顺序聚合，以真实标签的二元交叉熵衡量难度。分别在每个训练池按类别设置等额配额，按目标类型映射到当折分组。主方法在各组内按损失降序排列，再轮流从仍有候选的组中各取一例。延用原实验新增配额上限，检测器 384 封、策略 192 封。若某类别合格父邮件较少，两类配额一并缩减。每池同一原始正文至多入选一个变体。
6. 新建最终 GRU，用原始检测器池及其入选变体训练。冻结最终 GRU 和编码器，用原始策略池及其入选变体训练 D3QN。文本 MLP 作为独立对照，沿用原实现的训练范围，即四个训练折的全部原始邮件。
7. 在原样留出的测试折上评估固定模型，输出逐封预测。主结果以五个测试折等权平均，样本标准差的分母为 4。某项指标在任一折无定义时保留该折空值及各折数值，五折汇总该项留空。

## 规则与超参数

`src/phishing_chain/evidence.py` 中的 `VOCAB` 按图一顺序存放 24 类名称、英文描述和正则。提取、类型向量、扰动、人工标注表和在线推断共用这一份定义。保留原提取器的大小写不敏感和跨行匹配选项。匹配次数统计全部命中，编码与扰动定位沿用每封邮件每类最多保留前 8 个命中片段。规则库按表中文字保留，包括 `bank_transfer` 最后一个备选项前的空格。

| 项目 | 主实验默认值 |
| --- | --- |
| 编码器 | all-MiniLM-L6-v2，384 维，冻结，正文沿用分块聚合 |
| GRU | 128 个隐藏单元，分类头隐藏层 256，ReLU，dropout 0.1 |
| 文本 MLP | 隐藏层 256，ReLU，dropout 0.1 |
| 两种检测器和文本 MLP | Adam，学习率 0.001，批量 64，固定 8 个 epoch |
| 策略网络 | Dueling Double DQN，Adam，学习率 0.001 |
| 经验回放 | 容量 50,000 条，批量 64 |
| 探索率 | 从 1.0 按累计有效状态转移数逐条线性衰减，累计 60,000 条后为 0.05 并保持 |
| 其他沿用设置 | 每折 100,000 条策略训练转移，最多选择 6 类，单次选择代价 0.02，目标网络每 1,000 次参数更新同步 |

## 读取结果

- `runs/<数据集名>/summary.json` 下的 `arms → grouped_hard_mutation → rl` 是 TruthGuard 五折主结果。每项保留 `fold_values`、`mean`、`sample_std`。分类指标含 Accuracy、Macro-Precision、Macro-Recall、Macro-F1、钓鱼类 Precision、Recall、F1、FPR、ROC-AUC、AP 及混淆矩阵计数，同时输出平均选择线索数和停止率等策略指标。
- `macro_precision`、`macro_recall` 分别取正常类与钓鱼类精确率、召回率的算术平均值。`phishing_f1` 以钓鱼邮件（标签 1）为正类。三项指标均沿用原分类阈值，分母为零时该分项记为 0。已有旧版五折结果且保留逐封预测时，可运行下文的 `summarize_behavior_matrix.py` 更新 `summary.json`。
- `fold_1` 至 `fold_5` 内的 `roles.jsonl` 给出原邮件身份、来源折、训练角色和正文哈希。`behavior_groups.json` 给出本折分组和各类型命中邮件数。`candidate_index.jsonl` 记录候选变体、父邮件、扰动位置和参考损失。
- 每折各实验条件目录内的 `selection.jsonl` 给出入选样本，`classifier_training.json` 和 `q_training.json` 记录训练过程。`test_predictions.jsonl` 保留所有测试邮件的真实标签和逐方法概率，`test.json` 保留各项测试指标。缓存推断时间与逐封端到端延迟分别统计。

## 原有对照和分析功能

下列命令在项目根目录运行。示例以 Enron 为默认数据集，各训练结果目录独立创建。

```powershell
python scripts/run_behavior_experiment.py --dataset Enron-Phishing_Pot --output runs/enron-ablations
python scripts/run_behavior_matrix.py --output runs/two-dataset-ablations
python -m phishing_chain.cli tfidf --dataset Enron-Phishing_Pot --output runs/enron-tfidf
python scripts/summarize_behavior_matrix.py --root runs/Enron-Phishing_Pot
python scripts/plot_behavior_matrix.py --root runs/Enron-Phishing_Pot
python scripts/summarize_p1_stress.py --root runs/enron-ablations --output runs/enron-paired.json
python scripts/audit_behavior_augmentation.py --root runs/Enron-Phishing_Pot --output runs/enron-audit
python scripts/audit_evidence.py --root runs/Enron-Phishing_Pot --fold 1 --output runs/enron-coverage.json
python scripts/prepare_behavior_augmentation.py --root runs/Enron-Phishing_Pot --fold 1 --output runs/enron-fold1-candidates
python scripts/evaluate_fold_stress.py --root runs/Enron-Phishing_Pot --fold 1 --output runs/enron-stress-1 --tfidf runs/enron-tfidf
python scripts/benchmark_behavior_online.py --root runs/Enron-Phishing_Pot --fold 1 --output runs/enron-online-1 --tfidf runs/enron-tfidf
python scripts/diagnose_prototype.py --root runs/Enron-Phishing_Pot --fold 1 --output runs/enron-diagnosis-1.json
python -m phishing_chain.cli annotate --fold 1 --output runs/enron-manual
python -m phishing_chain.cli doctor --device cpu --output runs/doctor.json
python -m unittest discover -s tests -v
```

五种增强条件为 `clean_repeat`、`random_mutation`、`grouped_mutation`、`hard_mutation`、`grouped_hard_mutation`。各条件共用本折参考检测器、候选集合、两类配额和训练预算。每个最终检测器还可比较空线索、全部线索、随机选择、熵贪心及 D3QN。主命令默认只训练最后一种增强条件。

TF-IDF 基线在四个训练折内以三折内层交叉验证选择正则强度，再拟合全部训练邮件。Tab 压力测试、空白规范化诊断及配对 bootstrap 由独立脚本对完成训练的模型执行，结果单独保存。在线计时包括解析、提取、编码、决策和序列化。

Ascend 环境可沿用已有的 PyTorch、torch_npu 和 CANN，安装其余依赖后用 `--encoder-device npu:0`。容器内训练时将五折数据目录挂载到容器并指定 `--data-root`。软件包不携带语料、预训练编码器、实验权重或运行结果。
