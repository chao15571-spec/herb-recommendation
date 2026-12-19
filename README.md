# 中药Top-5推荐：多模型召回与LightGBM分类重排序

本项目是《Web搜索与推荐系统导论》课程设计，研究根据患者症状推荐5种中药的方法。经过多组本地实验和课程平台评测，最终采用多模型召回与LightGBM二分类重排序方案，提交文件为 **submission_v10_classifier.csv**。该版本在课程平台取得的F1@5为 **0.19073854678255647**，较官方基线0.17426949091878802相对提升约 **9.45%**。

## 项目内容

六路召回：处方长度加权MLP、逻辑回归、TF-IDF KNN、症状共现、完整症状组合统计、固定BGE语义双塔。每源取正分Top-20并集，保证保留MLP Top-5。LightGBM用27项特征做二分类重排序，稳定排序输出5种原始中药ID。

采用按患者三折OOF。每个折外患者的基础分数与统计只来自另外两折；不强制补入真实中药。患者ID与真实处方长度都不作为预测输入；真实处方长度仅决定训练损失权重5/(5+处方长度)。候选无正标签的患者不从评价中删除。

冻结参数：三折种子42；MLP 390→256→805、Dropout 0.2、17轮；语义双塔25轮；两者AdamW学习率0.001、weight decay 0.0001、batch 256；LightGBM 200轮、学习率0.05、15叶、深度4、min_child_samples=100、L2=2、种子42、CPU两线程。其余具体运算直接保留原实验函数，来源见source_provenance.json。源代码仅提取最终流程所需函数，不包含历史选模入口。

## 文件结构

```text
run.py                 唯一命令行入口
requirements.txt       核心运行依赖
src/                   数据、指标、六路召回、27维特征
assets/                固定名称向量，含原始ID映射
splits/                三套冻结患者划分，只有ID和划分标记
evidence/              实验结果与复现检查记录
data/                  存放课程提供的原始CSV，仓库不附数据
```

不分发原始数据、最终预测CSV、患者模型权重、BGE预训练权重或训练缓存。名称向量不是患者级特征，来源及模型revision见NOTICE.md。使用已提供的缓存无需安装Transformers、联网编码或下载BGE权重。

## 运行环境

实验环境：Python 3.12.2、NumPy 1.26.4、Pandas 2.2.3、SciPy 1.14.1、Scikit-learn 1.5.2、PyTorch 2.5.1+cpu、LightGBM 4.6.0、threadpoolctl 3.8.0。全部实验使用CPU。复现时建议使用相同版本；不同软件版本或硬件下的结果可能存在数值差异。

在Python 3.12环境中，可按以下命令安装依赖；已经具备相同依赖的环境可直接运行：

```powershell
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

单次全流程包括三折OOF和全量训练，共需拟合24个基础模型，CPU运行时间较长。代码使用稀疏矩阵、float32和两线程控制资源消耗，运行前仍需留出足够内存及磁盘空间。

## 准备数据

将课程提供的以下五份文件放入`data/`，不得修改原文件：

- user_features.csv
- items.csv
- symptoms.csv
- train_interactions.csv
- test.csv

原任务：27012条有标签患者记录、6753条正式测试记录、390种症状、805种中药。缺少数据时程序直接报错，不会生成替代数据。

以下命令均在本项目根目录运行。请先激活相应Python环境，或将`python`替换为该环境解释器的完整路径。

## 检查与正式训练

```powershell
python -B run.py --mode check
python -B run.py --mode train --output-dir outputs/run1
```

正式输出：`outputs/run1/submission_v10_classifier.csv`。训练同时保存OOF候选/特征/标签、每折fit_ids和query_ids、训练曲线、分类模型、输入文件哈希以及CSV验收结果。保存模型会实际重新加载并比较分数。程序不安装依赖、不上传数据、不连接课程平台。

原已提交CSV的SHA-256：

```text
65332966cb8fc8d48d3b2eedc403c8d16bf537a34a75addc7d38d336a4c63abf
```

如需检查两次从头训练的结果是否一致，请使用另一个全新的输出目录：

```powershell
python -B run.py --mode train --output-dir outputs/run2
Get-FileHash outputs/run1/submission_v10_classifier.csv -Algorithm SHA256
Get-FileHash outputs/run2/submission_v10_classifier.csv -Algorithm SHA256
python -B run.py --csv outputs/run1/submission_v10_classifier.csv
```

两次相同SHA-256表示CSV字节一致。更换数据、源码或划分时必须使用新的输出目录；程序拒绝复用不一致来源的缓存。首次check生成的输出目录也会记录输入指纹。

## 本地验证

```powershell
python -B run.py --mode validate --split main --output-dir outputs/main
python -B run.py --mode validate --split block --output-dir outputs/block
python -B run.py --mode validate --split third --output-dir outputs/third
```

每套验证都在其外层训练患者内重新构建三折OOF及基础模型，固定200棵树，不重新选参。最终输出validation_results.csv，包括总体和患者分组。运行前确认splits中的患者ID与课程数据一致。

| 模型 | 原随机验证 | ID末段验证 | V6新增验证 |
|---|---:|---:|---:|
| V3加权MLP | 0.235691 | 0.233894 | 0.234089 |
| 最终分类重排序 | 0.252734 | 0.229497 | 0.249215 |

F1@5按逐患者2×命中数/(5+真实用药数)再取均值计算，与宏Precision、Recall均值的调和平均不同。最终模型在两套随机划分上取得提升，但在ID末段划分上低于V3，说明泛化效果仍受数据划分影响。三套验证均来自同一历史数据，且在实验过程中被重复使用，存在选模偏差；本地成绩不能直接换算为平台成绩，患者级Bootstrap也不能消除这一局限。

## 验收与限制

在正式生成提交文件时，分别通过两个独立进程从头训练完整OOF及全量基础模型，两次CSV、得分和特征一致，记录见evidence/historical_acceptance.json。这项检查是在原实验代码上完成的。

为便于提交和阅读，我将最终流程所需代码整理为本仓库，并检查了函数实现、小批量训练及预测结果的一致性，详见evidence/package_checks.json。整理后的代码未再次执行27012条记录的完整重训，该项标记为NOT TESTED。

本项目仅用于课程推荐算法评测，输出不作为临床处方建议。项目开发过程中使用ChatGPT/Codex辅助程序实现与实验整理；报告中的成绩来自实际运行结果和课程平台评测记录。

## 参考

- Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NIPS 2017.
- BAAI/bge-small-zh-v1.5：https://huggingface.co/BAAI/bge-small-zh-v1.5
- 课程竞赛课件与授权数据。
