# SAR 复现与扩展

[完整报告（PDF）](risk_study/report/SAR-Research.pdf) · [报告源稿（Word）](risk_study/report/SAR-Research.docx) · [离线复现](#离线复现) · [原论文](https://aclanthology.org/2024.acl-long.276/) · [作者仓库](https://github.com/jinhaoduan/SAR)

我们在新任务上复现了 Duan 等人（ACL 2024）的 Shifting Attention to Relevance（SAR），研究模型的生成不确定度能否用于筛查错答、估计逐题错误概率和识别反复出现的错误。

**把同一道题问 18 次，模型每次都给出相同的答案。下一次答错的概率有多大？**

在 [SimpleQA Verified](https://huggingface.co/datasets/google/simpleqa-verified) 的 176 道数字题上，我们让 DeepSeek Flash 对每题作答 18 次。其中 16 条回答用于计算 SAR，另 2 条留作判分。下面两题共用同一个校准器。

| 问题 | 模型的 18 次回答 | 参考答案 | 校准 SAR 预测错率 |
|---|---|---|---:|
| 精工首次担任奥运会官方计时商是哪一年？ | 全部答 1964 年 | 1964 年 | 43.59% |
| 1986 年美联冠军赛第五场打了几局？ | 全部答 9 局 | 11 局 | 43.64% |

校准 SAR 给棒球题的预测错率仅高出约 **0.05 个百分点**。这两道题是事后选出的例子。在 16 条评分回答完全一致的 21 题中，计入两条留出回答后，12 题全对、8 题全错、1 题出现变化。有限次观测仍不足以断言一道题的真实错误概率为 0 或 1。

## 复现范围

[`src/`](src/) 保留作者的原始实现。[`risk_study/`](risk_study/) 收录本组的评分复现、统计分析和扩展实验。我们核对了 SAR 的聚合计算，未逐项重跑原论文的模型与数据集组合。

- **TokenSAR** 根据删除 token 后的语义变化，对各 token 的负对数概率加权。对已有回答打分需要文本和逐 token 对数概率，无需再次生成。
- **SentSAR** 让同一问题下语义相近的回答相互提供支持。**完整 SAR** 将这种跨回答聚合与 TokenSAR 结合，需要多条回答。原始分数可以为负，解释为错误概率需要另做校准。
- 我们沿用 `cross-encoder/stsb-roberta-large` 和聚合参数 $t=0.001$。给定相同的 TokenSAR 分数和相似度矩阵，[复现代码](risk_study/evaluate.py)与[作者的 `sar()`](src/compute_uncertainty.py)在数字题、传记首条陈述的全部采样设置上，最大绝对差小于 $2\times10^{-6}$。

## 主要发现

### 1. 重新组合 SAR 的两个信号，能更准确地预测下一次错答吗？

固定模型、提示、解码与判分规则，记 $r(x)=P(Y=1\mid X=x)$，其中 $Y=1$ 表示同题的一次独立回答被判错。我们用 $K$ 条辅助回答打分，另留两条回答判分。数字题按数值精确匹配，传记首条陈述沿用 [SegmentScore 的 FS-BIO 数据](https://huggingface.co/datasets/dhrupadb/SegmentScore)及其自动标签。

**校准 SAR** 只用原始 SAR 分数预测错率。**D+T** 将回答间的平均语义分歧 $D$ 和平均 TokenSAR 得分 $T$ 分开，检验单独学习两个权重能否改善预测。两种方法共用样本和五折划分，只在训练折标准化特征，用每道训练题两次判分的平均值拟合带 L2 惩罚的逻辑回归。

| 任务 | $K$ | 方法 | 同折 AUROC ↑ | Brier ↓ | 五箱 ECE ↓ | 风险 MSE ↓ |
|---|---:|---|---:|---:|---:|---:|
| DeepSeek Flash，176 道数字题 | 16 | 校准 SAR | 0.791 | 0.1647 | 0.0226 | 0.0851 |
| 同上 | 16 | D+T | 0.780 | 0.1660 | 0.0365 | 0.0864 |
| GPT-4.1 Mini，158 位人物的首条陈述 | 8 | 校准 SAR | 0.740 | 0.1900 | 0.0381 | 0.1046 |
| 同上 | 8 | D+T | 0.738 | 0.1920 | 0.0599 | 0.1065 |

- **错答排序**采用同折 AUROC。正类是第一条留出回答被判错的题。我们只在同一测试折内配对，确保每对题共用同一校准器。数字题的 1,189 对中，换成 D+T 后只有 63 对改变顺序，其中校准 SAR 排对 38 对，D+T 排对 25 对。
- **概率质量**用 Brier 分数衡量预测概率与单次判分的均方误差，用五等宽箱 ECE 衡量各箱预测错率与观测错率的加权平均绝对差。数字题上，D+T 减校准 SAR 的 Brier 差值为 0.0013，配对 95% 区间为 [−0.0050, 0.0086]。

两种方法都依赖生成概率和语义相似度。重新分配权重没有引入独立的事实依据，本次实验也未发现 D+T 有稳定优势。

### 2. 采样越多，预测就越接近逐题真实风险吗？

校准要求预测为 $p$ 的一组题平均错误率为 $p$。假设两道题等可能出现，其中一道必对、另一道必错，且评分信号完全相同。都预测 50% 可以满足校准，但每道题都偏了 50 个百分点。

独立同分布采样时，$D$ 和 $T$ 分别无偏估计平均语义分歧和平均 TokenSAR，并随采样增加收敛到各自的期望。上面的例子说明，即使精确知道这两个期望，也无法普遍保证逐题风险预测无偏或一致。

我们用两次留出判分估计风险均方误差（MSE）。给定题目，若两次判分 $Y_1,Y_2$ 和预测 $p$ 三者相互独立，且两次判分都来自相同的作答与判分机制，则

$$
\mathbb E[(p-Y_1)(p-Y_2)\mid x,p]=(p-r(x))^2.
$$

对题目取平均即可估计风险 MSE，无需先为每道题测出精确的 $r(x)$。再将辅助回答分成两组独立样本，用同一个校准器分别打分，就能分离采样方差与平均平方偏差。数字题上，D+T 每组从 2 次增加到 8 次采样，方差从 **0.0090 降至 0.0037**，平均平方偏差从 0.0889 降至 **0.0849**。逐题偏差仍是主要误差来源。

[统计推导与实验设计](risk_study/README.md) · [数字题结果](risk_study/deepseek_results.json) · [首条陈述结果](risk_study/fsbio_results.json)

### 3. TokenSAR 能找出长文里反复出现的错误吗？

这里直接评估**已经生成的回答**。我们分析了 GPT-4.1 Mini 为 181 位人物生成的 518 篇英文传记，共 11,150 条陈述。为适应相似度模型的长度限制，我们在陈述内计算删除 token 的影响，再在全文统一归一化。基线 LNPE 对所有 token 的负对数概率取等权平均。

![TokenSAR 与 LNPE 在整篇传记、完整首段、单条及重复陈述上的 AUROC 和配对差值](risk_study/longform_comparison.png)

- **筛查整篇传记**时，以过半陈述被自动判为 False 为正类。分段 TokenSAR 将 AUROC 从 0.6717 提高到 0.7199。消融结果显示，改变各条陈述在全文中的权重贡献了较多增益。
- **定位文中错误**时，在同时含两类标签的 382 篇传记中逐篇计算 AUROC，LNPE 和 TokenSAR 的均值分别为 0.6311 和 0.6328。
- **筛查重复陈述**时，311 条陈述在同一人物的至少两篇其他传记中近似重现。TokenSAR 的 AUROC 为 0.4490，95% 区间 [0.3625, 0.5408] 包含随机排序的 0.5。

自动标签可能把证据不足的陈述也判为 False。我们保留了[待人工复核的案例](risk_study/longform_review.jsonl)，并在[长文实验说明](risk_study/LONGFORM.md)中记录了重复判定规则、权重消融和独立核对的个案。详见[长文评测结果](risk_study/longform_results.json)。

### 4. 最优校准后还剩多少误差？哪些信息有帮助？

只观察分数 $U$ 时，平方损失下的最优预测是 $\mathbb E[r(X)\mid U]$。同一分数下仍存在的风险差异决定了剩余误差。

本轮重新划分已有回答。数字题每题用 8 条回答打分、8 条判分。整篇传记选取 160 位人物，每人用 3 篇打分、2 篇判分。经过五折交叉验证，校准 SAR 在两项任务中分别解释了 **27.7%** 和 **11.7%** 的题间风险方差。这些比例反映当前校准器在未参与拟合的题目上的表现。

- 固定本次题目与评分，在留出判分条件独立等假设下，**最优非递减 SAR 映射**的风险 MSE 单侧 95% 置信下限为数字题 0.0345、传记 0.0218。这些下限不能推广到任意校准函数或新题集。
- 在传记中为 SAR 增加**平均 token 数、不同年份数和年份分歧**，折外风险 MSE 从 **0.1264 降至 0.0816**，降低量的配对 95% 区间为 [0.0140, 0.0734]。这种关联可能与题材、分词和资料丰富程度有关。
- 数字题上，在相同的 10 次调用预算下，直接采样 10 次的风险 MSE 为 0.0822，采样 8 次再让**同一模型复核两次**为 0.0861，未观察到明确改善。

[风险信息分析与跨模型对照](risk_study/RISK_INFORMATION.md) · [折外预测图](risk_study/information_comparison.png) · [数字题结果](risk_study/information_numbers.json) · [传记结果](risk_study/information_biographies.json) · [扩展对照](risk_study/information_controls.json)

## 离线复现

仓库已包含统计分析所需的 `.npz` 特征和标签。使用 Python 3.12，在仓库根目录安装依赖后即可离线重算，无需 GPU、模型权重或 API 密钥。测试会导入 `requests`，不会发送请求。

```bash
python -m pip install numpy==2.2.6 scipy==1.16.2 requests==2.32.5
python -B -m unittest discover -s risk_study -v
python -B risk_study/evaluate.py
python -B risk_study/longform.py
python -B risk_study/risk_information.py
python -B risk_study/information_controls.py
```

四个脚本依次重算概率评测、长文错误检测、校准后的风险信息和扩展对照，会更新 `risk_study/` 下的结果 JSON 和 `oof_*.npz` 折外预测。`evaluate.py` 终端打印的是合并各折的 AUROC。复核上表请查看 [`deepseek_results.json`](risk_study/deepseek_results.json) 中的 `by_k → 16 → calibrated → cal_SAR → within_auc`，结果约为 0.791。

<details>
<summary>用已保存的特征复算开头两题的预测概率</summary>

安装上述依赖后，从仓库根目录运行以下 Python 代码。题号对应 SimpleQA Verified 的 `original_index`。特征文件保留了评分和判分需要的数值，原始回答文本保存在未提交的本地缓存中。

```python
import numpy as np
from risk_study.evaluate import FOLDS, SEED, predict, scores

with np.load("risk_study/deepseek_features.npz") as data:
    ids = data["ids"]
    labels = data["errors"].mean(axis=1)
    sar = scores(data, 16)["SAR"][:, None]

fold = np.random.default_rng(SEED).permutation(len(ids)) % FOLDS
p, _ = predict(sar, None, labels, fold, np.ones(len(ids)))
for qid in (618, 2008):
    print(qid, f"{p[ids == qid].item():.2%}")
```

</details>

<details>
<summary>重新绘制两张实验图</summary>

安装中文字体（如 Microsoft YaHei 或 Noto Sans CJK SC），然后运行以下命令。

```bash
python -m pip install matplotlib==3.10.6
python -B risk_study/plot_longform.py
python -B risk_study/plot_information.py
```

</details>

<details>
<summary>从原始回答重建特征或重新采样</summary>

- [`prepare.py`](risk_study/prepare.py) 提取短回答特征。[长文预处理](risk_study/LONGFORM.md)和[附加信号提取](risk_study/RISK_INFORMATION.md)分别列出数据版本、缓存与运行顺序。重建语义特征还需要 PyTorch、Transformers 和相似度模型。
- [`collect.py`](risk_study/collect.py) 和 [`verify_candidates.py`](risk_study/verify_candidates.py) 默认检查缺失记录。按[采集说明](risk_study/README.md)准备数据并配置 `DEEPSEEK_API_KEY` 后，显式传入 `--run` 才会发出付费请求。重新采样会受到随机性与后端版本的影响。

</details>

## 原始实现与引用

[作者的实验脚本](src/scripts/)覆盖 [CoQA](src/scripts/coqa/)、[SciQ](src/scripts/sciq/) 和 [TriviaQA](src/scripts/trivia_qa/)。根目录的 [`requirements.txt`](requirements.txt) 记录原始 Linux 环境，包含 Conda 构建信息。建议为原始流程单独配置环境。准备好模型和 CUDA 后，可从仓库根目录运行以下示例。

```bash
cd src
sh parse_datasets.sh
sh scripts/coqa/ue_pipeline_opt-2.7b.sh
```

使用 SAR 方法时请引用[原论文](https://aclanthology.org/2024.acl-long.276/)。原实现基于 [Semantic Entropy](https://github.com/lorenzkuhn/semantic_uncertainty)，仓库代码沿用 [MIT 许可证](LICENSE)。

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{duan2024shifting,
  title={Shifting Attention to Relevance: Towards the Predictive Uncertainty Quantification of Free-Form Large Language Models},
  author={Duan, Jinhao and Cheng, Hao and Wang, Shiqi and Zavalny, Alex and Wang, Chenan and Xu, Renjing and Kailkhura, Bhavya and Xu, Kaidi},
  booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  pages={5050--5063},
  year={2024}
}
```

</details>
