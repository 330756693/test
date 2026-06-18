# 方法部分草稿

## Methods

### Study Design and Analytical Objective

本研究旨在构建一个面向真实医院检测场景的抑郁表型风险分层框架。与固定输入的传统预测模型不同，本研究关注临床实践中常见的数据可得性差异：部分患者仅具有基础临床问卷信息，部分患者可完成有限蛋白检测，另一些患者则具备较完整的本地组学检测资料。因此，本文提出一种 UK Biobank 外部蛋白先验引导的 availability-aware multimodal risk modeling framework，用于在不同检测条件下输出统一的个体化抑郁风险概率。

本研究的主要终点为本地医院队列中经临床评估得到的抑郁表型状态。模型输出为连续风险概率，用于刻画个体处于抑郁表型的相对风险，而非局限于离散标签判定。疾病程度分级用于队列表型描述、探索性可视化和结果解释，不作为主要模型终点。

### Data Sources

研究数据包括本地医院多模态队列和 UK Biobank 蛋白组外部队列。本地医院队列包含临床问卷、炎症因子、蛋白组学和代谢组学信息，构成模型开发和内部验证的主要数据来源。由于本地样本量有限而分子特征维度较高，本研究采用严格的训练折内预处理、正则化建模和重复分层重采样验证，以降低小样本高维建模中的过拟合风险。

UK Biobank 蛋白组数据作为外部知识库，用于学习大样本人群中蛋白与抑郁表型之间的群体层面关联。UKB 数据不被视为本地患者个体检测值的替代来源，而被转换为蛋白优先级、风险方向和候选面板先验，用于指导本地小样本模型的特征构造和模型约束。

### Leakage-Controlled Clinical Representation

临床问卷变量首先经过 phenotype-proximity and leakage audit。该步骤旨在剔除与研究终点过于接近、可能直接编码抑郁状态或临床诊断信息的变量，包括结局衍生项、抑郁症状近邻量表、焦虑和睡眠相关量表，以及精神疾病、睡眠障碍或抑郁症既往史等可能导致信息泄漏的临床记录。经审计后的临床表示定义为：

$$
X_C =
X_{\mathrm{questionnaire}}
\setminus
X_{\mathrm{proximal}}
$$

其中 `X_questionnaire` 表示原始临床问卷变量集合，`X_proximal` 表示经审计后排除的表型近邻变量集合。该设计使临床分支更接近真实低成本筛查场景，并为后续外部先验和本地组学增强提供严格参照。

### Within-Fold Preprocessing

所有本地建模步骤均嵌套在交叉验证训练折内部完成，包括缺失填补、标准化、低方差过滤和高维特征筛选。对于第 `j` 个特征，标准化过程写为：

$$
z_{ij}
=
\frac{x_{ij}-\mu_{\mathrm{train},j}}
{\sigma_{\mathrm{train},j}}
$$

其中 `mu_train,j` 和 `sigma_train,j` 仅由当前训练折估计，并随后应用于对应测试折。该策略避免测试样本参与任何数据变换或特征选择过程，从而降低内部验证中的信息泄漏风险。

### External Proteomic Prior from UK Biobank

设 UKB 外部蛋白组队列为：

$$
D_E
=
\left\{
\left(\mathbf{x}_i^E, y_i^E\right)
\right\}_{i=1}^{n_E}
$$

其中 `x_i^E` 表示外部队列中的蛋白组特征，`y_i^E` 表示外部抑郁相关表型。外部知识提取函数 `G` 将 UKB 大队列压缩为蛋白层面的可迁移先验：

$$
\Pi_E
=
G(D_E)
=
\left\{
\pi_E(j), s_E(j)
\right\}_{j \in P_E}
$$

其中 `pi_E(j)` 表示蛋白 `j` 的外部优先级或可信度，`s_E(j)` 表示其风险方向，`P_E` 表示 UKB 蛋白集合。`G` 可整合树模型贡献、线性稀疏效应、病例-对照效应量和多重检验校正证据。该外部先验用于约束本地小样本模型的假设空间，而非将 UKB 模型直接作为本地患者的最终风险模型。

在外部先验提取阶段，本研究考虑了稀疏线性模型、梯度提升树和 attention-based tabular encoder 等候选学习器。稀疏线性模型能够提供稳定的方向性证据，但对非线性蛋白-表型关系的表达能力有限；attention-based tabular encoder 具有更强表征能力，但其特征归因不如蛋白级优先级直接可迁移。综合非线性建模能力、计算效率、蛋白级可解释性和本地迁移验证需求，最终外部先验提取以 LightGBM-centered protein priority 为主，并以线性和统计证据辅助风险方向与稳健性判断。

### Availability-Aware Multimodal Risk Framework

对于本地患者 `i`，其多模态输入表示为：
$$
\mathbf{x}_i
=
\left(
\mathbf{x}_i^C,
\mathbf{x}_i^P,
\mathbf{x}_i^M
\right)
$$
其中 `x_i^C` 表示泄漏控制后的临床表示，`x_i^P` 表示患者自身蛋白检测值，`x_i^M` 表示患者自身代谢组检测值。考虑到检测数据并非对所有患者均完整可得，定义模态可得性向量：
$$
\mathbf{m}_i
=
\left(
m_i^C,
m_i^E,
m_i^P,
m_i^M
\right)
$$
其中 `m_i^E` 表示 UKB-guided targeted protein panel 是否被实际检测，`m_i^P` 表示完整本地蛋白组是否可用，`m_i^M` 表示本地代谢组是否可用。

整个框架通过一个统一的模态门控风险函数定义。为避免将不同检测场景写成彼此独立的模型，本文使用门控函数 `rho(m_i)` 将患者的模态可得性映射到相应风险支路：

$$
\hat{p}_i
= \sigma \left[
\sum_{r \in \mathcal{R}}
\mathbb{I}\{\rho(\mathbf{m}_i)=r\}
\left(
b_r + h_r\left(\Psi_r(\mathbf{x}_i;\Pi_E);\theta_r\right)
\right)
\right],
\quad
\mathcal{R}=\{C,CE,CP,CM,CPM\},
\quad
\Pi_E=G(D_E).
$$

其中 `p_hat_i` 表示患者 `i` 的抑郁表型风险概率；`sigma` 为概率映射函数；`rho(m_i)` 为由模态可得性决定的门控函数；`C`、`CE`、`CP`、`CM` 和 `CPM` 分别表示 clinical-only、clinical plus external-prior-guided targeted panel、clinical plus proteomics、clinical plus metabolomics 和 clinical plus full local omics 五类支路。`Psi_r` 为支路特异性表征函数，`h_r` 为对应风险函数，`theta_r` 为支路参数。

不同支路的表征函数定义为：

$$
\Psi_r(\mathbf{x}_i;\Pi_E)=
\begin{cases}
\phi_C(\mathbf{x}_i^C), & r=C, \\
\left[\phi_C(\mathbf{x}_i^C),\phi_P(\mathbf{x}_i^P[S_E]),A_E(\mathbf{x}_i^P[S_E];\Pi_E)\right], & r=CE, \\
\left[\phi_C(\mathbf{x}_i^C),\phi_P(\mathbf{x}_i^P)\right], & r=CP, \\
\left[\phi_C(\mathbf{x}_i^C),\phi_M(\mathbf{x}_i^M)\right], & r=CM, \\
\left[\phi_C(\mathbf{x}_i^C),\phi_P(\mathbf{x}_i^P),\phi_M(\mathbf{x}_i^M)\right], & r=CPM,
\end{cases}
$$

$$
S_E=\operatorname{TopK}_{j\in P_E\cap P_L}
H\left(E_L(j),\pi_E(j)\right).
$$

其中 `S_E` 表示由 UKB 外部先验和本地训练折证据共同确定的靶向蛋白面板。

在 `CE` 支路中，`S_E` 为 UKB 指导的有限蛋白面板，由本地训练折证据 `E_L(j)` 和外部先验 `pi_E(j)` 共同确定。需要强调的是，UKB 仅决定候选蛋白的先验优先级和面板构成；个体风险预测仍依赖患者自身的面板蛋白检测值 `x_i^P[S_E]`。

### Branch-Specific Instantiation

Clinical-only branch (`C`) 表示基础临床筛查场景，仅使用泄漏控制后的临床表示。该支路作为所有多模态增强的参照。

External-prior-guided targeted panel branch (`CE`) 表示有限分子检测场景。该支路利用 UKB 大队列先验筛选候选蛋白面板，并将患者自身面板蛋白值与临床表示联合建模。该设计用于模拟无法开展完整组学检测但可进行小规模靶向蛋白检测的医院应用场景。

Clinical plus proteomics branch (`CP`) 用于评估患者自身蛋白组数据是否能够为临床风险建模提供独立增益。Clinical plus metabolomics branch (`CM`) 用于评估代谢组作为更接近个体当前生理状态的分子表征是否能够补充临床信息。Clinical plus full local omics branch (`CPM`) 同时整合临床、蛋白组和代谢组，用于评估本地完整多模态检测条件下的风险建模上限。

### Model Instantiation

上述框架本身不依赖某一个特定机器学习模型。本文将具体学习器作为框架组件的实现方式，而非作为方法创新的核心。对于本地医院队列，由于样本量有限且组学维度较高，临床和本地组学支路主要采用正则化风险模型，以获得稀疏、稳定且可解释的参数估计。对于 UKB-guided targeted panel 支路，由于候选蛋白维度经过外部先验压缩，也引入树集成学习器以刻画有限蛋白面板与临床表示之间可能存在的非线性关系。

因此，在本文实现中，ElasticNet-regularized logistic risk models 主要用于本地小样本高维支路，ExtraTrees 用于评估 UKB 指导有限蛋白面板的非线性预测价值，LightGBM 则主要作为 UKB 大样本外部蛋白先验的中心提取器。Attention-based tabular encoder 或 FT-Transformer 被视为外部先验提取的补充探索，而不作为本地小样本最终预测器。这样的设计使模型复杂度与数据规模相匹配，同时将论文重点保持在 availability-aware multimodal framework 和 UKB-derived transferable prior 上。

### Regularized Local Estimation

由于本地队列样本量有限且组学特征维度较高，本研究采用正则化学习器作为本地风险函数的主要实现形式。以正则化逻辑风险模型为例，其估计目标为：
$$
p_i
=
\sigma\left(
\beta_0 + \mathbf{x}_i^\top \boldsymbol{\beta}
\right)
$$

$$
\boldsymbol{\theta}^{*}
=
\arg\min_{\boldsymbol{\theta}}
\mathcal{L}_{\mathrm{Bernoulli}}(\mathbf{y}, \mathbf{p})
+ \lambda
\left[
\alpha \lVert\boldsymbol{\beta}\rVert_1
+ \frac{1-\alpha}{2}
\lVert\boldsymbol{\beta}\rVert_2^2
\right].
$$



其中 `L_Bernoulli` 为 Bernoulli negative log-likelihood，`L1` 项促进稀疏特征选择，`L2` 项提高估计稳定性。对于 UKB-guided targeted panel 支路，本研究同时允许树集成学习器对有限蛋白面板与临床特征之间的非线性关系进行建模，以评估外部蛋白先验在本地风险分层中的可迁移性。

### Evaluation Design and Comparative Analysis

为评估不同数据可得性场景下的风险建模表现，本研究采用重复分层交叉验证进行内部验证。每一次划分均保持抑郁表型状态的比例相对稳定，且所有预处理、候选特征筛选和模型参数估计均限制在训练折内完成，测试折仅用于评估模型泛化表现。

模型评估采用多维指标，包括 receiver operating characteristic area under the curve (AUC)、area under the precision-recall curve (AUPRC)、balanced accuracy、F1-score、sensitivity、specificity 和 Brier score。AUC 用于评估整体排序能力，AUPRC 和 balanced accuracy 用于补充评价类别不均衡条件下的识别性能，Brier score 用于反映概率预测校准误差。

围绕统一框架中的不同风险支路，后续实验将比较 clinical-only、UKB-guided targeted panel、local proteomics、local metabolomics 和 full local omics 等场景，以判断外部蛋白先验和本地多模态检测分别带来的增益。所有分析均通过项目脚本统一执行，并设置固定随机种子，以保证数据处理、模型开发和结果生成流程可追踪。
