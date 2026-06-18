# AG-MERF 方法部分内部详细稿

> 说明：本文件是内部详细方法稿，不是正式投稿版本。  
> 写法尽量接近论文 Methods 的叙述方式，但比正式论文更细、更解释性，用于后续整理正式方法部分、绘制模型图和统一团队内部理解。  
> 正式论文中需要进一步压缩重复解释、弱化实现细节、强化方法学表述。

---

## Methods

### Study Design and Analytical Objective

本研究旨在构建一个面向真实医院检测条件的抑郁表型风险建模框架。与传统固定输入预测模型不同，本研究的核心问题不是在一组固定特征上寻找单一最优分类器，而是在不同患者可获得检测数据并不一致的现实条件下，建立一个能够根据数据可得性切换风险建模支路、并输出统一风险概率的多模态框架。

在真实临床环境中，患者检测数据具有明显异质性。一部分患者可能只完成基础临床问卷或常规临床评估；一部分患者可能能够完成有限数量的靶向蛋白检测，但无法获得完整蛋白组或代谢组数据；另一部分患者则可能具备较完整的本地蛋白组和代谢组检测信息。如果使用传统固定输入模型，通常需要在建模前人为选择一个统一特征空间，这会带来两个问题。第一，模型可能只能服务于某一种检测条件，难以适配真实医院中的不同检测路径。第二，如果强行把所有模态拼接在一起，则会排除缺少某些模态的患者，或者需要大量缺失填补，从而削弱临床可用性和解释性。

基于这一背景，本文提出 **AG-MERF (Availability-Gated Multimodal Expert Risk Framework)**。该框架将抑郁风险预测表述为一个由检测可得性驱动的多支路风险建模问题。具体而言，AG-MERF 首先对本地临床问卷进行泄漏控制，形成可用于低成本筛查的临床基础表示；随后利用 UK Biobank 大队列蛋白组数据学习蛋白层面的外部先验，并将该先验转化为本地有限检测场景下的 targeted protein panel；最后，在患者具备本地蛋白组、代谢组等较完整检测时，框架切换到患者自身组学驱动的本地多模态支路。所有支路共享统一的风险输出语义，即患者个体处于抑郁表型状态的连续风险概率。

本研究的主要终点为本地医院队列中经临床评估得到的抑郁表型状态。模型输出记为：

$$
\hat{p}_i
=
P(y_i=1 \mid \mathbf{x}_i),
$$

其中 `y_i=1` 表示患者 `i` 处于抑郁表型状态，`y_i=0` 表示非抑郁表型状态，`\mathbf{x}_i` 表示患者当前可获得的临床和分子检测信息。需要强调的是，模型输出是连续风险概率，而不是单纯的离散类别标签。疾病程度分级用于队列描述、分层可视化和结果解释，但不作为当前框架的主要预测终点。

---

### Data Sources and Modality Definition

本研究包含两个层面的数据来源：本地医院多模态队列和 UK Biobank 外部蛋白组队列。本地医院队列是模型开发和内部验证的核心数据来源，包含临床问卷、炎症因子、蛋白组学和代谢组学信息。UK Biobank 蛋白组数据作为外部知识库，用于学习大样本人群中蛋白与抑郁相关表型之间的群体层面关联。

本地医院队列共有 55 例样本，原始数据包含 5324 列变量。二分类标签中，非抑郁样本为 17 例，抑郁样本为 38 例。程度标签分布为：0 级 17 例，1 级 4 例，2 级 9 例，3 级 8 例，4 级 17 例。由于样本量有限而组学维度较高，本研究在所有本地建模过程中均强调训练折内预处理、正则化估计和重复重采样验证，以尽量降低高维小样本建模中的过拟合和信息泄漏风险。

本地数据的主要模态定义如下。临床问卷模态记为 `C`，包含基础临床问卷、人格特征和相关临床信息。蛋白组学模态记为 `P`，表示本地患者自身蛋白组检测。代谢组学模态记为 `M`，表示本地患者自身代谢组检测。UKB 外部先验指导的有限蛋白面板记为 `E`，其中 `E` 不是 UKB 患者数据本身，而是 external-prior-guided targeted panel 的缩写。换言之，`E` 支路中的蛋白值仍然来自本地患者实际检测，只是这些蛋白的候选集合和优先级由 UKB 外部先验指导。

炎症因子数据在原始数据中存在，但该模态具有明显批次缺失：部分患者，尤其是最后一批患者，并未检测炎症因子。考虑到该缺失机制可能与检测批次相关，而非随机缺失，炎症因子当前不作为 AG-MERF 主线框架的核心输入支路。后续如果补充更多炎症因子检测或能够明确处理批次缺失机制，可将其扩展为额外的 expert branch。

对本地患者 `i`，完整候选输入可写为：

$$
\mathbf{x}_i
=
\left(
\mathbf{x}_i^C,
\mathbf{x}_i^E,
\mathbf{x}_i^P,
\mathbf{x}_i^M
\right),
$$

其中 `\mathbf{x}_i^C` 为泄漏控制后的临床问卷表示，`\mathbf{x}_i^E` 为患者在 UKB-guided targeted protein panel 上的本地检测值，`\mathbf{x}_i^P` 为患者本地蛋白组检测，`\mathbf{x}_i^M` 为患者本地代谢组检测。该表达式表示完整的候选输入空间，并不意味着每位患者均具有所有模态。患者实际可用模态由模态可得性向量定义。

---

### Leakage-Controlled Clinical Representation

临床问卷是最容易获得、成本最低的输入来源，因此在 AG-MERF 中被设定为所有支路的基础临床锚点。然而，临床问卷同时也是最容易产生标签泄漏的模态。部分问卷变量可能与抑郁标签或临床诊断过于接近，例如直接反映抑郁症状的量表、诊断相关记录、结局衍生项、焦虑和睡眠近邻变量，以及既往精神疾病或抑郁史等。如果这些变量直接进入模型，模型可能获得较高预测性能，但这种性能可能来自对标签定义的间接复现，而不一定代表真实低成本筛查能力。

因此，本研究首先对临床问卷进行 phenotype-proximity and leakage audit。该步骤的目的不是普通意义上的特征选择，而是定义一个更接近真实低成本筛查场景的临床输入空间。设原始临床问卷特征集合为：

$$
X_{\mathrm{questionnaire}},
$$

设经人工审计和规则筛查后剔除的表型近邻变量集合为：

$$
X_{\mathrm{proximal}},
$$

则泄漏控制后的临床表示定义为：

$$
X_C
=
X_{\mathrm{questionnaire}}
\setminus
X_{\mathrm{proximal}}.
$$

当前主实验中，经泄漏控制后临床支路保留 39 个非近邻问卷特征。该临床表示具有三重作用。第一，它定义低成本筛查场景下可用的临床输入；第二，它作为 UKB 外部先验和本地组学增强的共同参照；第三，它使后续性能提升更容易解释为外部先验或本地组学带来的增益，而不是由标签近邻变量驱动的虚高性能。

---

### Within-Fold Preprocessing and Leakage Avoidance

由于本地队列样本量较小而分子特征维度较高，本研究将所有预处理和特征筛选操作严格嵌套在训练折内部完成。每一次交叉验证划分中，训练折用于估计缺失填补参数、标准化参数、低方差过滤规则、候选特征筛选结果和模型参数；测试折仅用于最终性能评估，不参与任何数据变换或特征选择过程。

对第 `j` 个特征，标准化过程写为：

$$
z_{ij}
=
\frac{x_{ij}-\mu_{\mathrm{train},j}}
{\sigma_{\mathrm{train},j}},
$$

其中 `\mu_{\mathrm{train},j}` 和 `\sigma_{\mathrm{train},j}` 仅由当前训练折估计，并随后应用于对应测试折。对于高维组学模态，任何与特征筛选、候选蛋白面板确定或本地证据估计相关的步骤均遵循同样原则。该设计避免测试样本信息在预处理阶段进入模型，从而降低内部验证中的信息泄漏风险。

在 UKB-guided panel 支路中，本地训练折证据 `E_L(j)` 也只能由训练折估计。换言之，UKB 外部先验可以预先作为外部知识库存在，但本地证据与外部先验的结合、候选蛋白排序以及最终本地模型拟合，均应在训练折内部完成。

---

### External Proteomic Prior from UK Biobank

UK Biobank 蛋白组数据在本研究中被视为外部知识库，而不是本地患者数据的替代来源。其核心作用是学习大样本人群中蛋白与抑郁相关表型之间的关联，并将这些关联压缩为蛋白层面的可迁移先验，用于指导本地有限检测场景下的 targeted protein panel 构建。

设 UKB 外部蛋白组队列为：

$$
D_E
=
\left\{
\left(
\mathbf{u}_k,
y_k^E
\right)
\right\}_{k=1}^{N_E},
$$

其中 `\mathbf{u}_k` 表示 UKB 个体 `k` 的蛋白组特征，`y_k^E` 表示 UKB 中定义的抑郁相关表型，`N_E` 表示 UKB 外部队列样本量。外部先验提取函数记为：

$$
\Pi_E
=
G(D_E).
$$

更具体地，外部蛋白先验可以表示为：

$$
\Pi_E
=
\left\{
\pi_E(j),
s_E(j),
q_E(j)
\right\}_{j \in P_E},
$$

其中 `P_E` 表示 UKB 中可用蛋白集合，`\pi_E(j)` 表示蛋白 `j` 的外部优先级或可信度，`s_E(j)` 表示其风险方向，`q_E(j)` 表示该证据的稳定性或质量。内部理解上，`\pi_E(j)` 回答“这个蛋白在 UKB 大队列中是否重要”，`s_E(j)` 回答“该蛋白升高对应风险升高还是降低”，`q_E(j)` 回答“这个结论是否稳定可靠”。

在外部先验提取阶段，本研究考虑了多种候选学习器和证据来源，包括 LightGBM、ElasticNet 和 attention-based tabular encoder。LightGBM 适合大样本表格数据，能够捕捉蛋白与抑郁表型之间的非线性关系。相比单纯 split frequency，gain importance 更适合作为蛋白优先级依据，因为 gain 反映某个蛋白参与分裂后带来的损失下降贡献，而不仅仅记录该蛋白被使用的次数。一个蛋白即使分裂次数不多，如果其关键分裂显著降低损失，也应被认为具有较高优先级。

ElasticNet 提供稀疏线性方向证据。其优势在于方向清楚、解释稳定，可辅助判断蛋白与风险之间的正负关系。设 ElasticNet 系数为 `\beta_j`，则 `\beta_j > 0` 可以理解为蛋白升高与风险增加方向一致，`\beta_j < 0` 可以理解为蛋白升高与风险降低方向一致。attention-based tabular encoder 或 FT-Transformer 可以作为 UKB 大样本中的深度表征探索，用于捕捉高阶蛋白交互，但其蛋白级归因不如 gain importance 或线性系数直接，因此不作为当前外部先验主线。

概念上，蛋白优先级可以写为多证据整合函数：

$$
\pi_E(j)
=
\mathcal{A}
\left(
\mathcal{I}^{tree}_j,
\mathcal{I}^{linear}_j,
\mathcal{I}^{stat}_j,
\mathcal{I}^{stab}_j
\right),
$$

其中 `\mathcal{I}^{tree}_j` 表示树模型贡献，`\mathcal{I}^{linear}_j` 表示线性稀疏模型证据，`\mathcal{I}^{stat}_j` 表示统计检验证据，`\mathcal{I}^{stab}_j` 表示稳定性证据。该表达强调外部先验是蛋白层面的证据整合，而不是某一个 UKB 预测分数的直接迁移。

---

### UKB-Guided Targeted Protein Panel Construction

在真实医院场景中，完整蛋白组检测成本较高，不一定适用于所有患者。相比之下，有限数量蛋白构成的 targeted panel 更接近可落地的检测形式。因此，UKB 外部先验的主要作用是指导有限蛋白检测面板构建，而不是直接替代本地患者风险建模。

设 UKB 蛋白集合为 `P_E`，本地医院可检测蛋白集合为 `P_L`。只有二者交集中的蛋白才可能进入本地 targeted panel：

$$
P_E \cap P_L.
$$

最终 UKB-guided targeted panel 定义为：

$$
S_E
=
\operatorname{TopK}_{j \in P_E \cap P_L}
H
\left(
\pi_E(j),
E_L(j),
s_E(j)
\right),
$$

其中 `S_E` 表示最终候选蛋白面板，`E_L(j)` 表示本地训练折内蛋白 `j` 的证据，`\pi_E(j)` 和 `s_E(j)` 分别表示 UKB 外部优先级和方向，`H()` 表示综合排序函数。当前主线中，UKB LightGBM gain panel 包含 75 个蛋白，是 limited-testing branch 的主要外部先验面板。

需要特别强调的是，`S_E` 是蛋白集合，不是风险分数。本地患者在 UKB-limited branch 中的面板输入为：

$$
\mathbf{x}_i^E
=
\mathbf{x}_i^P[S_E],
$$

即患者自身在 `S_E` 面板上的实际检测值。因此，UKB 的作用是决定“哪些蛋白值得检测和建模”，而最终患者风险仍由本地患者自己的临床问卷和面板蛋白检测值决定。

---

### Availability-Aware Multimodal Risk Framework

AG-MERF 的核心是将不同临床检测条件统一到一个可得性门控风险框架中。对本地患者 `i`，定义模态可得性向量：

$$
\mathbf{m}_i
=
\left(
m_i^C,
m_i^E,
m_i^P,
m_i^M
\right),
$$

其中 `m_i^C` 表示临床问卷是否可用，`m_i^E` 表示 UKB-guided targeted protein panel 是否可用，`m_i^P` 表示本地蛋白组是否可用，`m_i^M` 表示本地代谢组是否可用。该向量用于决定患者进入哪个风险支路，或在更一般形式下决定不同 expert branch 的组合权重。

定义支路集合：

$$
\mathcal{R}
=
\{
C,
CE,
CP,
CM,
CPM
\},
$$

其中 `C` 表示 clinical-only branch，`CE` 表示 clinical plus external-prior-guided targeted panel branch，`CP` 表示 clinical plus proteomics branch，`CM` 表示 clinical plus metabolomics branch，`CPM` 表示 clinical plus full local omics branch。

在硬路由形式下，患者支路由模态可得性函数决定：

$$
r_i
=
\rho(\mathbf{m}_i),
$$

并有：

$$
\alpha_{i,r}
=
\mathbb{I}
\left[
\rho(\mathbf{m}_i)=r
\right].
$$

例如，`\rho(1,0,0,0)=C` 表示只有临床问卷时进入临床支路；`\rho(1,1,0,0)=CE` 表示临床问卷加 targeted panel 时进入 UKB-limited 支路；`\rho(1,0,1,1)=CPM` 表示临床问卷加本地蛋白组和代谢组时进入完整本地组学支路。

在更一般的软门控形式下，支路权重可写为：

$$
\boldsymbol{\alpha}_i
=
\operatorname{softmax}
\left(
g
\left(
\mathbf{m}_i,
\mathbf{z}_i;
\Pi_E
\right)
\right),
$$

其中 `g()` 为门控函数，`\mathbf{z}_i` 表示患者模态编码后的表示，`\Pi_E` 表示 UKB 外部先验。硬路由可以看作软门控的特例，即某一支路权重为 1，其余支路权重为 0。

---

### Modality-Specific Encoding and Prior-Guided Adaptation

AG-MERF 首先将各模态输入映射到模态特异性表示空间。临床问卷编码为：

$$
\mathbf{z}_i^C
=
\phi_C
\left(
\mathbf{x}_i^C
\right).
$$

UKB-guided targeted panel 编码为：

$$
\mathbf{z}_i^E
=
\phi_E
\left(
\mathbf{x}_i^E
\right).
$$

本地蛋白组编码为：

$$
\mathbf{z}_i^P
=
\phi_P
\left(
\mathbf{x}_i^P
\right).
$$

本地代谢组编码为：

$$
\mathbf{z}_i^M
=
\phi_M
\left(
\mathbf{x}_i^M
\right).
$$

这里的 `\phi_C`、`\phi_E`、`\phi_P` 和 `\phi_M` 不一定表示神经网络编码器，而是泛指各模态的表征函数。在当前实验实现中，它们可以对应训练折内标准化、特征筛选、稀疏建模、树模型输入空间或集成学习器所使用的特征表示。

对于 UKB-limited branch，targeted panel 表征还需要与 UKB 外部先验结合。定义 prior-guided panel adapter：

$$
\tilde{\mathbf{z}}_i^E
=
A_E
\left(
\mathbf{z}_i^E;
\Pi_E
\right),
$$

其中 `A_E` 表示先验引导的面板适配函数，`\tilde{\mathbf{z}}_i^E` 表示经过外部蛋白先验调制后的面板表征。该模块的作用是将患者自身的面板蛋白检测值与 UKB 大队列提供的蛋白优先级和方向信息结合起来。它是外部知识与本地患者风险建模之间的连接点。

---

### Branch-Specific Representation Functions

不同支路根据可用模态构建不同表征。Clinical-only branch 的表征为：

$$
\Psi_C(\mathbf{x}_i)
=
\phi_C
\left(
\mathbf{x}_i^C
\right).
$$

UKB-limited branch 的表征为：

$$
\Psi_{CE}
\left(
\mathbf{x}_i;
\Pi_E
\right)
=
\left[
\phi_C
\left(
\mathbf{x}_i^C
\right),
\tilde{\mathbf{z}}_i^E
\right],
$$

其中：

$$
\tilde{\mathbf{z}}_i^E
=
A_E
\left(
\phi_E
\left(
\mathbf{x}_i^E
\right);
\Pi_E
\right).
$$

Clinical plus proteomics branch 的表征为：

$$
\Psi_{CP}(\mathbf{x}_i)
=
\left[
\phi_C
\left(
\mathbf{x}_i^C
\right),
\phi_P
\left(
\mathbf{x}_i^P
\right)
\right].
$$

Clinical plus metabolomics branch 的表征为：

$$
\Psi_{CM}(\mathbf{x}_i)
=
\left[
\phi_C
\left(
\mathbf{x}_i^C
\right),
\phi_M
\left(
\mathbf{x}_i^M
\right)
\right].
$$

Full local omics branch 的表征为：

$$
\Psi_{CPM}(\mathbf{x}_i)
=
\left[
\phi_C
\left(
\mathbf{x}_i^C
\right),
\phi_P
\left(
\mathbf{x}_i^P
\right),
\phi_M
\left(
\mathbf{x}_i^M
\right)
\right].
$$

这些支路不是彼此孤立的模型，而是统一 expert bank 中针对不同数据可得性条件的支路实例。

---

### Expert Risk Heads and Unified Risk Output

对每个支路 `r \in \mathcal{R}`，定义一个 branch-specific risk head：

$$
\ell_{i,r}
=
h_r
\left(
\Psi_r
\left(
\mathbf{x}_i;
\Pi_E
\right);
\theta_r
\right),
$$

其中 `h_r` 表示支路 `r` 的风险函数，`\theta_r` 表示对应参数，`\ell_{i,r}` 表示该支路输出的 logit。具体学习器，例如 XGBoost、CatBoost、ExtraTrees、ElasticNet 或 BroadVote，均可视为 `h_r()` 的实现方式，而不是 AG-MERF 的核心创新点。

在软门控形式下，最终 logit 为：

$$
\ell_i
=
\sum_{r \in \mathcal{R}}
\alpha_{i,r}
\ell_{i,r}.
$$

代入各支路风险函数可得：

$$
\ell_i
=
\sum_{r \in \mathcal{R}}
\alpha_{i,r}
h_r
\left(
\Psi_r
\left(
\mathbf{x}_i;
\Pi_E
\right);
\theta_r
\right).
$$

最终风险概率为：

$$
\hat{p}_i
=
\sigma
\left(
\ell_i
\right).
$$

因此 AG-MERF 的统一风险函数可写为：

$$
\hat{p}_i
=
\sigma
\left[
\sum_{r \in \mathcal{R}}
\alpha_{i,r}
h_r
\left(
\Psi_r
\left(
\mathbf{x}_i;
\Pi_E
\right);
\theta_r
\right)
\right],
\quad
\boldsymbol{\alpha}_i
=
\operatorname{softmax}
\left(
g
\left(
\mathbf{m}_i,
\mathbf{z}_i;
\Pi_E
\right)
\right),
\quad
\Pi_E
=
G(D_E).
$$

该公式同时表达了三个核心机制：第一，外部 UKB 蛋白先验通过 `\Pi_E` 进入模型；第二，患者模态可得性通过 `\mathbf{m}_i` 影响支路权重；第三，不同 expert branch 的输出在统一风险空间中聚合。

---

### Model Instantiation in Current Experiments

AG-MERF 框架本身不依赖单一机器学习算法。具体学习器是 branch risk head 的实现方式。在当前实验中，不同支路根据样本规模、特征维度和输入结构选择相对合适的实现。

Clinical-only branch 使用清洗后的 39 个临床问卷特征，当前较优实现为 XGBoost。该支路用于低成本筛查场景，并作为后续外部先验和本地组学增强的临床锚点。

UKB-limited branch 使用清洗临床问卷和 UKB LightGBM-gain targeted panel。当前较优实现为 clinical-anchored fusion，即在同一概率空间中融合临床问卷支路和 UKB-gain panel 支路。该支路强调的是外部先验引导的有限检测风险 refinement，而不是直接迁移 UKB 风险模型。

Local-omics branch 使用清洗临床问卷、本地蛋白组和本地代谢组。当前较优实现为 BroadVote，用于在小样本高维多模态场景下提高预测稳定性。由于本地代谢组在消融实验中表现出明显增益，该支路最终代表本地检测充分条件下的主分子增强路径。

这些学习器不应被解释为论文方法创新本身。论文方法创新在于：以模态可得性组织风险支路，以 UKB 外部先验构建有限检测面板，并将不同检测场景统一到同一个 expert risk framework 中。

---

### Regularized Local Estimation

由于本地样本量有限，且蛋白组和代谢组特征维度远高于样本数，本研究在本地风险建模中强调正则化和稳健估计。以正则化逻辑风险模型为例，风险概率可写为：

$$
\hat{p}_i
=
\sigma
\left(
\beta_0
+
\mathbf{x}_i^\top
\boldsymbol{\beta}
\right).
$$

ElasticNet 形式的估计目标为：

$$
\hat{\boldsymbol{\theta}}
=
\arg\min_{\boldsymbol{\theta}}
\mathcal{L}_{Bernoulli}
\left(
\mathbf{y},
\hat{\mathbf{p}}
\right)
+
\lambda
\left[
\alpha
\lVert
\boldsymbol{\beta}
\rVert_1
+
\frac{1-\alpha}{2}
\lVert
\boldsymbol{\beta}
\rVert_2^2
\right].
$$

其中 `L1` 项促进稀疏特征选择，`L2` 项提高估计稳定性，`\lambda` 控制总体正则化强度，`\alpha` 控制 L1 和 L2 的相对权重。对于 UKB-guided targeted panel 支路，由于特征维度已经通过外部先验压缩，树集成学习器可用于捕捉有限蛋白面板与临床表示之间的非线性关系。

---

### Training Objective

AG-MERF 的基础训练目标为风险预测损失。对二分类风险输出，采用 Bernoulli negative log-likelihood：

$$
\mathcal{L}_{risk}
=
-
\frac{1}{n}
\sum_{i=1}^{n}
\left[
y_i
\log
\left(
\hat{p}_i
\right)
+
\left(
1-y_i
\right)
\log
\left(
1-\hat{p}_i
\right)
\right].
$$

考虑本地高维小样本建模风险，引入正则化项：

$$
\Omega(\Theta)
=
\sum_{r \in \mathcal{R}}
\Omega_r(\theta_r),
$$

其中 `\Theta` 表示所有支路参数。基础目标为：

$$
\min_{\Theta}
\mathcal{L}_{risk}
+
\lambda
\Omega(\Theta).
$$

对于 UKB-guided targeted panel branch，还可以从方法论上引入外部先验约束：

$$
\Omega_E
\left(
\Theta_E;
\Pi_E
\right),
$$

其中 `\Theta_E` 表示 limited-testing branch 中与外部先验相关的参数。整体目标可写为：

$$
\min_{\Theta}
\mathcal{L}_{risk}
+
\lambda
\Omega(\Theta)
+
\gamma
\Omega_E
\left(
\Theta_E;
\Pi_E
\right).
$$

当前实验中，UKB 外部先验主要通过 targeted panel construction 和 branch input refinement 体现，而不一定显式写成复杂惩罚项。但上述目标函数有助于理解：UKB 先验本质上是在约束本地小样本模型的假设空间，而不是直接替代本地患者风险模型。

---

### Evaluation Design and Experimental Correspondence

为验证 AG-MERF 的方法逻辑，实验部分围绕三类数据可得性场景展开。第一类为 clinical-only 场景，仅使用泄漏控制后的临床问卷，评价框架在低成本筛查条件下的基础风险建模能力。第二类为 UKB-limited 场景，使用清洗临床问卷和 UKB-guided targeted protein panel，评价外部蛋白先验在检测资源有限条件下是否能够增强本地风险建模。第三类为 local-omics 场景，使用清洗临床问卷、本地蛋白组和本地代谢组，评价患者自身组学信息在检测充分条件下的风险分层价值。

当前主结果显示，clinical-only branch 取得 AUC 0.866 ± 0.112、AUPRC 0.940 ± 0.058、balanced accuracy 0.794 和 Brier score 0.136。UKB-limited branch 取得 AUC 0.901 ± 0.116、AUPRC 0.947 ± 0.074、balanced accuracy 0.828 和 Brier score 0.112。Local-omics branch 取得 AUC 0.976 ± 0.041、AUPRC 0.989 ± 0.019、balanced accuracy 0.887 和 Brier score 0.070。

这些结果与框架设计形成对应关系。Clinical-only branch 说明泄漏控制后的临床问卷可以形成低成本筛查支路；UKB-limited branch 说明外部大队列蛋白先验在转化为本地可检测 targeted panel 后能够增强有限检测场景；Local-omics branch 说明当患者自身本地组学检测充分可得时，本地分子信号能够进一步提升风险分层能力。

消融实验进一步用于区分不同信息进入框架的方式。UKB 相关消融表明，直接迁移 UKB 分数并不稳定，UKB 信息更适合被压缩为蛋白优先级并转化为 targeted panel。Local-omics 消融表明，本地代谢组和完整本地组学是检测充分场景下主要性能来源，而 UKB 先验在完整本地组学已经可得时不一定继续提供额外增益。这一结果支持本文对外部先验和患者自身组学的场景边界定义：检测不足时使用 UKB 先验指导有限面板；检测充分时优先利用患者自身本地组学。

---

### Methodological Summary

AG-MERF 将抑郁表型风险预测从固定输入分类问题重新组织为检测可得性驱动的多支路风险建模问题。其方法核心包括四个部分。第一，通过 phenotype-proximity audit 构建泄漏控制后的临床基础表示，定义真实低成本筛查输入。第二，将 UKB 大队列蛋白组信息压缩为蛋白层面的外部先验，并用于构建本地可检测 targeted protein panel。第三，通过模态可得性向量和 availability gate 将患者输入映射到相应 expert branch。第四，通过统一风险函数将不同支路输出整合为同一语义下的个体化抑郁风险概率。

因此，AG-MERF 的重点不在于某一个具体机器学习器，而在于一种可根据临床检测条件切换的风险建模框架。具体学习器可以随数据规模、模态结构和任务需求替换，但框架中的 clinical anchor、external proteomic prior、availability gate 和 branch expert bank 构成了方法的主体结构。
