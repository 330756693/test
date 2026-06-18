# 实验部分初稿

## Experimental Validation

### Experimental Rationale

本研究的实验设计围绕 availability-aware multimodal risk modeling framework 展开。实验目的并非简单比较若干学习器的分数高低，而是验证所提出框架能否在不同临床检测可得性条件下保持一致的风险建模逻辑，并判断外部知识和本地组学信息分别在何种场景中具有增益。

因此，实验叙事按照三类临床可用信息逐层展开。第一类为仅具备泄漏控制后临床问卷信息的低成本筛查场景，用作严格基线。第二类为具备有限蛋白检测能力但无法获得完整本地组学的场景，用于评估 UKB 外部蛋白先验是否能够指导小样本本地风险建模。第三类为本地蛋白组和代谢组检测较完整的场景，用于评估患者自身组学信号对风险分层的增强作用。

这样的实验结构与方法部分的门控分支相对应：三类输入场景分别进入 clinical-only、UKB-limited 和 local-omics 支路，并在统一风险输出空间中比较（Figure 1）。队列规模、模态构成和最终特征空间见 Table 1。基于这一设计，后续结果不再被组织成简单的模型排行，而是直接回答框架提出时面对的核心问题：在真实医院中，检测数据不完整、外部知识不能直接迁移、本地样本量有限且组学维度很高时，如何构建可解释、可验证且可按检测条件切换的抑郁表型风险模型。

**[Figure 1. Experimental validation design.]**  
论文图待重绘；可参考 `results/04_paper_framework/framework_diagram_draft.svg`。

**[Table 1. Cohort and modality landscape.]**  
来源：`results/00_eda/tables/`、`results/01_main_experiment/tables/feature_set_summary.csv`、`run_manifest.csv`。

### Leakage-Controlled Clinical Reference

在多模态增强模型之前，本研究首先对临床问卷进行表型近邻审计，剔除抑郁症状近邻变量、诊断相关记录和结局衍生信息。该步骤的作用是定义低成本筛查场景中的可用输入，而不是把含有标签近邻信息的问卷变量包装成模型优势。经清洗后，临床支路保留 39 个非近邻问卷特征，用于构建 AG-MERF 的 clinical-only branch。

在该低成本输入场景下，AG-MERF clinical-only branch 取得 AUC 0.866 ± 0.112、AUPRC 0.940 ± 0.058、balanced accuracy 0.794 和 Brier score 0.136（Table 2; Figure 2）。这一结果将 clinical-only branch 定义为后续两类增强场景的临床锚点，而不是一个孤立的基线模型：当检测不足时，引入 UKB-derived proteomic prior；当本地组学检测充分时，引入患者自身分子表征。

**[Figure 2. Clean clinical reference and primary branch performance.]**  
已有结果：`results/01_main_experiment/figures/figure_02_local_model_auc_comparison.png`、`figure_03_metric_heatmap.png`。

### UKB-Derived Proteomic Prior in the Limited-Testing Scenario

在检测资源有限的场景中，UKB 外部蛋白组信息不被直接视为可迁移的患者风险分数，而是被转化为 targeted protein panel 的构建依据。该设计使外部大队列证据服务于本地小样本下的特征空间约束：临床支路仍然提供患者层面的基础风险估计，UKB-derived proteomic prior 只用于补充有限检测条件下的分子判别信息。

在 AG-MERF 的 UKB-limited branch 中，模型采用 clinical-anchored fusion，将清洗问卷支路与 UKB LightGBM-gain panel 支路在同一概率空间融合。这里使用 gain-based panel 的意义在于，gain 反映树分裂带来的损失下降贡献，比单纯 split frequency 更接近某个蛋白在关键切分中实际提供了多少判别增益。

经由这一临床锚定的有限检测支路，模型 AUC 提升至 0.901 ± 0.116，AUPRC 为 0.947 ± 0.074，balanced accuracy 为 0.828，Brier score 降至 0.112（Table 2）。对应消融结果进一步表明，UKB 信息只有在被压缩为本地可检测的蛋白面板后才更符合 limited-testing 场景（Figure 3）。因此，外部先验的主要价值在于指导有限检测面板，而不是替代本地风险建模。

**[Figure 3. UKB prior contribution under the limited-testing setting.]**  
已有结果：`results/02_ablation/figures/figure_03_ukb_transfer_ablation.png`。

**[Table 2. Primary performance of key framework branches.]**  
来源：`results/01_main_experiment/tables/local_cv_performance_summary.csv`、`results/01_main_experiment/tables/agmerf_main_branches.csv`。

| Framework branch | Internal ID | AUC | AUPRC | Balanced accuracy | Brier score | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| AG-MERF clinical-only branch | M18 | 0.866 ± 0.112 | 0.940 ± 0.058 | 0.794 | 0.136 | Final clinical-only branch |
| AG-MERF UKB-limited branch | M19 | 0.901 ± 0.116 | 0.947 ± 0.074 | 0.828 | 0.112 | Final limited-testing branch |
| Clinical plus local metabolomics | M9 | 0.970 ± 0.048 | 0.988 ± 0.017 | 0.882 | 0.070 | Dominant local molecular signal |
| Clinical plus full local omics | M10 | 0.973 ± 0.047 | 0.989 ± 0.017 | 0.899 | 0.075 | Strong full local testing branch |
| AG-MERF local-omics branch | M20 | 0.976 ± 0.041 | 0.989 ± 0.019 | 0.887 | 0.070 | Final full local testing branch |

### Patient-Derived Metabolomics Provides the Dominant Local Molecular Signal

在本地检测较充分的场景中，患者自身组学信息显著改变了模型表现。本地代谢组加入临床表示后，AUC 提升至 0.970 ± 0.048，balanced accuracy 达到 0.882；进一步整合本地蛋白组和代谢组后，AG-MERF local-omics branch 取得 AUC 0.976 ± 0.041 和 Brier score 0.070（Table 2）。模态加入路径进一步显示，性能提升主要由患者自身代谢组和完整本地组学支路驱动，而不是简单增加任意组学维度（Figure 4）。

这一结果强调了外部先验和患者自身组学之间的场景边界：检测不足时，UKB 先验用于构建有限蛋白面板；本地组学充分可得时，患者自身代谢和组学信号成为主要信息来源。换言之，AG-MERF 并不追求在所有场景中堆叠同一组特征，而是根据可获得的数据类型切换风险建模支路。

**[Figure 4. Local omics contribution under the full-testing setting.]**  
已有结果：`results/02_ablation/figures/figure_04_local_omics_ablation.png`、`figure_05_modality_addition_paths.png`。

### Ablation Analysis Supports Scenario-Specific Fusion

消融实验进一步说明，本文框架的关键并不是把所有可用信息无差别拼接，而是根据检测场景选择合适的信息入口。关键对比围绕三个问题展开：临床输入如何被定义，UKB 信息应以何种形式进入 limited-testing branch，以及本地不同组学模态分别贡献了什么（Figure 5; Table 3）。

结果显示，直接迁移 UKB 分数并未稳定增强临床参照，UKB 加入完整本地组学后也没有超过本地完整组学支路。相反，UKB-guided panel 在有限检测场景下表现更好，本地代谢组和完整组学在充分检测场景下表现更强。这组对比支持 availability-aware fusion 的设计逻辑：不同信息源的价值取决于患者实际可获得的数据类型，而不是取决于是否能被简单加入同一个模型。

**[Figure 5. Ablation map of framework components.]**  
已有结果：`results/02_ablation/figures/figure_01_key_ablation_overview.png`、`figure_02_delta_vs_clean_baseline.png`。

### Risk Probability Distributions Provide Patient-Level Interpretability

除整体性能指标外，关键支路的预测风险概率分布也呈现出与判别指标一致的分层趋势。clinical-only branch 已经形成可用的风险排序，UKB-guided limited panel 在有限检测场景下进一步扩大两类样本的风险差异，而完整本地组学支路显示出更清晰的风险分层结构（Figure 6; Table 2）。

该分析的意义不是替代 AUC 等整体指标，也不是从概率分布中推断机制，而是展示增强支路如何改变个体层面的风险排序。如果一个支路既提高整体判别指标，又在风险概率分布上形成更清晰的组间差异，则其更容易被解释为面向个体化风险分层的模型。

**[Figure 6. Predicted risk distributions across key framework branches.]**  
已有结果：`results/01_main_experiment/figures/figure_05_prediction_risk_distribution.png`。

### Reproduction-Based Comparison with Recent Depression Prediction Models

在完成主实验和消融实验后，本研究进一步加入近期抑郁症预测论文方法的实验对比，以评估 AG-MERF 在统一数据条件下相对于已有命名方法的表现。对比方法包括 TabNet-SHAP、weighted random forest (WRF)、JointAE-classifier、CrossAMF 和 GCN-Attention。这里复现的是各论文方法的核心建模机制，并按 clinical questionnaire only、clinical + UKB-guided panel 和 clinical + local omics 三类输入场景分别比较。

在与近期抑郁症预测方法的实验对比中，AG-MERF 在三类输入场景中均保持了竞争性表现（Table 4; Figure 7）。仅使用临床问卷时，AG-MERF clinical-only branch 取得 AUC 0.866 ± 0.112，高于 WRF 的 0.804 ± 0.144 以及其他深度表格模型，说明泄漏控制后的问卷变量仍包含可利用的非线性风险结构。

在 UKB-guided limited panel 场景中，AG-MERF UKB-limited branch 取得 AUC 0.901 ± 0.116，高于 WRF 的 0.815 ± 0.178、JointAE-classifier 的 0.692 ± 0.157、CrossAMF 的 0.672 ± 0.149、TabNet-SHAP 的 0.597 ± 0.178 和 GCN-Attention 的 0.540 ± 0.158（Table 4）。该结果说明，在小样本 limited-testing 场景中，直接堆叠注意力融合或图结构模型并不一定优于经过外部先验约束的临床锚定风险 refinement。

在本地组学充分可得的场景中，AG-MERF local-omics branch 取得 AUC 0.976 ± 0.041，高于 WRF 的 0.959 ± 0.059、GCN-Attention 的 0.885 ± 0.107、JointAE-classifier 的 0.875 ± 0.116、TabNet-SHAP 的 0.866 ± 0.122 和 CrossAMF 的 0.850 ± 0.103（Table 4）。这一结果与本文的场景化框架设计相一致：随着检测信息从临床问卷扩展到外部先验辅助的有限蛋白面板，再到患者自身本地组学，模型能够在统一框架下逐步利用更丰富的风险信息。

**[Figure 7. Reproduction-based comparison with recent depression prediction models.]**  
已有结果：`results/05_literature_comparison_2026-06-07/figures/figure_01_auc_by_setting.png`、`figure_02_metric_heatmap.png`。

**[Table 4. Comparison with reproduced recent depression prediction models.]**  
已有结果：`results/05_literature_comparison_2026-06-07/tables/literature_method_comparison_with_ours.csv`。

| Setting | Best AG-MERF branch | AG-MERF AUC | Strongest reproduced comparator | Comparator AUC |
|---|---|---:|---|---:|
| Clinical questionnaire only | AG-MERF clinical-only | 0.866 ± 0.112 | WRF | 0.804 ± 0.144 |
| Clinical + UKB-guided panel | AG-MERF UKB-limited | 0.901 ± 0.116 | WRF | 0.815 ± 0.178 |
| Clinical + local omics | AG-MERF local-omics | 0.976 ± 0.041 | WRF | 0.959 ± 0.059 |

### Consolidated Interpretation

综上实验结果，AG-MERF 在三类临床检测场景中均表现出稳定的风险分层能力：clinical-only branch 适用于低成本筛查，UKB-limited branch 在检测不足时引入外部蛋白先验，local-omics branch 在本地组学充分可得时取得最优表现（Tables 2-4; Figures 2-7）。

与近期抑郁症预测方法的实验对比进一步显示，该框架能够在不同输入条件下保持一致的建模优势，并为后续临床低成本筛查、有限检测辅助预测和本地多组学风险分层提供统一的实验依据。
