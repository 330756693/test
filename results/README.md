# Results Directory

当前 `results` 目录只保留论文主线会用到的结果，按写作顺序整理：

- `00_eda/`: 队列、模态和数据质量描述，用于数据来源与样本特征部分。
- `01_main_experiment/`: AG-MERF 三条最终主支路结果，包含 clinical-only、UKB-limited 和 local-omics。
- `02_ablation/`: 关键消融实验结果，用于说明不同数据可得性场景下的分支选择逻辑。
- `04_paper_framework/`: 方法部分和实验部分初稿，以及框架图草案。
- `05_literature_comparison_2026-06-07/`: 近年抑郁预测方法的本地复现实验，用于对比实验部分。

优先打开：

- `index.html`
- `01_main_experiment/experiment_report.html`
- `02_ablation/ablation_report.html`
- `04_paper_framework/index.html`
- `04_paper_framework/methods_section_draft.html`
- `04_paper_framework/experiments_section_draft.html`
- `05_literature_comparison_2026-06-07/literature_method_comparison_report.html`

已清理早期 UKB 探索、模型路线探索、专项调参和内部工作笔记。若后续需要补充实验，建议新建清晰命名的结果目录，并在确认进入主线后再加入本索引。

为保持目录清爽，逐样本预测表和逐折指标明细未作为最终结果保留；需要复核时可通过 `src` 中对应脚本重新生成。
