#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Prepare paper-ready ablation tables, figures, and HTML report."""

from __future__ import annotations

import argparse
import html
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


MODEL_GROUP: Dict[str, str] = {
    "M1 Clinical baseline": "Clean questionnaire baseline",
    "M2 Clinical + UKB expert score": "UKB transfer ablation",
    "M3 Clinical student + UKB distillation": "UKB transfer ablation",
    "M4 Clinical + UKB signature score": "UKB transfer ablation",
    "M5 Clinical + UKB signature bank": "UKB transfer ablation",
    "M6 Clinical + UKB top protein panel": "UKB transfer ablation",
    "M7 Clinical + UKB hybrid-selected protein": "UKB transfer ablation",
    "M12 Clinical + UKB prior-penalized protein": "UKB transfer ablation",
    "M13 Clinical + UKB adaptive guidance search": "UKB transfer ablation",
    "M14 Clinical + UKB stacked guidance": "UKB transfer ablation",
    "M15 Clinical + UKB tuned hybrid top20": "UKB transfer ablation",
    "M16 Clinical + UKB local-prior union top20": "UKB transfer ablation",
    "M17 Clinical + UKB LGB-panel ExtraTrees": "Best UKB-guided branch",
    "M8 Clinical + local protein": "Local omics ablation",
    "M9 Clinical + local metabolomics": "Local omics ablation",
    "M10 Clinical + protein + metabolomics": "Local omics ablation",
    "M11 Clinical + UKB + protein + metabolomics": "Multimodal fusion ablation",
}

MODEL_SHORT: Dict[str, str] = {
    "M1 Clinical baseline": "M1 Clinical",
    "M2 Clinical + UKB expert score": "M2 UKB expert score",
    "M3 Clinical student + UKB distillation": "M3 UKB distillation",
    "M4 Clinical + UKB signature score": "M4 UKB signature score",
    "M5 Clinical + UKB signature bank": "M5 UKB signature bank",
    "M6 Clinical + UKB top protein panel": "M6 UKB top panel",
    "M7 Clinical + UKB hybrid-selected protein": "M7 UKB hybrid-selected",
    "M8 Clinical + local protein": "M8 Local protein",
    "M9 Clinical + local metabolomics": "M9 Local metabolomics",
    "M10 Clinical + protein + metabolomics": "M10 Local omics",
    "M11 Clinical + UKB + protein + metabolomics": "M11 UKB + local omics",
    "M12 Clinical + UKB prior-penalized protein": "M12 UKB prior penalty",
    "M13 Clinical + UKB adaptive guidance search": "M13 UKB adaptive search",
    "M14 Clinical + UKB stacked guidance": "M14 UKB stacked",
    "M15 Clinical + UKB tuned hybrid top20": "M15 UKB tuned hybrid",
    "M16 Clinical + UKB local-prior union top20": "M16 UKB union",
    "M17 Clinical + UKB LGB-panel ExtraTrees": "M17 UKB LGB-panel ET",
}

KEY_MODELS: List[str] = [
    "M1 Clinical baseline",
    "M2 Clinical + UKB expert score",
    "M4 Clinical + UKB signature score",
    "M6 Clinical + UKB top protein panel",
    "M15 Clinical + UKB tuned hybrid top20",
    "M16 Clinical + UKB local-prior union top20",
    "M17 Clinical + UKB LGB-panel ExtraTrees",
    "M8 Clinical + local protein",
    "M9 Clinical + local metabolomics",
    "M10 Clinical + protein + metabolomics",
    "M11 Clinical + UKB + protein + metabolomics",
]

UKB_MODELS: List[str] = [
    "M2 Clinical + UKB expert score",
    "M3 Clinical student + UKB distillation",
    "M4 Clinical + UKB signature score",
    "M5 Clinical + UKB signature bank",
    "M6 Clinical + UKB top protein panel",
    "M7 Clinical + UKB hybrid-selected protein",
    "M12 Clinical + UKB prior-penalized protein",
    "M13 Clinical + UKB adaptive guidance search",
    "M14 Clinical + UKB stacked guidance",
    "M15 Clinical + UKB tuned hybrid top20",
    "M16 Clinical + UKB local-prior union top20",
    "M17 Clinical + UKB LGB-panel ExtraTrees",
]

OMICS_MODELS: List[str] = [
    "M1 Clinical baseline",
    "M8 Clinical + local protein",
    "M9 Clinical + local metabolomics",
    "M10 Clinical + protein + metabolomics",
    "M11 Clinical + UKB + protein + metabolomics",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate ablation outputs from final experiment tables.")
    parser.add_argument("--experiment-dir", type=Path, default=Path("results/01_main_experiment"))
    parser.add_argument("--outdir", type=Path, default=Path("results/02_ablation"))
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)
    plt.rcParams.update(
        {
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "Arial", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, path_no_suffix: Path, dpi: int) -> None:
    fig.savefig(path_no_suffix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path_no_suffix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def load_tables(experiment_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tables = experiment_dir / "tables"
    summary = pd.read_csv(tables / "local_cv_performance_summary.csv")
    fold = pd.read_csv(tables / "local_cv_fold_metrics.csv")
    summary["group"] = summary["model"].map(MODEL_GROUP).fillna("Other")
    summary["short_model"] = summary["model"].map(MODEL_SHORT).fillna(summary["model"])
    fold["group"] = fold["model"].map(MODEL_GROUP).fillna("Other")
    fold["short_model"] = fold["model"].map(MODEL_SHORT).fillna(fold["model"])
    return summary, fold


def add_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    baseline = summary.loc[summary["model"] == "M1 Clinical baseline"].iloc[0]
    out = summary.copy()
    for metric in ["auc", "auprc", "balanced_accuracy", "f1", "brier"]:
        direction = -1 if metric == "brier" else 1
        out[f"delta_{metric}_vs_M1"] = direction * (out[f"{metric}_mean"] - baseline[f"{metric}_mean"])
    return out


def make_tables(summary: pd.DataFrame, out_tables: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    summary = add_deltas(summary)
    columns = [
        "model",
        "short_model",
        "group",
        "auc_mean",
        "auc_sd",
        "auprc_mean",
        "balanced_accuracy_mean",
        "f1_mean",
        "sensitivity_mean",
        "specificity_mean",
        "brier_mean",
        "delta_auc_vs_M1",
        "delta_balanced_accuracy_vs_M1",
        "delta_brier_vs_M1",
    ]
    ablation_summary = summary[columns].copy()
    ablation_summary.to_csv(out_tables / "ablation_model_performance.csv", index=False, encoding="utf-8-sig")

    key = ablation_summary[ablation_summary["model"].isin(KEY_MODELS)].copy()
    key["paper_role"] = key["model"].map(
        {
            "M1 Clinical baseline": "Clean questionnaire baseline",
            "M17 Clinical + UKB LGB-panel ExtraTrees": "Best limited-testing UKB-enhanced branch",
            "M10 Clinical + protein + metabolomics": "Best local multimodal branch",
            "M11 Clinical + UKB + protein + metabolomics": "Does UKB further improve local multimodal branch",
        }
    ).fillna(key["group"])
    key.to_csv(out_tables / "key_ablation_contrasts.csv", index=False, encoding="utf-8-sig")

    group_best = (
        ablation_summary.sort_values(["group", "auc_mean", "balanced_accuracy_mean"], ascending=[True, False, False])
        .groupby("group", as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    group_best.to_csv(out_tables / "best_model_by_ablation_group.csv", index=False, encoding="utf-8-sig")
    return ablation_summary, key, group_best


def plot_overview(key: pd.DataFrame, out_figures: Path, dpi: int) -> None:
    plot_df = key.copy()
    plot_df["short_model"] = pd.Categorical(plot_df["short_model"], plot_df["short_model"], ordered=True)
    baseline_auc = float(plot_df.loc[plot_df["model"] == "M1 Clinical baseline", "auc_mean"].iloc[0])
    baseline_bacc = float(plot_df.loc[plot_df["model"] == "M1 Clinical baseline", "balanced_accuracy_mean"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 6.0), sharey=True)
    palette = {
        "Clean questionnaire baseline": "#4C78A8",
        "UKB transfer ablation": "#72B7B2",
        "Best UKB-guided branch": "#6A3D9A",
        "Local omics ablation": "#2F7F4F",
        "Multimodal fusion ablation": "#5C5C5C",
    }
    for ax, metric, baseline, xlabel in [
        (axes[0], "auc_mean", baseline_auc, "AUC"),
        (axes[1], "balanced_accuracy_mean", baseline_bacc, "Balanced accuracy"),
    ]:
        sns.barplot(data=plot_df, y="short_model", x=metric, hue="group", palette=palette, dodge=False, ax=ax)
        ax.axvline(baseline, color="#555555", ls="--", lw=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("")
        ax.legend_.remove()
        for i, value in enumerate(plot_df[metric]):
            ax.text(value + 0.006, i, f"{value:.3f}", va="center", fontsize=8)
        ax.set_xlim(max(0.45, plot_df[metric].min() - 0.06), min(1.03, plot_df[metric].max() + 0.08))
    axes[0].set_title("Discrimination")
    axes[1].set_title("Thresholded class balance")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("Key ablation contrasts for the proposed framework", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, out_figures / "figure_01_key_ablation_overview", dpi)


def plot_delta(summary: pd.DataFrame, out_figures: Path, dpi: int) -> None:
    plot_df = summary[summary["model"] != "M1 Clinical baseline"].copy()
    order = plot_df.sort_values("delta_auc_vs_M1", ascending=True)["short_model"].tolist()
    plot_df["short_model"] = pd.Categorical(plot_df["short_model"], order, ordered=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 8.2), sharey=True)
    for ax, metric, title in [
        (axes[0], "delta_auc_vs_M1", "Delta AUC vs M1"),
        (axes[1], "delta_balanced_accuracy_vs_M1", "Delta balanced accuracy vs M1"),
    ]:
        colors = np.where(plot_df[metric] >= 0, "#B24745", "#3B6EA8")
        ax.barh(plot_df["short_model"], plot_df[metric], color=colors, alpha=0.86)
        ax.axvline(0, color="#333333", lw=1)
        ax.set_xlabel(title)
        ax.set_ylabel("")
        for i, value in enumerate(plot_df[metric]):
            ax.text(value + (0.006 if value >= 0 else -0.006), i, f"{value:+.3f}", va="center", ha="left" if value >= 0 else "right", fontsize=8)
    fig.suptitle("Incremental value of each ablation branch", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out_figures / "figure_02_delta_vs_clean_baseline", dpi)


def plot_ukb(summary: pd.DataFrame, out_figures: Path, dpi: int) -> None:
    plot_df = summary[summary["model"].isin(UKB_MODELS)].sort_values("auc_mean", ascending=True).copy()
    baseline_auc = float(summary.loc[summary["model"] == "M1 Clinical baseline", "auc_mean"].iloc[0])
    fig, ax = plt.subplots(figsize=(11.8, 7.2))
    colors = ["#6A3D9A" if "M17" in m else "#72B7B2" for m in plot_df["model"]]
    ax.barh(plot_df["short_model"], plot_df["auc_mean"], color=colors, alpha=0.9)
    ax.axvline(baseline_auc, color="#555555", ls="--", lw=1, label="M1 baseline")
    for i, row in plot_df.reset_index(drop=True).iterrows():
        ax.text(row["auc_mean"] + 0.006, i, f"{row['auc_mean']:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Mean AUC")
    ax.set_ylabel("")
    ax.set_title("UKB knowledge-transfer ablation")
    ax.set_xlim(max(0.45, plot_df["auc_mean"].min() - 0.05), min(1.0, plot_df["auc_mean"].max() + 0.08))
    ax.legend(frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, out_figures / "figure_03_ukb_transfer_ablation", dpi)


def plot_omics(summary: pd.DataFrame, out_figures: Path, dpi: int) -> None:
    plot_df = summary[summary["model"].isin(OMICS_MODELS)].copy()
    plot_df["short_model"] = pd.Categorical(plot_df["short_model"], [MODEL_SHORT[m] for m in OMICS_MODELS], ordered=True)
    label_map = {
        "auc_mean": "AUC",
        "auprc_mean": "AUPRC",
        "balanced_accuracy_mean": "Balanced accuracy",
        "f1_mean": "F1",
    }
    matrix = (
        plot_df.sort_values("short_model")
        .set_index("short_model")[list(label_map)]
        .rename(columns=label_map)
    )
    fig, ax = plt.subplots(figsize=(9.8, 5.8))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.55,
        vmax=1.0,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "Mean cross-validated performance"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Local omics and multimodal fusion ablation")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    save_figure(fig, out_figures / "figure_04_local_omics_ablation", dpi)


def plot_modality_paths(summary: pd.DataFrame, out_figures: Path, dpi: int) -> None:
    path_rows = []
    paths = {
        "Protein-first path": [
            ("Clinical", "M1 Clinical baseline"),
            ("+ Protein", "M8 Clinical + local protein"),
            ("+ Metabolomics", "M10 Clinical + protein + metabolomics"),
        ],
        "Metabolomics-first path": [
            ("Clinical", "M1 Clinical baseline"),
            ("+ Metabolomics", "M9 Clinical + local metabolomics"),
            ("+ Protein", "M10 Clinical + protein + metabolomics"),
        ],
    }
    lookup = summary.set_index("model")
    for path_name, steps in paths.items():
        for step_index, (step_label, model) in enumerate(steps):
            row = lookup.loc[model]
            path_rows.append(
                {
                    "path": path_name,
                    "step_index": step_index,
                    "step": step_label,
                    "model": model,
                    "AUC": row["auc_mean"],
                    "Balanced accuracy": row["balanced_accuracy_mean"],
                }
            )
    path_df = pd.DataFrame(path_rows)
    path_df.to_csv(out_figures.parent / "tables" / "modality_addition_paths.csv", index=False, encoding="utf-8-sig")
    melted = path_df.melt(
        id_vars=["path", "step_index", "step", "model"],
        value_vars=["AUC", "Balanced accuracy"],
        var_name="metric",
        value_name="value",
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), sharey=True)
    for ax, metric in zip(axes, ["AUC", "Balanced accuracy"]):
        sub = melted[melted["metric"] == metric]
        sns.lineplot(
            data=sub,
            x="step_index",
            y="value",
            hue="path",
            marker="o",
            markersize=8,
            linewidth=2.4,
            ax=ax,
        )
        for _, row in sub.iterrows():
            ax.text(row["step_index"], row["value"] + 0.012, f"{row['value']:.3f}", ha="center", fontsize=8)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Clinical", "Add one omics", "Add both omics"])
        ax.set_xlabel("")
        ax.set_ylabel("Mean cross-validated performance" if ax is axes[0] else "")
        ax.set_title(metric)
        ax.set_ylim(0.54, 1.02)
        ax.legend(frameon=False, loc="lower right")
    fig.suptitle("Defined modality-addition paths", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, out_figures / "figure_05_modality_addition_paths", dpi)


def html_table(df: pd.DataFrame) -> str:
    show = df.copy()
    for col in show.columns:
        if pd.api.types.is_float_dtype(show[col]):
            show[col] = show[col].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    return show.to_html(index=False, escape=True, classes="data-table")


def write_report(summary: pd.DataFrame, key: pd.DataFrame, group_best: pd.DataFrame, outdir: Path) -> None:
    baseline = summary.loc[summary["model"] == "M1 Clinical baseline"].iloc[0]
    best_ukb = summary.loc[summary["model"] == "M17 Clinical + UKB LGB-panel ExtraTrees"].iloc[0]
    best_omics = summary.loc[summary["model"] == "M10 Clinical + protein + metabolomics"].iloc[0]
    report = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>消融实验结果整理</title>
  <style>
    body {{ margin: 0; font-family: "Microsoft YaHei", Arial, sans-serif; color: #202124; line-height: 1.62; }}
    header {{ padding: 32px 42px 26px; background: #f8fafc; border-bottom: 1px solid #dfe3e8; }}
    main {{ max-width: 1200px; margin: 0 auto; padding: 28px 34px 54px; }}
    h1 {{ margin: 0 0 8px; font-size: 30px; }}
    h2 {{ margin: 28px 0 10px; font-size: 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 22px 0; }}
    .stat {{ border: 1px solid #dfe3e8; border-radius: 8px; padding: 14px 16px; background: white; }}
    .stat span {{ display: block; color: #5f6368; font-size: 12px; }}
    .stat strong {{ display: block; margin-top: 6px; font-size: 23px; }}
    .note {{ background: #f1f4f8; border-left: 4px solid #245b8f; padding: 12px 14px; margin: 18px 0; }}
    img {{ width: 100%; border: 1px solid #dfe3e8; border-radius: 8px; margin: 12px 0 24px; }}
    .table-wrap {{ overflow-x: auto; border: 1px solid #dfe3e8; border-radius: 8px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
    th {{ text-align: left; background: #f1f4f8; padding: 8px; border-bottom: 1px solid #dfe3e8; white-space: nowrap; }}
    td {{ padding: 7px 8px; border-bottom: 1px solid #edf0f2; vertical-align: top; }}
    code {{ background: #eef2f6; padding: 2px 5px; border-radius: 4px; }}
    @media (max-width: 880px) {{ .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} main {{ padding: 22px; }} }}
  </style>
</head>
<body>
  <header>
    <h1>消融实验结果整理</h1>
    <p>基于最终清洗问卷基线和场景化多模态框架，整理 UKB 外部知识转移、本地组学、多模态融合三类消融结果。</p>
  </header>
  <main>
    <section class="grid">
      <div class="stat"><span>清洗问卷基线 AUC</span><strong>{baseline['auc_mean']:.3f}</strong></div>
      <div class="stat"><span>最佳 UKB 分支 AUC</span><strong>{best_ukb['auc_mean']:.3f}</strong></div>
      <div class="stat"><span>最佳本地多组学 AUC</span><strong>{best_omics['auc_mean']:.3f}</strong></div>
      <div class="stat"><span>UKB 相对基线 ΔAUC</span><strong>{best_ukb['delta_auc_vs_M1']:+.3f}</strong></div>
    </section>
    <p class="note">论文主线建议：M1 作为严格清洗问卷基线；M17 作为检测数据不足场景下的 UKB 外部知识增强；M10 作为本地组学充分场景下的最佳多模态模型；M11 用于说明在本地组学已充分时，额外 UKB 先验不一定继续提高。</p>

    <h2>Figure 01：关键消融对比</h2>
    <p>用途：展示论文中最重要的分支：清洗问卷基线、UKB增强、本地蛋白、本地代谢组、本地多组学和 UKB+本地多组学。</p>
    <img src="figures/figure_01_key_ablation_overview.png" alt="关键消融对比" />

    <h2>Figure 02：相对基线增益</h2>
    <p>用途：显示每个分支相对 M1 的增量价值。红色为提升，蓝色为下降。</p>
    <img src="figures/figure_02_delta_vs_clean_baseline.png" alt="相对基线增益" />

    <h2>Figure 03：UKB 子模块消融</h2>
    <p>用途：比较 UKB 的不同使用方式，包括专家分数、蒸馏、signature、惩罚机制、搜索/stacking 和最终 LGB-panel ExtraTrees。</p>
    <img src="figures/figure_03_ukb_transfer_ablation.png" alt="UKB消融" />

    <h2>Figure 04：本地组学消融</h2>
    <p>用途：用热图比较本地蛋白、代谢组、蛋白+代谢组以及 UKB+本地组学在多个指标上的表现。这里是离散模型比较，不用折线，避免误读成连续趋势。</p>
    <img src="figures/figure_04_local_omics_ablation.png" alt="本地组学消融" />

    <h2>Figure 05：预定义模态累加路径</h2>
    <p>用途：补充真正有“路径”含义的曲线图。线条只表示预先定义的检测模态累加路径，不表示时间趋势或连续剂量关系。</p>
    <img src="figures/figure_05_modality_addition_paths.png" alt="模态累加路径" />

    <h2>关键消融表</h2>
    <div class="table-wrap">{html_table(key)}</div>

    <h2>各组最佳模型</h2>
    <div class="table-wrap">{html_table(group_best)}</div>

    <h2>输出文件说明</h2>
    <p><code>tables/ablation_model_performance.csv</code> 是完整消融性能表；<code>tables/key_ablation_contrasts.csv</code> 是论文主表候选；<code>tables/best_model_by_ablation_group.csv</code> 是分组最佳模型。</p>
  </main>
</body>
</html>"""
    (outdir / "ablation_report.html").write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    setup_style()
    out_tables = args.outdir / "tables"
    out_figures = args.outdir / "figures"
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)

    summary, fold = load_tables(args.experiment_dir)
    summary = add_deltas(summary)
    ablation_summary, key, group_best = make_tables(summary, out_tables)
    fold.to_csv(out_tables / "ablation_fold_metrics.csv", index=False, encoding="utf-8-sig")
    plot_overview(key, out_figures, args.dpi)
    plot_delta(ablation_summary, out_figures, args.dpi)
    plot_ukb(ablation_summary, out_figures, args.dpi)
    plot_omics(ablation_summary, out_figures, args.dpi)
    plot_modality_paths(ablation_summary, out_figures, args.dpi)
    write_report(ablation_summary, key, group_best, args.outdir)
    print(f"Ablation report written to {args.outdir / 'ablation_report.html'}")


if __name__ == "__main__":
    main()
