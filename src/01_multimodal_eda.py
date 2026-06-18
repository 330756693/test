#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Publication-oriented exploratory data analysis for the depression cohort.

Example:
    conda run -n cancerdetection python src/01_multimodal_eda.py

The script writes high-resolution PNG/PDF figures and CSV tables under
``results/eda`` by default. It is intentionally conservative for the current
small-n, high-p cohort: target-derived PHQ-9 columns are shown in cohort plots
but excluded from unbiased feature screening and PCA.
"""

from __future__ import annotations

import argparse
import math
import re
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, Normalize
from matplotlib import font_manager
from matplotlib.patches import Circle, Ellipse, Patch
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BINARY_LABEL = "有无抑郁（0，否，1，是）"
SEVERITY_LABEL = "程度（0、0-4无抑郁，1、5-9轻度，2、10-14中度，3、15-19中重度，4、≥20重度）"
MDD_LABEL = "有无MDD（0：无，1：有）"
PHQ9_TOTAL = "PHQ-9总分"
AGE_COL = "5、年龄（岁）"
SEX_COL = "4、性别"
SAMPLE_ID = "序号"

MODALITY_BOUNDARIES = OrderedDict(
    [
        ("clinical", ("序号", "外向性")),
        ("inflammation", ("IL8", "TNF")),
        ("proteomics", ("A0A075B6H7", "Q9Y6Z7")),
        ("metabolomics", ("C1", None)),
    ]
)

MODALITY_LABELS = {
    "clinical": "Clinical questionnaires",
    "inflammation": "Inflammatory factors",
    "proteomics": "Proteomics",
    "metabolomics": "Metabolomics",
}

MODALITY_SHORT = {
    "clinical": "Clinical",
    "inflammation": "Inflamm.",
    "proteomics": "Protein",
    "metabolomics": "Metabolite",
}

MODALITY_COLORS = {
    "clinical": "#3B6EA8",
    "inflammation": "#D55E00",
    "proteomics": "#009E73",
    "metabolomics": "#7E57C2",
}

BINARY_NAMES = {0: "Control", 1: "Depression"}
SEVERITY_NAMES = {
    0: "None",
    1: "Mild",
    2: "Moderate",
    3: "Moderately severe",
    4: "Severe",
}
SEVERITY_COLORS = {
    0: "#5B8FD9",
    1: "#9CCB86",
    2: "#F2C14E",
    3: "#E67E5F",
    4: "#B24745",
}
BINARY_COLORS = {"Control": "#4C78A8", "Depression": "#D55E00"}


@dataclass(frozen=True)
class OutputDirs:
    root: Path
    figures: Path
    tables: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create publication-style EDA figures and tables for the depression cohort."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/depression_data4_sheet1.csv"),
        help="Local hospital multimodal CSV.",
    )
    parser.add_argument(
        "--ukb-protein",
        type=Path,
        default=Path("data/UKB_Protein.csv"),
        help="Optional UKB protein CSV for overlap QC. Use an empty string to skip.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=Path("results/eda"),
        help="Output directory for figures and tables.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Raster figure resolution.",
    )
    parser.add_argument(
        "--top-heatmap-features",
        type=int,
        default=42,
        help="Number of candidate features in the integrated heatmap.",
    )
    return parser.parse_args()


def setup_style() -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    preferred_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Arial Unicode MS",
        "SimSun",
        "DejaVu Sans",
        "Arial",
    ]
    primary_font = next((font for font in preferred_fonts if font in available_fonts), "DejaVu Sans")
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.08)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [primary_font, "DejaVu Sans", "Arial"],
            "axes.unicode_minus": False,
            "axes.edgecolor": "#303030",
            "axes.linewidth": 0.8,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_output_dirs(outdir: Path) -> OutputDirs:
    figures = outdir / "figures"
    tables = outdir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    return OutputDirs(root=outdir, figures=figures, tables=tables)


def read_csv_auto(path: Path) -> pd.DataFrame:
    encodings = ("utf-8-sig", "utf-8", "gb18030", "gbk")
    last_error: Optional[Exception] = None
    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise UnicodeDecodeError(
        "unknown",
        b"",
        0,
        1,
        f"Unable to decode {path}; tried {encodings}. Last error: {last_error}",
    )


def infer_modalities(df: pd.DataFrame) -> "OrderedDict[str, List[str]]":
    columns = list(df.columns)
    modalities: "OrderedDict[str, List[str]]" = OrderedDict()
    for name, (start_col, end_col) in MODALITY_BOUNDARIES.items():
        if start_col not in columns:
            raise KeyError(f"Required boundary column not found: {start_col}")
        start_idx = columns.index(start_col)
        end_idx = columns.index(end_col) if end_col else len(columns) - 1
        if end_idx < start_idx:
            raise ValueError(f"Invalid boundary for {name}: {start_col} to {end_col}")
        modalities[name] = columns[start_idx : end_idx + 1]
    return modalities


def is_target_derived_column(column: str) -> bool:
    exact = {BINARY_LABEL, SEVERITY_LABEL, MDD_LABEL, PHQ9_TOTAL}
    if column in exact:
        return True
    # PHQ-9 item columns in this sheet use the 35、 prefix; including them in
    # candidate screens would rediscover the label definition rather than biology.
    return column.startswith("35、")


def feature_columns(columns: Sequence[str], *, exclude_target_derived: bool = True) -> List[str]:
    excluded = {SAMPLE_ID, BINARY_LABEL, SEVERITY_LABEL}
    if exclude_target_derived:
        return [
            c
            for c in columns
            if c not in excluded and not is_target_derived_column(c)
        ]
    return [c for c in columns if c not in excluded]


def to_numeric_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=df.index)
    return df.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")


def filter_numeric_matrix(
    matrix: pd.DataFrame,
    *,
    min_nonmissing_fraction: float = 0.6,
    min_unique: int = 2,
) -> pd.DataFrame:
    if matrix.empty:
        return matrix
    min_nonmissing = max(3, int(math.ceil(min_nonmissing_fraction * len(matrix))))
    keep = matrix.notna().sum(axis=0) >= min_nonmissing
    matrix = matrix.loc[:, keep]
    if matrix.empty:
        return matrix
    unique_counts = matrix.nunique(dropna=True)
    return matrix.loc[:, unique_counts >= min_unique]


def finite_series(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    return values


def bh_fdr(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    q = np.full_like(p, np.nan, dtype=float)
    valid = np.isfinite(p)
    if valid.sum() == 0:
        return q
    valid_idx = np.where(valid)[0]
    ordered = valid_idx[np.argsort(p[valid])]
    ranked = p[ordered] * len(ordered) / np.arange(1, len(ordered) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q[ordered] = np.clip(ranked, 0, 1)
    return q


def cliff_delta_from_u(u_stat: float, n_case: int, n_control: int) -> float:
    if n_case == 0 or n_control == 0:
        return np.nan
    return (2 * u_stat / (n_case * n_control)) - 1


def compact_name(name: str, max_len: int = 28) -> str:
    text = str(name)
    return text if len(text) <= max_len else text[: max_len - 1] + "…"


def panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        fontsize=12,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_figure(fig: plt.Figure, outpath_no_suffix: Path, dpi: int) -> None:
    fig.savefig(outpath_no_suffix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(outpath_no_suffix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def sample_sort_order(df: pd.DataFrame) -> np.ndarray:
    binary = finite_series(df[BINARY_LABEL]) if BINARY_LABEL in df else pd.Series(0, index=df.index)
    severity = finite_series(df[SEVERITY_LABEL]) if SEVERITY_LABEL in df else pd.Series(0, index=df.index)
    phq9 = finite_series(df[PHQ9_TOTAL]) if PHQ9_TOTAL in df else pd.Series(0, index=df.index)
    order_frame = pd.DataFrame(
        {
            "binary": binary.fillna(-1),
            "severity": severity.fillna(-1),
            "phq9": phq9.fillna(-1),
        },
        index=df.index,
    )
    return order_frame.sort_values(["binary", "severity", "phq9"]).index.to_numpy()


def modality_feature_map(modalities: Mapping[str, Sequence[str]]) -> "OrderedDict[str, List[str]]":
    return OrderedDict(
        (name, feature_columns(cols, exclude_target_derived=True))
        for name, cols in modalities.items()
    )


def write_qc_tables(
    df: pd.DataFrame,
    modalities: Mapping[str, Sequence[str]],
    dirs: OutputDirs,
) -> None:
    rows = []
    for name, cols in modalities.items():
        features = feature_columns(cols, exclude_target_derived=True)
        numeric = filter_numeric_matrix(to_numeric_frame(df, features))
        rows.append(
            {
                "modality": name,
                "modality_label": MODALITY_LABELS[name],
                "columns_in_raw_block": len(cols),
                "features_after_target_exclusion": len(features),
                "numeric_features_retained": numeric.shape[1],
                "mean_feature_missing_fraction": float(df.loc[:, features].isna().mean().mean())
                if features
                else np.nan,
                "median_feature_missing_fraction": float(df.loc[:, features].isna().mean().median())
                if features
                else np.nan,
                "mean_sample_missing_fraction": float(df.loc[:, features].isna().mean(axis=1).mean())
                if features
                else np.nan,
            }
        )
    pd.DataFrame(rows).to_csv(dirs.tables / "modality_qc_summary.csv", index=False, encoding="utf-8-sig")

    cohort_rows = [
        {"metric": "n_samples", "value": len(df)},
        {"metric": "n_columns", "value": df.shape[1]},
    ]
    if BINARY_LABEL in df:
        counts = finite_series(df[BINARY_LABEL]).value_counts(dropna=False).sort_index()
        for value, count in counts.items():
            cohort_rows.append({"metric": f"binary_label_{value}", "value": int(count)})
    if SEVERITY_LABEL in df:
        counts = finite_series(df[SEVERITY_LABEL]).value_counts(dropna=False).sort_index()
        for value, count in counts.items():
            cohort_rows.append({"metric": f"severity_label_{value}", "value": int(count)})
    pd.DataFrame(cohort_rows).to_csv(dirs.tables / "cohort_summary.csv", index=False, encoding="utf-8-sig")


def run_binary_tests(
    df: pd.DataFrame,
    features_by_modality: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    if BINARY_LABEL not in df:
        return pd.DataFrame()
    y = finite_series(df[BINARY_LABEL])
    rows = []
    for modality, columns in features_by_modality.items():
        matrix = to_numeric_frame(df, columns)
        for feature in matrix.columns:
            x = matrix[feature]
            mask = x.notna() & y.notna()
            x0 = x[mask & (y == 0)].to_numpy(dtype=float)
            x1 = x[mask & (y == 1)].to_numpy(dtype=float)
            if len(x0) < 4 or len(x1) < 4:
                continue
            if np.nanstd(np.concatenate([x0, x1])) == 0:
                continue
            try:
                test = stats.mannwhitneyu(x1, x0, alternative="two-sided")
                p_value = float(test.pvalue)
                effect = cliff_delta_from_u(float(test.statistic), len(x1), len(x0))
            except ValueError:
                continue
            rows.append(
                {
                    "feature": feature,
                    "modality": modality,
                    "n_control": len(x0),
                    "n_depression": len(x1),
                    "median_control": float(np.nanmedian(x0)),
                    "median_depression": float(np.nanmedian(x1)),
                    "median_difference_depression_minus_control": float(
                        np.nanmedian(x1) - np.nanmedian(x0)
                    ),
                    "cliffs_delta": effect,
                    "p_value": p_value,
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_global"] = bh_fdr(result["p_value"])
    result["q_within_modality"] = np.nan
    for modality in result["modality"].unique():
        mask = result["modality"] == modality
        result.loc[mask, "q_within_modality"] = bh_fdr(result.loc[mask, "p_value"])
    return result.sort_values(["q_global", "p_value", "feature"]).reset_index(drop=True)


def run_severity_tests(
    df: pd.DataFrame,
    features_by_modality: Mapping[str, Sequence[str]],
) -> pd.DataFrame:
    if SEVERITY_LABEL not in df:
        return pd.DataFrame()
    severity = finite_series(df[SEVERITY_LABEL])
    rows = []
    for modality, columns in features_by_modality.items():
        matrix = to_numeric_frame(df, columns)
        for feature in matrix.columns:
            x = matrix[feature]
            mask = x.notna() & severity.notna()
            if mask.sum() < 8 or x[mask].nunique(dropna=True) < 2:
                continue
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    rho, p_value = stats.spearmanr(x[mask], severity[mask])
            except ValueError:
                continue
            if not np.isfinite(rho) or not np.isfinite(p_value):
                continue
            rows.append(
                {
                    "feature": feature,
                    "modality": modality,
                    "n": int(mask.sum()),
                    "spearman_rho": float(rho),
                    "p_value": float(p_value),
                }
            )
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result["q_global"] = bh_fdr(result["p_value"])
    result["q_within_modality"] = np.nan
    for modality in result["modality"].unique():
        mask = result["modality"] == modality
        result.loc[mask, "q_within_modality"] = bh_fdr(result.loc[mask, "p_value"])
    return result.sort_values(["q_global", "p_value", "feature"]).reset_index(drop=True)


def plot_cohort_overview(df: pd.DataFrame, dirs: OutputDirs, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))

    ax = axes[0, 0]
    binary = finite_series(df[BINARY_LABEL])
    counts = binary.value_counts().reindex([0, 1]).fillna(0).astype(int)
    plot_df = pd.DataFrame(
        {
            "group": [BINARY_NAMES[i] for i in counts.index],
            "n": counts.values,
            "color": [BINARY_COLORS[BINARY_NAMES[i]] for i in counts.index],
        }
    )
    sns.barplot(
        data=plot_df,
        x="group",
        y="n",
        hue="group",
        ax=ax,
        palette=BINARY_COLORS,
        dodge=False,
        legend=False,
    )
    total = counts.sum()
    for idx, row in plot_df.iterrows():
        pct = 100 * row["n"] / total if total else 0
        ax.text(idx, row["n"] + max(total * 0.02, 0.5), f"{row['n']}\n({pct:.1f}%)", ha="center")
    ax.set_xlabel("")
    ax.set_ylabel("Participants")
    ax.set_title("Binary depression label")
    sns.despine(ax=ax)
    panel_label(ax, "A")

    ax = axes[0, 1]
    severity = finite_series(df[SEVERITY_LABEL])
    severity_counts = severity.value_counts().reindex([0, 1, 2, 3, 4]).fillna(0).astype(int)
    severity_plot = pd.DataFrame(
        {
            "severity": [SEVERITY_NAMES[i] for i in severity_counts.index],
            "n": severity_counts.values,
            "grade": severity_counts.index,
        }
    )
    sns.barplot(
        data=severity_plot,
        x="severity",
        y="n",
        hue="severity",
        ax=ax,
        palette=dict(zip(severity_plot["severity"], [SEVERITY_COLORS[i] for i in severity_plot["grade"]])),
        dodge=False,
        legend=False,
    )
    for idx, row in severity_plot.iterrows():
        ax.text(idx, row["n"] + max(total * 0.015, 0.4), str(row["n"]), ha="center")
    ax.set_xlabel("")
    ax.set_ylabel("Participants")
    ax.set_title("PHQ-9 severity categories")
    ax.tick_params(axis="x", rotation=28)
    sns.despine(ax=ax)
    panel_label(ax, "B")

    ax = axes[1, 0]
    if PHQ9_TOTAL in df:
        phq = finite_series(df[PHQ9_TOTAL])
        phq_df = pd.DataFrame(
            {
                "severity": severity.map(SEVERITY_NAMES),
                "grade": severity,
                "PHQ-9": phq,
            }
        ).dropna()
        order = [SEVERITY_NAMES[i] for i in [0, 1, 2, 3, 4]]
        sns.boxplot(
            data=phq_df,
            x="severity",
            y="PHQ-9",
            hue="severity",
            order=order,
            ax=ax,
            palette=dict(zip(order, [SEVERITY_COLORS[i] for i in [0, 1, 2, 3, 4]])),
            width=0.58,
            fliersize=0,
            dodge=False,
            legend=False,
        )
        sns.stripplot(
            data=phq_df,
            x="severity",
            y="PHQ-9",
            order=order,
            ax=ax,
            color="#222222",
            size=4.2,
            jitter=0.16,
            alpha=0.72,
        )
        ax.set_xlabel("")
        ax.set_ylabel("PHQ-9 total score")
        ax.tick_params(axis="x", rotation=28)
    else:
        ax.text(0.5, 0.5, "PHQ-9 total column not found", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title("Score distribution by severity")
    sns.despine(ax=ax)
    panel_label(ax, "C")

    ax = axes[1, 1]
    if AGE_COL in df:
        age = finite_series(df[AGE_COL])
        age_df = pd.DataFrame(
            {
                "diagnosis": binary.map(BINARY_NAMES),
                "age": age,
            }
        ).dropna()
        order = ["Control", "Depression"]
        sns.violinplot(
            data=age_df,
            x="diagnosis",
            y="age",
            hue="diagnosis",
            order=order,
            ax=ax,
            palette=BINARY_COLORS,
            inner=None,
            cut=0,
            linewidth=0,
            alpha=0.35,
            dodge=False,
            legend=False,
        )
        sns.boxplot(
            data=age_df,
            x="diagnosis",
            y="age",
            order=order,
            ax=ax,
            width=0.28,
            showcaps=True,
            boxprops={"facecolor": "white", "edgecolor": "#333333"},
            medianprops={"color": "#333333", "linewidth": 1.4},
            whiskerprops={"color": "#333333"},
            showfliers=False,
        )
        sns.stripplot(
            data=age_df,
            x="diagnosis",
            y="age",
            order=order,
            ax=ax,
            color="#222222",
            size=4,
            jitter=0.15,
            alpha=0.62,
        )
        ax.set_xlabel("")
        ax.set_ylabel("Age, years")
    else:
        ax.text(0.5, 0.5, "Age column not found", ha="center", va="center")
        ax.set_axis_off()
    ax.set_title("Age distribution")
    sns.despine(ax=ax)
    panel_label(ax, "D")

    fig.suptitle("Cohort composition and clinical phenotype", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_01_cohort_overview", dpi)


def plot_missingness_qc(
    df: pd.DataFrame,
    modalities: Mapping[str, Sequence[str]],
    dirs: OutputDirs,
    dpi: int,
) -> None:
    feature_map = modality_feature_map(modalities)
    rows = []
    numeric_rows = []
    sample_missing = pd.DataFrame(index=df.index)
    for modality, columns in feature_map.items():
        raw_block = df.loc[:, columns] if columns else pd.DataFrame(index=df.index)
        for col, missing_fraction in raw_block.isna().mean().items():
            rows.append(
                {
                    "modality": modality,
                    "feature": col,
                    "missing_fraction": float(missing_fraction),
                }
            )
        sample_missing[MODALITY_SHORT[modality]] = raw_block.isna().mean(axis=1)
        numeric = filter_numeric_matrix(to_numeric_frame(df, columns))
        numeric_rows.append(
            {
                "modality": modality,
                "features_after_target_exclusion": len(columns),
                "numeric_features_retained": numeric.shape[1],
            }
        )

    missing_df = pd.DataFrame(rows)
    numeric_df = pd.DataFrame(numeric_rows)

    fig = plt.figure(figsize=(13, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.15])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    count_df = pd.DataFrame(
        {
            "modality": list(feature_map.keys()),
            "n_features": [len(v) for v in feature_map.values()],
        }
    )
    sns.barplot(
        data=count_df,
        y="modality",
        x="n_features",
        hue="modality",
        ax=ax_a,
        palette=MODALITY_COLORS,
        dodge=False,
        legend=False,
    )
    ax_a.set_yticks(range(len(count_df)))
    ax_a.set_yticklabels([MODALITY_LABELS[m] for m in count_df["modality"]])
    for idx, row in count_df.iterrows():
        ax_a.text(row["n_features"], idx, f" {row['n_features']}", va="center")
    ax_a.set_xlabel("Features after target exclusion")
    ax_a.set_ylabel("")
    ax_a.set_title("Feature space by modality")
    sns.despine(ax=ax_a)
    panel_label(ax_a, "A")

    sns.boxplot(
        data=missing_df,
        x="modality",
        y="missing_fraction",
        hue="modality",
        ax=ax_b,
        palette=MODALITY_COLORS,
        width=0.58,
        showfliers=False,
        dodge=False,
        legend=False,
    )
    sns.stripplot(
        data=missing_df.sample(min(len(missing_df), 1200), random_state=13),
        x="modality",
        y="missing_fraction",
        ax=ax_b,
        color="#222222",
        alpha=0.16,
        size=1.6,
        jitter=0.22,
    )
    ax_b.set_xticks(range(len(feature_map)))
    ax_b.set_xticklabels([MODALITY_SHORT[m] for m in feature_map.keys()], rotation=20)
    ax_b.set_xlabel("")
    ax_b.set_ylabel("Feature-level missing fraction")
    ax_b.set_ylim(-0.02, 1.02)
    ax_b.set_title("Missingness distribution")
    sns.despine(ax=ax_b)
    panel_label(ax_b, "B")

    order = sample_sort_order(df)
    heat = sample_missing.loc[order].to_numpy()
    sns.heatmap(
        heat,
        ax=ax_c,
        cmap="rocket_r",
        vmin=0,
        vmax=max(0.3, float(np.nanmax(heat)) if np.isfinite(heat).any() else 1),
        cbar_kws={"label": "Missing fraction"},
        xticklabels=sample_missing.columns,
        yticklabels=False,
    )
    ax_c.set_xlabel("")
    ax_c.set_ylabel("Participants sorted by label/severity")
    ax_c.set_title("Participant-level missingness burden")
    panel_label(ax_c, "C")

    numeric_long = numeric_df.melt(
        id_vars="modality",
        value_vars=["features_after_target_exclusion", "numeric_features_retained"],
        var_name="metric",
        value_name="n_features",
    )
    metric_names = {
        "features_after_target_exclusion": "Raw retained",
        "numeric_features_retained": "Numeric usable",
    }
    numeric_long["metric"] = numeric_long["metric"].map(metric_names)
    sns.barplot(
        data=numeric_long,
        x="modality",
        y="n_features",
        hue="metric",
        ax=ax_d,
        palette=["#BDBDBD", "#3A3A3A"],
    )
    ax_d.set_xticks(range(len(feature_map)))
    ax_d.set_xticklabels([MODALITY_SHORT[m] for m in feature_map.keys()], rotation=20)
    ax_d.set_xlabel("")
    ax_d.set_ylabel("Feature count")
    ax_d.set_title("Numeric features available for modeling")
    ax_d.legend(frameon=False, loc="upper right")
    sns.despine(ax=ax_d)
    panel_label(ax_d, "D")

    fig.suptitle("Data completeness and analyzable feature space", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_02_missingness_qc", dpi)


def zscore_by_feature(matrix: pd.DataFrame) -> pd.DataFrame:
    imputer = SimpleImputer(strategy="median")
    values = imputer.fit_transform(matrix)
    z = StandardScaler().fit_transform(values)
    z = np.clip(z, -3, 3)
    return pd.DataFrame(z, index=matrix.index, columns=matrix.columns)


def plot_inflammation_landscape(
    df: pd.DataFrame,
    modalities: Mapping[str, Sequence[str]],
    severity_stats: pd.DataFrame,
    dirs: OutputDirs,
    dpi: int,
) -> None:
    columns = feature_columns(modalities["inflammation"], exclude_target_derived=True)
    matrix = filter_numeric_matrix(to_numeric_frame(df, columns), min_nonmissing_fraction=0.45)
    if matrix.shape[1] < 2:
        return

    variance = matrix.var(axis=0, skipna=True).sort_values(ascending=False)
    selected = variance.head(min(60, len(variance))).index.tolist()
    z = zscore_by_feature(matrix.loc[:, selected])
    order = sample_sort_order(df)
    z = z.loc[order]

    fig = plt.figure(figsize=(14, 8.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.95], wspace=0.28)
    ax_heat = fig.add_subplot(gs[0, 0])
    ax_dot = fig.add_subplot(gs[0, 1])

    sns.heatmap(
        z.T,
        ax=ax_heat,
        cmap="vlag",
        center=0,
        vmin=-2.8,
        vmax=2.8,
        xticklabels=False,
        yticklabels=True,
        cbar_kws={"label": "Z-score"},
    )
    ax_heat.tick_params(axis="y", labelsize=6.5)
    ax_heat.set_xlabel("Participants sorted by label/severity")
    ax_heat.set_ylabel("Inflammatory factors")
    ax_heat.set_title("Inflammatory factor abundance landscape")
    panel_label(ax_heat, "A")

    infl_stats = severity_stats.query("modality == 'inflammation'").copy()
    if infl_stats.empty:
        ax_dot.text(0.5, 0.5, "No valid severity associations", ha="center", va="center")
        ax_dot.set_axis_off()
    else:
        infl_stats["neglog10_q"] = -np.log10(np.clip(infl_stats["q_within_modality"], 1e-12, 1.0))
        top = infl_stats.sort_values(["q_within_modality", "p_value"]).head(22)
        top = top.iloc[::-1]
        colors = np.where(top["spearman_rho"] >= 0, "#B24745", "#3B6EA8")
        sizes = 30 + 28 * top["neglog10_q"].clip(0, 6)
        ax_dot.scatter(top["spearman_rho"], top["feature"], s=sizes, c=colors, alpha=0.82)
        ax_dot.axvline(0, color="#555555", lw=0.8, ls="--")
        ax_dot.set_xlabel("Spearman rho with severity")
        ax_dot.set_ylabel("")
        ax_dot.set_title("Top inflammation-severity associations")
        ax_dot.grid(axis="y", visible=False)
        sns.despine(ax=ax_dot, left=True)
    panel_label(ax_dot, "B")

    fig.suptitle("Inflammatory signature structure", y=1.02, fontsize=14, fontweight="bold")
    save_figure(fig, dirs.figures / "figure_03_inflammation_landscape", dpi)


def add_confidence_ellipse(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    *,
    edgecolor: str,
    label: Optional[str] = None,
) -> None:
    if len(x) < 3 or len(y) < 3:
        return
    cov = np.cov(x, y)
    if not np.all(np.isfinite(cov)):
        return
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    if np.any(vals <= 0):
        return
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))
    # A 68% bivariate normal contour is more legible for this small-n cohort
    # and avoids implying overprecise group boundaries.
    width, height = 2 * np.sqrt(vals * 2.279)
    ellipse = Ellipse(
        (np.mean(x), np.mean(y)),
        width=width,
        height=height,
        angle=angle,
        facecolor="none",
        edgecolor=edgecolor,
        linewidth=1.2,
        alpha=0.85,
        label=label,
    )
    ax.add_patch(ellipse)


def pca_scores(matrix: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=2, random_state=13)),
        ]
    )
    scores = pipe.fit_transform(matrix)
    pca = pipe.named_steps["pca"]
    return scores, pca.explained_variance_ratio_


def plot_pca_by_modality(
    df: pd.DataFrame,
    modalities: Mapping[str, Sequence[str]],
    dirs: OutputDirs,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))
    axes = axes.ravel()
    binary = finite_series(df[BINARY_LABEL]).map(BINARY_NAMES)
    severity = finite_series(df[SEVERITY_LABEL]).map(SEVERITY_NAMES)
    markers = {
        "None": "o",
        "Mild": "s",
        "Moderate": "^",
        "Moderately severe": "D",
        "Severe": "P",
    }

    for idx, (modality, raw_columns) in enumerate(modalities.items()):
        ax = axes[idx]
        columns = feature_columns(raw_columns, exclude_target_derived=True)
        matrix = filter_numeric_matrix(to_numeric_frame(df, columns), min_nonmissing_fraction=0.6)
        if matrix.shape[1] < 2:
            ax.text(0.5, 0.5, "Too few numeric features", ha="center", va="center")
            ax.set_axis_off()
            continue
        scores, variance = pca_scores(matrix)
        plot_df = pd.DataFrame(
            {
                "PC1": scores[:, 0],
                "PC2": scores[:, 1],
                "diagnosis": binary,
                "severity": severity,
            }
        )
        sns.scatterplot(
            data=plot_df,
            x="PC1",
            y="PC2",
            hue="diagnosis",
            style="severity",
            markers=markers,
            palette=BINARY_COLORS,
            s=58,
            linewidth=0.25,
            edgecolor="#1F1F1F",
            ax=ax,
            legend=idx == 0,
        )
        for diagnosis, color in BINARY_COLORS.items():
            mask = plot_df["diagnosis"] == diagnosis
            add_confidence_ellipse(
                ax,
                plot_df.loc[mask, "PC1"].to_numpy(),
                plot_df.loc[mask, "PC2"].to_numpy(),
                edgecolor=color,
            )
        ax.set_xlabel(f"PC1 ({variance[0] * 100:.1f}%)")
        ax.set_ylabel(f"PC2 ({variance[1] * 100:.1f}%)")
        ax.set_title(MODALITY_LABELS[modality])
        sns.despine(ax=ax)
        panel_label(ax, chr(ord("A") + idx))
        if idx == 0:
            ax.legend(frameon=False, bbox_to_anchor=(1.03, 1.02), loc="upper left")
        else:
            legend = ax.get_legend()
            if legend:
                legend.remove()

    fig.suptitle("Low-dimensional structure across clinical and omics blocks", y=1.01, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_04_modality_pca", dpi)


def plot_univariate_screens(
    binary_stats: pd.DataFrame,
    severity_stats: pd.DataFrame,
    dirs: OutputDirs,
    dpi: int,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7), sharey=True)

    configs = [
        (
            axes[0],
            binary_stats,
            "cliffs_delta",
            "Binary label screen",
            "Cliff's delta\n(Depression - Control)",
        ),
        (
            axes[1],
            severity_stats,
            "spearman_rho",
            "Severity trend screen",
            "Spearman rho with severity",
        ),
    ]

    for idx, (ax, stats_df, effect_col, title, xlabel) in enumerate(configs):
        if stats_df.empty:
            ax.text(0.5, 0.5, "No valid tests", ha="center", va="center")
            ax.set_axis_off()
            continue
        plot_df = stats_df.copy()
        plot_df["neglog10_q"] = -np.log10(np.clip(plot_df["q_global"], 1e-12, 1.0))
        for modality, sub in plot_df.groupby("modality", sort=False):
            ax.scatter(
                sub[effect_col],
                sub["neglog10_q"],
                s=17,
                alpha=0.66,
                c=MODALITY_COLORS.get(modality, "#777777"),
                label=MODALITY_SHORT.get(modality, modality),
                linewidths=0,
            )
        ax.axvline(0, color="#404040", lw=0.9, ls="--")
        ax.axhline(-np.log10(0.05), color="#B24745", lw=1.0, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.set_ylabel("-log10 global FDR q-value" if idx == 0 else "")
        ax.grid(axis="x", visible=False)
        annotation_pool = plot_df.query("modality != 'clinical'").copy()
        if annotation_pool.empty:
            annotation_pool = plot_df
        top = annotation_pool.sort_values(["q_global", "p_value"]).head(6)
        for rank, (_, row) in enumerate(top.iterrows()):
            if row["neglog10_q"] < 0.4:
                continue
            x_offset = 5 if row[effect_col] >= 0 else -5
            y_offset = 5 + 4 * (rank % 3)
            ax.annotate(
                compact_name(row["feature"], 18),
                xy=(row[effect_col], row["neglog10_q"]),
                xytext=(x_offset, y_offset),
                textcoords="offset points",
                fontsize=6.6,
                ha="left" if row[effect_col] >= 0 else "right",
                va="bottom",
                arrowprops={"arrowstyle": "-", "lw": 0.35, "color": "#555555"},
                bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none", "alpha": 0.7},
            )
        sns.despine(ax=ax)
        panel_label(ax, chr(ord("A") + idx))

    handles = [Patch(facecolor=MODALITY_COLORS[m], label=MODALITY_SHORT[m]) for m in MODALITY_COLORS]
    axes[1].legend(handles=handles, frameon=False, bbox_to_anchor=(1.04, 1.0), loc="upper left")
    fig.suptitle("Univariate candidate feature discovery", y=1.04, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_05_univariate_candidate_screens", dpi)


def select_top_candidates(
    binary_stats: pd.DataFrame,
    severity_stats: pd.DataFrame,
    max_features: int,
) -> pd.DataFrame:
    pieces = []
    if not binary_stats.empty:
        b = binary_stats.query("modality != 'clinical'").copy()
        b["screen"] = "binary"
        b["effect"] = b["cliffs_delta"]
        pieces.append(
            b[
                [
                    "feature",
                    "modality",
                    "screen",
                    "effect",
                    "p_value",
                    "q_global",
                    "q_within_modality",
                ]
            ]
        )
    if not severity_stats.empty:
        s = severity_stats.query("modality != 'clinical'").copy()
        s["screen"] = "severity"
        s["effect"] = s["spearman_rho"]
        pieces.append(
            s[
                [
                    "feature",
                    "modality",
                    "screen",
                    "effect",
                    "p_value",
                    "q_global",
                    "q_within_modality",
                ]
            ]
        )
    if not pieces:
        return pd.DataFrame()
    candidates = pd.concat(pieces, ignore_index=True)
    candidates["abs_effect"] = candidates["effect"].abs()
    candidates = candidates.sort_values(
        ["q_global", "q_within_modality", "p_value", "abs_effect"],
        ascending=[True, True, True, False],
    )
    return candidates.drop_duplicates("feature").head(max_features).reset_index(drop=True)


def plot_candidate_heatmap(
    df: pd.DataFrame,
    candidates: pd.DataFrame,
    modalities: Mapping[str, Sequence[str]],
    dirs: OutputDirs,
    dpi: int,
) -> None:
    if candidates.empty:
        return
    features = [f for f in candidates["feature"] if f in df.columns]
    matrix = filter_numeric_matrix(to_numeric_frame(df, features), min_nonmissing_fraction=0.45)
    if matrix.empty:
        return
    order = sample_sort_order(df)
    z = zscore_by_feature(matrix).loc[order]
    row_order = candidates[candidates["feature"].isin(z.columns)]["feature"].tolist()
    z = z.loc[:, row_order]

    severity = finite_series(df.loc[order, SEVERITY_LABEL]).fillna(-1).astype(int)
    severity_values = [0, 1, 2, 3, 4]
    color_list = [SEVERITY_COLORS[i] for i in severity_values]
    severity_to_idx = {value: idx for idx, value in enumerate(severity_values)}
    severity_idx = severity.map(severity_to_idx).fillna(0).to_numpy()[None, :]

    fig = plt.figure(figsize=(14, max(7.5, 0.18 * z.shape[1] + 3)))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.045, 1], hspace=0.08)
    ax_anno = fig.add_subplot(gs[0, 0])
    ax_heat = fig.add_subplot(gs[1, 0])

    ax_anno.imshow(severity_idx, aspect="auto", cmap=ListedColormap(color_list), vmin=0, vmax=4)
    ax_anno.set_xticks([])
    ax_anno.set_yticks([])
    ax_anno.set_ylabel("Severity", rotation=0, labelpad=34, va="center", fontsize=9)
    for spine in ax_anno.spines.values():
        spine.set_visible(False)

    sns.heatmap(
        z.T,
        ax=ax_heat,
        cmap="vlag",
        center=0,
        vmin=-2.8,
        vmax=2.8,
        xticklabels=False,
        yticklabels=[compact_name(x, 24) for x in z.columns],
        cbar_kws={"label": "Z-score"},
    )
    ax_heat.tick_params(axis="y", labelsize=7.2)
    ax_heat.set_xlabel("Participants sorted by depression label and severity")
    ax_heat.set_ylabel("Candidate features")
    ax_heat.set_title("")

    handles = [
        Patch(facecolor=SEVERITY_COLORS[i], edgecolor="none", label=SEVERITY_NAMES[i])
        for i in severity_values
    ]
    fig.legend(
        handles=handles,
        title="Severity",
        frameon=False,
        ncol=5,
        bbox_to_anchor=(0.5, 0.93),
        loc="upper center",
    )
    fig.suptitle("Integrated candidate feature heatmap", y=0.98, fontsize=14, fontweight="bold")
    fig.subplots_adjust(right=0.84, top=0.86, hspace=0.08)
    save_figure(fig, dirs.figures / "figure_06_integrated_candidate_heatmap", dpi)


def plot_external_protein_overlap(
    local_df: pd.DataFrame,
    modalities: Mapping[str, Sequence[str]],
    ukb_path: Optional[Path],
    dirs: OutputDirs,
    dpi: int,
) -> None:
    if not ukb_path or not ukb_path.exists():
        return
    ukb = read_csv_auto(ukb_path)
    local_proteins = set(feature_columns(modalities["proteomics"], exclude_target_derived=True))
    ukb_proteins = {
        c
        for c in ukb.columns
        if c not in {"eid", SAMPLE_ID, BINARY_LABEL, SEVERITY_LABEL}
        and not c.startswith("14、")
    }
    overlap = sorted(local_proteins & ukb_proteins)
    overlap_df = pd.DataFrame({"protein": overlap})
    overlap_df.to_csv(dirs.tables / "external_ukb_protein_overlap.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.set_aspect("equal")
    ax.axis("off")
    local_circle = Circle((0.44, 0.52), 0.31, facecolor="#009E73", edgecolor="#005F46", alpha=0.28, lw=1.4)
    ukb_circle = Circle((0.64, 0.52), 0.31, facecolor="#4C78A8", edgecolor="#1B4F80", alpha=0.28, lw=1.4)
    ax.add_patch(local_circle)
    ax.add_patch(ukb_circle)
    ax.text(0.30, 0.87, "Local proteomics", ha="center", fontsize=12, fontweight="bold")
    ax.text(0.78, 0.87, "UKB proteins", ha="center", fontsize=12, fontweight="bold")
    ax.text(0.31, 0.52, f"{len(local_proteins - ukb_proteins):,}", ha="center", va="center", fontsize=14)
    ax.text(0.54, 0.52, f"{len(overlap):,}", ha="center", va="center", fontsize=16, fontweight="bold")
    ax.text(0.77, 0.52, f"{len(ukb_proteins - local_proteins):,}", ha="center", va="center", fontsize=14)
    ax.text(0.54, 0.33, "overlap", ha="center", va="center", fontsize=10, color="#333333")
    ax.set_xlim(0, 1.08)
    ax.set_ylim(0.12, 1.02)
    ax.set_title("Protein feature overlap with external UKB table", fontsize=14, fontweight="bold")
    save_figure(fig, dirs.figures / "figure_07_external_protein_overlap", dpi)


def write_candidate_tables(
    binary_stats: pd.DataFrame,
    severity_stats: pd.DataFrame,
    candidates: pd.DataFrame,
    dirs: OutputDirs,
) -> None:
    if not binary_stats.empty:
        binary_stats.to_csv(
            dirs.tables / "binary_mannwhitney_feature_screen.csv",
            index=False,
            encoding="utf-8-sig",
        )
    if not severity_stats.empty:
        severity_stats.to_csv(
            dirs.tables / "severity_spearman_feature_screen.csv",
            index=False,
            encoding="utf-8-sig",
        )
    if not candidates.empty:
        candidates.to_csv(
            dirs.tables / "top_integrated_candidate_features.csv",
            index=False,
            encoding="utf-8-sig",
        )


def print_completion_summary(dirs: OutputDirs) -> None:
    figures = sorted(dirs.figures.glob("*.png"))
    tables = sorted(dirs.tables.glob("*.csv"))
    print(f"EDA complete. Figures: {len(figures)} PNG/PDF pairs in {dirs.figures}")
    print(f"Tables: {len(tables)} CSV files in {dirs.tables}")
    for figure in figures:
        print(f"  - {figure.name}")
    for table in tables:
        print(f"  - {table.name}")


def main() -> None:
    args = parse_args()
    setup_style()
    dirs = make_output_dirs(args.outdir)

    df = read_csv_auto(args.data)
    modalities = infer_modalities(df)
    features_by_modality = modality_feature_map(modalities)

    write_qc_tables(df, modalities, dirs)

    binary_stats = run_binary_tests(df, features_by_modality)
    severity_stats = run_severity_tests(df, features_by_modality)
    candidates = select_top_candidates(binary_stats, severity_stats, args.top_heatmap_features)
    write_candidate_tables(binary_stats, severity_stats, candidates, dirs)

    plot_cohort_overview(df, dirs, args.dpi)
    plot_missingness_qc(df, modalities, dirs, args.dpi)
    plot_inflammation_landscape(df, modalities, severity_stats, dirs, args.dpi)
    plot_pca_by_modality(df, modalities, dirs, args.dpi)
    plot_univariate_screens(binary_stats, severity_stats, dirs, args.dpi)
    plot_candidate_heatmap(df, candidates, modalities, dirs, args.dpi)

    ukb_path: Optional[Path]
    if str(args.ukb_protein).strip():
        ukb_path = args.ukb_protein
    else:
        ukb_path = None
    plot_external_protein_overlap(df, modalities, ukb_path, dirs, args.dpi)

    print_completion_summary(dirs)


if __name__ == "__main__":
    main()
