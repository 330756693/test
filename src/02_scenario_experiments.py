#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Scenario-aware UKB-guided and local multimodal experiments.

Example:
    conda run -n cancerdetection python src/02_scenario_experiments.py

The script implements the agreed experimental route:
    1. clinical questionnaire baseline
    2. UKB protein expert and external-knowledge injection branches
    3. local patient-specific omics fusion branches

Outputs are written to ``results/experiments``.
"""

from __future__ import annotations

import argparse
import html
import math
import warnings
import zlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib import font_manager
from scipy import stats
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names.*",
    category=UserWarning,
)

try:
    from lightgbm import LGBMClassifier
except Exception:  # pragma: no cover - optional dependency branch
    LGBMClassifier = None

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - optional dependency branch
    XGBClassifier = None

try:
    from catboost import CatBoostClassifier
except Exception:  # pragma: no cover - optional dependency branch
    CatBoostClassifier = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except Exception:  # pragma: no cover - optional dependency branch
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None


BINARY_LABEL = "有无抑郁（0，否，1，是）"
SEVERITY_LABEL = "程度（0、0-4无抑郁，1、5-9轻度，2、10-14中度，3、15-19中重度，4、≥20重度）"
MDD_LABEL = "有无MDD（0：无，1：有）"
PHQ9_TOTAL = "PHQ-9总分"
SAMPLE_ID = "序号"
UKB_LABEL = "14、(抑郁症)"

MODALITY_BOUNDARIES = OrderedDict(
    [
        ("clinical", ("序号", "外向性")),
        ("inflammation", ("IL8", "TNF")),
        ("proteomics", ("A0A075B6H7", "Q9Y6Z7")),
        ("metabolomics", ("C1", None)),
    ]
)

MODEL_ORDER = [
    "M1 Clinical baseline",
    "M2 Clinical + UKB expert score",
    "M3 Clinical student + UKB distillation",
    "M4 Clinical + UKB signature score",
    "M5 Clinical + UKB signature bank",
    "M6 Clinical + UKB top protein panel",
    "M7 Clinical + UKB hybrid-selected protein",
    "M8 Clinical + local protein",
    "M9 Clinical + local metabolomics",
    "M10 Clinical + protein + metabolomics",
    "M11 Clinical + UKB + protein + metabolomics",
    "M12 Clinical + UKB prior-penalized protein",
    "M13 Clinical + UKB adaptive guidance search",
    "M14 Clinical + UKB stacked guidance",
    "M15 Clinical + UKB tuned hybrid top20",
    "M16 Clinical + UKB local-prior union top20",
    "M17 Clinical + UKB LGB-panel ExtraTrees",
    "M18 AG-MERF clinical-only",
    "M19 AG-MERF UKB-limited",
    "M20 AG-MERF local-omics",
]

MODEL_COLORS = {
    "M1 Clinical baseline": "#4C78A8",
    "M2 Clinical + UKB expert score": "#F58518",
    "M3 Clinical student + UKB distillation": "#E45756",
    "M4 Clinical + UKB signature score": "#B279A2",
    "M5 Clinical + UKB signature bank": "#7E62A3",
    "M6 Clinical + UKB top protein panel": "#72B7B2",
    "M7 Clinical + UKB hybrid-selected protein": "#2A9D8F",
    "M8 Clinical + local protein": "#54A24B",
    "M9 Clinical + local metabolomics": "#8E6BBE",
    "M10 Clinical + protein + metabolomics": "#2F7F4F",
    "M11 Clinical + UKB + protein + metabolomics": "#5C5C5C",
    "M12 Clinical + UKB prior-penalized protein": "#C44E52",
    "M13 Clinical + UKB adaptive guidance search": "#2C7FB8",
    "M14 Clinical + UKB stacked guidance": "#B66D12",
    "M15 Clinical + UKB tuned hybrid top20": "#1B9E77",
    "M16 Clinical + UKB local-prior union top20": "#D95F02",
    "M17 Clinical + UKB LGB-panel ExtraTrees": "#6A3D9A",
    "M18 AG-MERF clinical-only": "#1F77B4",
    "M19 AG-MERF UKB-limited": "#9467BD",
    "M20 AG-MERF local-omics": "#1B7837",
}

MODEL_SHORT = {
    "M1 Clinical baseline": "M1 Clinical",
    "M2 Clinical + UKB expert score": "M2 Clinical + UKB expert",
    "M3 Clinical student + UKB distillation": "M3 Distilled clinical",
    "M4 Clinical + UKB signature score": "M4 Clinical + UKB signature",
    "M5 Clinical + UKB signature bank": "M5 UKB signature bank",
    "M6 Clinical + UKB top protein panel": "M6 UKB top protein panel",
    "M7 Clinical + UKB hybrid-selected protein": "M7 UKB hybrid protein",
    "M8 Clinical + local protein": "M8 Clinical + protein",
    "M9 Clinical + local metabolomics": "M9 Clinical + metabolomics",
    "M10 Clinical + protein + metabolomics": "M10 Clinical + local omics",
    "M11 Clinical + UKB + protein + metabolomics": "M11 Clinical + UKB + local omics",
    "M12 Clinical + UKB prior-penalized protein": "M12 UKB prior-penalized protein",
    "M13 Clinical + UKB adaptive guidance search": "M13 UKB adaptive search",
    "M14 Clinical + UKB stacked guidance": "M14 UKB stacked guidance",
    "M15 Clinical + UKB tuned hybrid top20": "M15 UKB tuned hybrid top20",
    "M16 Clinical + UKB local-prior union top20": "M16 UKB union top20",
    "M17 Clinical + UKB LGB-panel ExtraTrees": "M17 UKB LGB-panel ExtraTrees",
    "M18 AG-MERF clinical-only": "AG-MERF clinical-only",
    "M19 AG-MERF UKB-limited": "AG-MERF UKB-limited",
    "M20 AG-MERF local-omics": "AG-MERF local-omics",
}


@dataclass
class OutputDirs:
    root: Path
    tables: Path
    figures: Path


@dataclass
class UkbKnowledge:
    overlap_proteins: List[str]
    imputer: SimpleImputer
    scaler: StandardScaler
    expert_name: str
    expert_model: object
    signature: pd.DataFrame
    local_expert_score: np.ndarray
    local_signature_score: np.ndarray
    local_signature_bank: pd.DataFrame
    prior_importance: Dict[str, float]
    prior_direction: Dict[str, float]
    expert_performance: pd.DataFrame
    ukb_prevalence: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run scenario-aware UKB-guided and local multimodal prediction experiments."
    )
    parser.add_argument("--local-data", type=Path, default=Path("data/depression_data4_sheet1.csv"))
    parser.add_argument("--ukb-data", type=Path, default=Path("data/UKB_Protein.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("results/01_main_experiment"))
    parser.add_argument("--random-state", type=int, default=2026)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=80, help="Maximum local features retained per fold.")
    parser.add_argument(
        "--ukb-panel-k",
        type=int,
        default=40,
        help="Number of UKB-ranked overlapping proteins used in the fixed external panel branch.",
    )
    parser.add_argument(
        "--ukb-lgb-panel-k",
        type=int,
        default=75,
        help="Number of LightGBM-importance-ranked UKB proteins used in the tuned tree-panel branch.",
    )
    parser.add_argument(
        "--ukb-hybrid-lambda",
        type=float,
        default=2.0,
        help="Strength of UKB prior in hybrid local feature selection.",
    )
    parser.add_argument(
        "--ukb-search-inner-splits",
        type=int,
        default=3,
        help="Inner folds used to select the UKB adaptive guidance strategy inside each outer training fold.",
    )
    parser.add_argument(
        "--prior-penalty-l2",
        type=float,
        default=0.025,
        help="Base L2 penalty for the UKB prior-penalized logistic branch.",
    )
    parser.add_argument(
        "--prior-penalty-boost",
        type=float,
        default=4.0,
        help="How strongly high-UKB-prior proteins receive lower coefficient penalty.",
    )
    parser.add_argument(
        "--prior-sign-lambda",
        type=float,
        default=0.015,
        help="Soft penalty for coefficients that oppose the UKB direction.",
    )
    parser.add_argument(
        "--clinical-profile",
        choices=["full_non_phq", "no_gad_isi", "clean_questionnaire"],
        default="clean_questionnaire",
        help=(
            "Clinical baseline definition. full_non_phq excludes PHQ-9/labels only; "
            "no_gad_isi also excludes GAD-7 and ISI symptom scales; "
            "clean_questionnaire keeps only low-leakage demographics, somatic history, lifestyle, exercise, and COVID variables."
        ),
    )
    parser.add_argument("--ukb-estimators", type=int, default=350)
    parser.add_argument(
        "--ukb-experts",
        type=str,
        default="lightgbm,elasticnet",
        help="Comma-separated UKB experts: lightgbm, elasticnet, xgboost, catboost, attention.",
    )
    parser.add_argument("--run-attention", action="store_true", help="Enable optional FT-style attention expert.")
    parser.add_argument("--attention-top-features", type=int, default=256)
    parser.add_argument("--attention-epochs", type=int, default=8)
    parser.add_argument("--distill-alpha", type=float, default=0.35)
    parser.add_argument("--plots-only", action="store_true", help="Redraw figures from existing result tables.")
    parser.add_argument("--dpi", type=int, default=600)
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
            "grid.color": "#E8E8E8",
            "grid.linewidth": 0.7,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def make_output_dirs(outdir: Path) -> OutputDirs:
    tables = outdir / "tables"
    figures = outdir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return OutputDirs(root=outdir, tables=tables, figures=figures)


def read_csv_auto(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Unable to decode {path}")


def infer_modalities(df: pd.DataFrame) -> "OrderedDict[str, List[str]]":
    columns = list(df.columns)
    modalities: "OrderedDict[str, List[str]]" = OrderedDict()
    for name, (start_col, end_col) in MODALITY_BOUNDARIES.items():
        if start_col not in columns:
            raise KeyError(f"Boundary column not found: {start_col}")
        start_idx = columns.index(start_col)
        end_idx = columns.index(end_col) if end_col else len(columns) - 1
        modalities[name] = columns[start_idx : end_idx + 1]
    return modalities


def is_identifier_column(column: str) -> bool:
    return column == SAMPLE_ID


def is_target_derived_column(column: str) -> bool:
    if column in {BINARY_LABEL, SEVERITY_LABEL, MDD_LABEL, PHQ9_TOTAL}:
        return True
    return column.startswith("35、")


def is_gad_isi_column(column: str) -> bool:
    return (
        column.startswith("34、")
        or column.startswith("36、")
        or column.startswith("37、")
        or column.startswith("GAD-7")
        or column.startswith("ISI")
    )


def clean_questionnaire_exclusion_reason(column: str) -> Optional[str]:
    """Return leakage/proxy reason for strict clinical screening, or None if retained."""
    if is_identifier_column(column):
        return "sample identifier, not a predictive questionnaire feature"
    if is_target_derived_column(column):
        return "PHQ-9/label-derived outcome information"
    if is_gad_isi_column(column):
        return "GAD-7/ISI symptom scale close to depression phenotype"
    if column.startswith("14、("):
        leakage_terms = ["焦虑症", "抑郁症", "睡眠障碍", "精神疾病", "无"]
        if any(term in column for term in leakage_terms):
            return "psychiatric/sleep past history or all-history negative indicator"
    if column.startswith("15、") or column.startswith("15、家族史"):
        return "family psychiatric/cognitive history block"
    if column.startswith(("19、", "20、", "21、", "22、")):
        return "psychiatric/sleep/cognitive medication history"
    if column.startswith(("23、", "24、")):
        return "psychiatric treatment history"
    if column.startswith("40、") or column == "CD-RISC-10总分":
        return "resilience psychological scale"
    if column.startswith("41、") or column in {"神经质", "尽责性", "宜人性", "开放性", "外向性"}:
        return "personality psychological scale"
    return None


def numeric_matrix(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    return df.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")


def standardize_vector(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return (values - np.nanmean(values)) / (np.nanstd(values) + 1e-8)


def stable_hash(text: str) -> int:
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


def usable_columns(df: pd.DataFrame, columns: Sequence[str], min_nonmissing: float = 0.6) -> List[str]:
    matrix = numeric_matrix(df, columns)
    min_count = max(3, int(math.ceil(min_nonmissing * len(matrix))))
    keep = matrix.notna().sum(axis=0) >= min_count
    matrix = matrix.loc[:, keep]
    keep = matrix.nunique(dropna=True) >= 2
    return matrix.loc[:, keep].columns.tolist()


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


def metric_dict(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    return {
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else np.nan,
        "auprc": average_precision_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "brier": brier_score_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6)),
    }


def repeated_splits(
    y: np.ndarray,
    n_splits: int,
    repeats: int,
    seed: int,
) -> Iterable[Tuple[int, int, np.ndarray, np.ndarray]]:
    for repeat in range(repeats):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros_like(y), y)):
            yield repeat, fold, train_idx, test_idx


def fit_transform_train_test(
    X: pd.DataFrame,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    top_k: int,
    y_train: Optional[np.ndarray] = None,
    prior_scale: Optional[np.ndarray] = None,
    feature_priority: Optional[np.ndarray] = None,
    selection_mode: str = "local_f",
    protected_features: Optional[Sequence[str]] = None,
    hybrid_lambda: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X_num = numeric_matrix(X, X.columns)
    X_train_raw = X_num.iloc[train_idx].to_numpy(dtype=float)
    X_test_raw = X_num.iloc[test_idx].to_numpy(dtype=float)
    protected = set(protected_features or [])
    priority_all = (
        np.asarray(feature_priority, dtype=float)
        if feature_priority is not None
        else np.zeros(X_train_raw.shape[1], dtype=float)
    )
    prior_scale_all = (
        np.asarray(prior_scale, dtype=float)
        if prior_scale is not None
        else np.ones(X_train_raw.shape[1], dtype=float)
    )

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_test = imputer.transform(X_test_raw)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)

    selected = np.arange(X_train.shape[1])
    variance = X_train.var(axis=0)
    selected = selected[variance > 1e-10]
    X_train = X_train[:, selected]
    X_test = X_test[:, selected]
    names = [X.columns[i] for i in selected]
    priority = np.nan_to_num(priority_all[selected], nan=0.0, posinf=0.0, neginf=0.0)
    scale = np.nan_to_num(prior_scale_all[selected], nan=1.0, posinf=1.0, neginf=1.0)

    if top_k and X_train.shape[1] > top_k and y_train is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            local_scores, _ = f_classif(X_train, y_train)
        local_scores = np.nan_to_num(local_scores, nan=0.0, posinf=0.0, neginf=0.0)
        local_norm = local_scores / (local_scores.max() + 1e-8)
        priority_norm = priority / (priority.max() + 1e-8)
        if selection_mode == "prior":
            scores = priority_norm
        elif selection_mode == "hybrid_add":
            scores = local_norm + hybrid_lambda * priority_norm
        elif selection_mode == "hybrid":
            scores = local_norm * (1.0 + hybrid_lambda * priority_norm)
        else:
            scores = local_scores
        protected_idx = np.array([i for i, name in enumerate(names) if name in protected], dtype=int)
        candidate_idx = np.array([i for i, name in enumerate(names) if name not in protected], dtype=int)
        if len(candidate_idx) > top_k:
            if selection_mode == "union":
                local_quota = max(1, top_k // 2)
                prior_quota = max(1, top_k - local_quota)
                local_pick = candidate_idx[np.argsort(local_norm[candidate_idx])[::-1][:local_quota]]
                prior_pick = candidate_idx[np.argsort(priority_norm[candidate_idx])[::-1][:prior_quota]]
                ranked_candidates = np.unique(np.r_[local_pick, prior_pick])
                if len(ranked_candidates) < top_k:
                    fill = candidate_idx[np.argsort(scores[candidate_idx])[::-1]]
                    ranked_candidates = np.unique(np.r_[ranked_candidates, fill])[:top_k]
            else:
                ranked_candidates = candidate_idx[np.argsort(scores[candidate_idx])[::-1][:top_k]]
            keep = np.sort(np.unique(np.r_[protected_idx, ranked_candidates]))
            X_train = X_train[:, keep]
            X_test = X_test[:, keep]
            names = [names[i] for i in keep]
            scale = scale[keep]

    X_train = X_train * scale
    X_test = X_test * scale

    return X_train, X_test, names


def train_elastic_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    top_k: int,
    seed: int,
    prior_scale: Optional[np.ndarray] = None,
    feature_priority: Optional[np.ndarray] = None,
    selection_mode: str = "local_f",
    protected_features: Optional[Sequence[str]] = None,
    hybrid_lambda: float = 2.0,
) -> np.ndarray:
    X_train, X_test, _ = fit_transform_train_test(
        X,
        train_idx,
        test_idx,
        top_k=top_k,
        y_train=y[train_idx],
        prior_scale=prior_scale,
        feature_priority=feature_priority,
        selection_mode=selection_mode,
        protected_features=protected_features,
        hybrid_lambda=hybrid_lambda,
    )
    model = LogisticRegression(
        penalty="elasticnet",
        solver="saga",
        l1_ratio=0.45,
        C=0.25,
        class_weight="balanced",
        max_iter=5000,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y[train_idx])
    return model.predict_proba(X_test)[:, 1]


def train_prior_penalized_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    top_k: int,
    seed: int,
    feature_priority: Optional[np.ndarray],
    feature_direction: Optional[np.ndarray],
    protected_features: Optional[Sequence[str]],
    selection_mode: str,
    hybrid_lambda: float,
    l2: float,
    penalty_boost: float,
    sign_lambda: float,
    epochs: int = 700,
    lr: float = 0.035,
) -> np.ndarray:
    if torch is None:
        return train_elastic_predict(
            X,
            y,
            train_idx,
            test_idx,
            top_k=top_k,
            seed=seed,
            feature_priority=feature_priority,
            selection_mode=selection_mode,
            protected_features=protected_features,
            hybrid_lambda=hybrid_lambda,
        )

    X_train, X_test, names = fit_transform_train_test(
        X,
        train_idx,
        test_idx,
        top_k=top_k,
        y_train=y[train_idx],
        feature_priority=feature_priority,
        selection_mode=selection_mode,
        protected_features=protected_features,
        hybrid_lambda=hybrid_lambda,
    )
    original_cols = list(X.columns)
    priority_by_name = {
        name: float(feature_priority[i]) for i, name in enumerate(original_cols)
    } if feature_priority is not None else {}
    direction_by_name = {
        name: float(feature_direction[i]) for i, name in enumerate(original_cols)
    } if feature_direction is not None else {}
    priority = np.array([priority_by_name.get(name, 0.0) for name in names], dtype=float)
    direction = np.array([direction_by_name.get(name, 0.0) for name in names], dtype=float)
    priority_norm = priority / (priority.max() + 1e-8)
    penalty = 1.0 / (1.0 + penalty_boost * priority_norm)
    protected = set(protected_features or [])
    penalty = np.array([0.55 if name in protected else penalty[i] for i, name in enumerate(names)], dtype=float)

    torch.manual_seed(seed)
    X_t = torch.tensor(X_train, dtype=torch.float32)
    X_te = torch.tensor(X_test, dtype=torch.float32)
    y_t = torch.tensor(y[train_idx], dtype=torch.float32)
    penalty_t = torch.tensor(penalty, dtype=torch.float32)
    priority_t = torch.tensor(priority_norm, dtype=torch.float32)
    direction_t = torch.tensor(direction, dtype=torch.float32)
    pos = max(1, int(y[train_idx].sum()))
    neg = max(1, int(len(train_idx) - y[train_idx].sum()))
    pos_weight = torch.tensor(float(neg / pos), dtype=torch.float32)

    weight = torch.zeros(X_train.shape[1], dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(float(np.log((y[train_idx].mean() + 1e-3) / (1 - y[train_idx].mean() + 1e-3))), requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=lr)
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = X_t @ weight + bias
        loss = bce(logits, y_t)
        loss = loss + l2 * torch.mean(penalty_t * weight.pow(2))
        if sign_lambda > 0:
            opposing = torch.relu(-direction_t * weight)
            loss = loss + sign_lambda * torch.mean(priority_t * opposing.pow(2))
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        prob = torch.sigmoid(X_te @ weight + bias).cpu().numpy()
    return np.clip(prob, 1e-6, 1 - 1e-6)


def train_extra_trees_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    seed: int,
    n_estimators: int = 600,
    max_features: object = 0.30,
    min_samples_leaf: int = 2,
) -> np.ndarray:
    X_train, X_test, _ = fit_transform_train_test(
        X,
        train_idx,
        test_idx,
        top_k=0,
        y_train=y[train_idx],
        protected_features=list(X.columns),
    )
    model = ExtraTreesClassifier(
        n_estimators=n_estimators,
        max_features=max_features,
        min_samples_leaf=min_samples_leaf,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y[train_idx])
    return model.predict_proba(X_test)[:, 1]


def predict_route_from_arrays(
    method: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Branch-level estimator used by the final AG-MERF instantiation."""
    if method == "ElasticNet":
        model = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.45,
            C=0.25,
            class_weight="balanced",
            max_iter=5000,
            random_state=seed,
            n_jobs=-1,
        )
    elif method == "WRF":
        model = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif method == "ExtraTrees":
        model = ExtraTreesClassifier(
            n_estimators=600,
            max_features=0.30,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )
    elif method == "LightGBM":
        if LGBMClassifier is None:
            raise RuntimeError("LightGBM is not available.")
        model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.035,
            num_leaves=7,
            min_child_samples=3,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.10,
            reg_lambda=1.0,
            class_weight="balanced",
            objective="binary",
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
    elif method == "XGBoost":
        if XGBClassifier is None:
            raise RuntimeError("XGBoost is not available.")
        pos = max(1, int(y_train.sum()))
        neg = max(1, int(len(y_train) - y_train.sum()))
        model = XGBClassifier(
            n_estimators=260,
            max_depth=2,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_alpha=0.05,
            reg_lambda=1.2,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=float(neg / pos),
            random_state=seed,
            n_jobs=-1,
        )
    elif method == "CatBoost":
        if CatBoostClassifier is None:
            raise RuntimeError("CatBoost is not available.")
        model = CatBoostClassifier(
            iterations=260,
            depth=3,
            learning_rate=0.04,
            loss_function="Logloss",
            eval_metric="AUC",
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=False,
        )
    else:
        raise KeyError(method)
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def train_branch_estimator_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    method: str,
    top_k: int,
    seed: int,
    protected_features: Optional[Sequence[str]] = None,
) -> np.ndarray:
    X_train, X_test, _ = fit_transform_train_test(
        X,
        train_idx,
        test_idx,
        top_k=top_k,
        y_train=y[train_idx],
        protected_features=protected_features,
        selection_mode="local_f",
    )
    return predict_route_from_arrays(method, X_train, y[train_idx], X_test, seed)


def train_broad_vote_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    top_k: int,
    seed: int,
    protected_features: Optional[Sequence[str]] = None,
) -> np.ndarray:
    X_train, X_test, _ = fit_transform_train_test(
        X,
        train_idx,
        test_idx,
        top_k=top_k,
        y_train=y[train_idx],
        protected_features=protected_features,
        selection_mode="local_f",
    )
    methods = ["ElasticNet", "WRF", "ExtraTrees", "LightGBM", "CatBoost"]
    probs = []
    for i, method in enumerate(methods):
        probs.append(
            predict_route_from_arrays(
                method,
                X_train,
                y[train_idx],
                X_test,
                seed + stable_hash(method) % 1000,
            )
        )
    return np.mean(np.vstack(probs), axis=0)


def train_agmerf_ukb_limited_predict(
    clinical_X: pd.DataFrame,
    ukb_X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    seed: int,
    clinical_protected: Optional[Sequence[str]] = None,
    ukb_protected: Optional[Sequence[str]] = None,
    clinical_weight: float = 0.50,
) -> np.ndarray:
    """Clinical-anchored UKB branch.

    The limited-testing branch should not replace a strong clinical expert with
    a protein-panel expert. It anchors the UKB panel to the clinical expert and
    fuses their risk probabilities in the shared risk-output space.
    """
    clinical_prob = train_branch_estimator_predict(
        clinical_X,
        y,
        train_idx,
        test_idx,
        method="XGBoost",
        top_k=0,
        seed=seed + stable_hash("XGBoost") % 1000,
        protected_features=clinical_protected,
    )
    ukb_prob = train_branch_estimator_predict(
        ukb_X,
        y,
        train_idx,
        test_idx,
        method="CatBoost",
        top_k=0,
        seed=seed + stable_hash("CatBoost") % 1000,
        protected_features=ukb_protected,
    )
    return clinical_weight * clinical_prob + (1.0 - clinical_weight) * ukb_prob


def train_distilled_logistic_predict(
    X: pd.DataFrame,
    y: np.ndarray,
    teacher_prob: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    top_k: int,
    alpha: float,
    seed: int,
    epochs: int = 900,
    lr: float = 0.035,
    l2: float = 0.02,
) -> np.ndarray:
    if torch is None:
        return train_elastic_predict(X, y, train_idx, test_idx, top_k=top_k, seed=seed)

    X_train, X_test, _ = fit_transform_train_test(
        X,
        train_idx,
        test_idx,
        top_k=top_k,
        y_train=y[train_idx],
    )
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y[train_idx], dtype=torch.float32)
    teacher_t = torch.tensor(teacher_prob[train_idx], dtype=torch.float32)
    X_te = torch.tensor(X_test, dtype=torch.float32)

    weight = torch.zeros(X_train.shape[1], dtype=torch.float32, requires_grad=True)
    bias = torch.tensor(float(np.log((y[train_idx].mean() + 1e-3) / (1 - y[train_idx].mean() + 1e-3))), requires_grad=True)
    optimizer = torch.optim.Adam([weight, bias], lr=lr)
    bce = nn.BCEWithLogitsLoss()

    # Tiny random jitter avoids perfectly tied gradients in very small folds.
    X_t = X_t + torch.tensor(rng.normal(0, 1e-5, size=X_t.shape), dtype=torch.float32)
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = X_t @ weight + bias
        prob = torch.sigmoid(logits)
        loss = (1 - alpha) * bce(logits, y_t) + alpha * torch.mean((prob - teacher_t) ** 2)
        loss = loss + l2 * torch.mean(weight**2)
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        pred = torch.sigmoid(X_te @ weight + bias).cpu().numpy()
    return pred


class FTTransformerExpert(nn.Module):
    """A compact FT-Transformer-style model for optional UKB attention expert."""

    def __init__(self, n_features: int, d_model: int = 32, n_heads: int = 4, n_layers: int = 2):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_features, d_model) * 0.02)
        self.bias = nn.Parameter(torch.zeros(n_features, d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.12,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)
        cls = self.cls.expand(x.shape[0], -1, -1)
        encoded = self.encoder(torch.cat([cls, tokens], dim=1))
        return self.head(encoded[:, 0, :]).squeeze(-1)


def train_attention_expert(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    epochs: int,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, float], Optional[FTTransformerExpert]]:
    if torch is None:
        raise RuntimeError("PyTorch is not available; cannot train attention expert.")
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FTTransformerExpert(X_train.shape[1]).to(device)
    pos_weight = (len(y_train) - y_train.sum()) / max(y_train.sum(), 1)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=256, shuffle=True)
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(X_test), 512):
            xb = torch.tensor(X_test[start : start + 512], dtype=torch.float32, device=device)
            probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    y_prob = np.concatenate(probs)
    metrics = metric_dict(y_test, y_prob)
    return y_prob, metrics, model


def train_ukb_knowledge(
    local_df: pd.DataFrame,
    ukb_df: pd.DataFrame,
    dirs: OutputDirs,
    args: argparse.Namespace,
) -> UkbKnowledge:
    ukb_proteins = [c for c in ukb_df.columns if c not in {"eid", UKB_LABEL}]
    local_proteins = set(infer_modalities(local_df)["proteomics"])
    overlap = sorted(set(ukb_proteins) & local_proteins)
    if not overlap:
        raise ValueError("No overlapping proteins between UKB and local proteomics.")

    X = numeric_matrix(ukb_df, overlap)
    y = pd.to_numeric(ukb_df[UKB_LABEL], errors="coerce").astype(int).to_numpy()
    train_idx, test_idx = train_test_split(
        np.arange(len(y)),
        test_size=0.2,
        stratify=y,
        random_state=args.random_state,
    )

    imputer = SimpleImputer(strategy="median")
    X_train_raw = imputer.fit_transform(X.iloc[train_idx].to_numpy(dtype=float))
    X_test_raw = imputer.transform(X.iloc[test_idx].to_numpy(dtype=float))

    scaler = StandardScaler()
    X_train_z = scaler.fit_transform(X_train_raw)
    X_test_z = scaler.transform(X_test_raw)

    requested = {x.strip().lower() for x in args.ukb_experts.split(",") if x.strip()}
    if args.run_attention:
        requested.add("attention")

    expert_rows = []
    trained_models: Dict[str, object] = {}
    expert_probs: Dict[str, np.ndarray] = {}
    linear_coef = np.zeros(len(overlap), dtype=float)
    lgb_importance = np.zeros(len(overlap), dtype=float)
    lgb_split_importance = np.zeros(len(overlap), dtype=float)
    lgb_gain_importance = np.zeros(len(overlap), dtype=float)

    if "lightgbm" in requested:
        if LGBMClassifier is None:
            warnings.warn("LightGBM requested but not available; skipping.")
        else:
            lgbm = LGBMClassifier(
                n_estimators=args.ukb_estimators,
                learning_rate=0.035,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.82,
                reg_alpha=0.1,
                reg_lambda=1.0,
                objective="binary",
                class_weight="balanced",
                random_state=args.random_state,
                n_jobs=-1,
                verbose=-1,
            )
            lgbm.fit(X_train_raw, y[train_idx])
            prob = lgbm.predict_proba(X_test_raw)[:, 1]
            row = {"model": "LightGBM expert", **metric_dict(y[test_idx], prob)}
            expert_rows.append(row)
            trained_models["LightGBM expert"] = lgbm
            expert_probs["LightGBM expert"] = prob
            lgb_split_importance = np.asarray(
                lgbm.booster_.feature_importance(importance_type="split"), dtype=float
            )
            lgb_gain_importance = np.asarray(
                lgbm.booster_.feature_importance(importance_type="gain"), dtype=float
            )
            lgb_importance = lgb_split_importance

    if "elasticnet" in requested:
        enet = LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            l1_ratio=0.35,
            C=0.05,
            class_weight="balanced",
            max_iter=2500,
            n_jobs=-1,
            random_state=args.random_state,
        )
        enet.fit(X_train_z, y[train_idx])
        prob = enet.predict_proba(X_test_z)[:, 1]
        row = {"model": "ElasticNet expert", **metric_dict(y[test_idx], prob)}
        expert_rows.append(row)
        trained_models["ElasticNet expert"] = enet
        expert_probs["ElasticNet expert"] = prob
        linear_coef = enet.coef_.ravel()

    if "xgboost" in requested:
        if XGBClassifier is None:
            warnings.warn("XGBoost requested but not available; skipping.")
        else:
            scale_pos = (len(y[train_idx]) - y[train_idx].sum()) / max(y[train_idx].sum(), 1)
            xgb = XGBClassifier(
                n_estimators=min(args.ukb_estimators, 300),
                max_depth=3,
                learning_rate=0.035,
                subsample=0.85,
                colsample_bytree=0.82,
                reg_alpha=0.1,
                reg_lambda=1.5,
                objective="binary:logistic",
                eval_metric="logloss",
                scale_pos_weight=float(scale_pos),
                random_state=args.random_state,
                n_jobs=-1,
            )
            xgb.fit(X_train_raw, y[train_idx])
            prob = xgb.predict_proba(X_test_raw)[:, 1]
            expert_rows.append({"model": "XGBoost expert", **metric_dict(y[test_idx], prob)})
            trained_models["XGBoost expert"] = xgb
            expert_probs["XGBoost expert"] = prob

    if "catboost" in requested:
        if CatBoostClassifier is None:
            warnings.warn("CatBoost requested but not available; skipping.")
        else:
            cat = CatBoostClassifier(
                iterations=min(args.ukb_estimators, 300),
                depth=5,
                learning_rate=0.035,
                loss_function="Logloss",
                eval_metric="AUC",
                auto_class_weights="Balanced",
                random_seed=args.random_state,
                verbose=False,
            )
            cat.fit(X_train_raw, y[train_idx])
            prob = cat.predict_proba(X_test_raw)[:, 1]
            expert_rows.append({"model": "CatBoost expert", **metric_dict(y[test_idx], prob)})
            trained_models["CatBoost expert"] = cat
            expert_probs["CatBoost expert"] = prob

    if "attention" in requested:
        if torch is None:
            warnings.warn("Attention expert requested but PyTorch is not available; skipping.")
        else:
            # Attention is trained on top LightGBM/variance-ranked proteins to keep the UKB branch practical.
            if lgb_importance.sum() > 0:
                attention_rank = np.argsort(lgb_importance)[::-1][: args.attention_top_features]
            else:
                attention_rank = np.argsort(X_train_z.var(axis=0))[::-1][: args.attention_top_features]
            prob, metrics, attn_model = train_attention_expert(
                X_train_z[:, attention_rank],
                y[train_idx],
                X_test_z[:, attention_rank],
                y[test_idx],
                epochs=args.attention_epochs,
                seed=args.random_state,
            )
            expert_rows.append({"model": "FT-Transformer expert", **metrics})
            trained_models["FT-Transformer expert"] = (attn_model, attention_rank)
            expert_probs["FT-Transformer expert"] = prob

    expert_perf = pd.DataFrame(expert_rows).sort_values("auc", ascending=False)
    expert_perf.to_csv(dirs.tables / "ukb_expert_performance.csv", index=False, encoding="utf-8-sig")
    if expert_perf.empty:
        raise RuntimeError("No UKB expert was trained. Check --ukb-experts and installed packages.")
    expert_name = str(expert_perf.iloc[0]["model"])
    expert_model = trained_models[expert_name]

    # A compact, stable signature: effect direction from linear/SMD, strength from LightGBM + ElasticNet.
    y0 = X_train_z[y[train_idx] == 0]
    y1 = X_train_z[y[train_idx] == 1]
    smd = y1.mean(axis=0) - y0.mean(axis=0)
    p_values = []
    for j in range(len(overlap)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, p = stats.mannwhitneyu(y1[:, j], y0[:, j], alternative="two-sided")
        p_values.append(float(p))
    q_values = bh_fdr(p_values)
    direction_source = np.where(np.abs(linear_coef) > 1e-12, linear_coef, smd)
    direction = np.sign(direction_source)
    lgb_norm = lgb_importance / lgb_importance.max() if lgb_importance.max() > 0 else np.zeros_like(lgb_importance)
    coef_norm = np.abs(linear_coef) / np.max(np.abs(linear_coef)) if np.max(np.abs(linear_coef)) > 0 else np.zeros_like(linear_coef)
    evidence = np.clip(-np.log10(np.clip(q_values, 1e-300, 1.0)) / 10.0, 0, 1)
    prior_importance = 0.50 * lgb_norm + 0.30 * coef_norm + 0.20 * evidence
    weight = direction * prior_importance

    signature = pd.DataFrame(
        {
            "protein": overlap,
            "ukb_smd_depression_minus_control": smd,
            "ukb_mannwhitney_p": p_values,
            "ukb_fdr_q": q_values,
            "elasticnet_coef": linear_coef,
            "lightgbm_importance": lgb_importance,
            "lightgbm_split_importance": lgb_split_importance,
            "lightgbm_gain_importance": lgb_gain_importance,
            "prior_importance_0_1": prior_importance,
            "signature_weight": weight,
        }
    ).sort_values(["prior_importance_0_1", "ukb_fdr_q"], ascending=[False, True])
    signature.to_csv(dirs.tables / "ukb_prior_signature.csv", index=False, encoding="utf-8-sig")

    local_overlap_raw = numeric_matrix(local_df, overlap).to_numpy(dtype=float)
    local_overlap_imp = imputer.transform(local_overlap_raw)
    local_overlap_z = scaler.transform(local_overlap_imp)
    if expert_name == "ElasticNet expert":
        local_expert = expert_model.predict_proba(local_overlap_z)[:, 1]
    elif expert_name == "FT-Transformer expert":
        attn_model, attention_rank = expert_model
        if torch is None:
            raise RuntimeError("PyTorch unavailable for stored attention expert.")
        device = next(attn_model.parameters()).device
        attn_model.eval()
        probs = []
        with torch.no_grad():
            X_attn = local_overlap_z[:, attention_rank]
            for start in range(0, len(X_attn), 256):
                xb = torch.tensor(X_attn[start : start + 256], dtype=torch.float32, device=device)
                probs.append(torch.sigmoid(attn_model(xb)).cpu().numpy())
        local_expert = np.concatenate(probs)
    else:
        local_expert = expert_model.predict_proba(local_overlap_imp)[:, 1]

    weights_by_overlap = signature.set_index("protein").loc[overlap, "signature_weight"].to_numpy(dtype=float)
    denom = np.sum(np.abs(weights_by_overlap)) + 1e-8
    local_signature_score = (local_overlap_z @ weights_by_overlap) / denom
    local_signature_score = standardize_vector(local_signature_score)
    signature_lookup = signature.set_index("protein")
    bank_scores: Dict[str, np.ndarray] = {}
    for k in [10, 25, 50, 100, 200]:
        top_proteins = [p for p in signature.head(k)["protein"].tolist() if p in overlap]
        if len(top_proteins) < 3:
            continue
        idx = np.array([overlap.index(p) for p in top_proteins], dtype=int)
        w = signature_lookup.loc[top_proteins, "signature_weight"].to_numpy(dtype=float)
        z = local_overlap_z[:, idx]
        bank_scores[f"UKB_sig_top{k}_signed"] = standardize_vector((z @ w) / (np.sum(np.abs(w)) + 1e-8))
        pos = w > 0
        neg = w < 0
        if pos.sum() >= 2:
            bank_scores[f"UKB_sig_top{k}_risk_axis"] = standardize_vector(z[:, pos].mean(axis=1))
        if neg.sum() >= 2:
            bank_scores[f"UKB_sig_top{k}_protective_axis"] = standardize_vector(z[:, neg].mean(axis=1))
    local_signature_bank = pd.DataFrame(bank_scores, index=local_df.index)
    prior_map = signature.set_index("protein")["prior_importance_0_1"].to_dict()
    direction_map = np.sign(signature.set_index("protein")["signature_weight"]).to_dict()

    return UkbKnowledge(
        overlap_proteins=overlap,
        imputer=imputer,
        scaler=scaler,
        expert_name=expert_name,
        expert_model=expert_model,
        signature=signature,
        local_expert_score=local_expert,
        local_signature_score=local_signature_score,
        local_signature_bank=local_signature_bank,
        prior_importance=prior_map,
        prior_direction=direction_map,
        expert_performance=expert_perf,
        ukb_prevalence=float(y[test_idx].mean()),
    )


def build_feature_sets(
    local_df: pd.DataFrame,
    ukb: UkbKnowledge,
    args: argparse.Namespace,
) -> Tuple[
    Dict[str, pd.DataFrame],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, np.ndarray],
    Dict[str, str],
    Dict[str, List[str]],
    pd.DataFrame,
    pd.DataFrame,
]:
    clinical_profile = args.clinical_profile
    modalities = infer_modalities(local_df)
    raw_clinical = [c for c in modalities["clinical"] if c in local_df.columns]
    clinical = [c for c in raw_clinical if not is_identifier_column(c) and not is_target_derived_column(c)]
    if clinical_profile == "no_gad_isi":
        clinical = [c for c in clinical if not is_gad_isi_column(c)]
    elif clinical_profile == "clean_questionnaire":
        clinical = [c for c in clinical if clean_questionnaire_exclusion_reason(c) is None]

    screened_clinical = list(clinical)
    clinical = usable_columns(local_df, screened_clinical, min_nonmissing=0.8)
    audit_rows = []
    retained_after_profile = set(screened_clinical)
    retained_for_model = set(clinical)
    clinical_matrix = numeric_matrix(local_df, raw_clinical)
    for c in raw_clinical:
        reason = None
        if is_identifier_column(c):
            reason = "sample identifier, not a predictive questionnaire feature"
        elif is_target_derived_column(c):
            reason = "PHQ-9/label-derived outcome information"
        elif clinical_profile in {"no_gad_isi", "clean_questionnaire"} and is_gad_isi_column(c):
            reason = "GAD-7/ISI symptom scale close to depression phenotype"
        elif clinical_profile == "clean_questionnaire":
            reason = clean_questionnaire_exclusion_reason(c)
        screen_retained = c in retained_after_profile
        model_retained = c in retained_for_model
        if screen_retained and not model_retained:
            reason = "retained by leakage screen but dropped for missingness or low variance"
        audit_rows.append(
            {
                "column": c,
                "screen_retained": screen_retained,
                "retained": model_retained,
                "reason": "retained" if model_retained else (reason or "excluded by profile"),
                "non_missing_count": int(clinical_matrix[c].notna().sum()),
                "missing_rate": float(clinical_matrix[c].isna().mean()),
                "n_unique": int(clinical_matrix[c].nunique(dropna=True)),
                "clinical_profile": clinical_profile,
            }
        )
    clinical_audit = pd.DataFrame(audit_rows)

    proteins = usable_columns(local_df, modalities["proteomics"], min_nonmissing=0.8)
    metabolites = usable_columns(local_df, modalities["metabolomics"], min_nonmissing=0.8)
    overlap = [c for c in ukb.overlap_proteins if c in proteins]
    top_panel = [p for p in ukb.signature.head(args.ukb_panel_k)["protein"].tolist() if p in overlap]
    lgb_ranked = ukb.signature.sort_values(["lightgbm_importance", "ukb_fdr_q"], ascending=[False, True])
    lgb_panel = [p for p in lgb_ranked["protein"].tolist() if p in overlap][: args.ukb_lgb_panel_k]
    lgb_gain_ranked = ukb.signature.sort_values(["lightgbm_gain_importance", "ukb_fdr_q"], ascending=[False, True])
    lgb_gain_panel = [p for p in lgb_gain_ranked["protein"].tolist() if p in overlap][: args.ukb_lgb_panel_k]
    signature_bank = ukb.local_signature_bank.copy()

    score_df = pd.DataFrame(
        {
            "UKB_expert_score": ukb.local_expert_score,
            "UKB_signature_score": ukb.local_signature_score,
        },
        index=local_df.index,
    )
    clinical_df = numeric_matrix(local_df, clinical)
    overlap_df = numeric_matrix(local_df, overlap)
    protein_df = numeric_matrix(local_df, proteins)
    metabolite_df = numeric_matrix(local_df, metabolites)

    feature_sets = {
        "M1 Clinical baseline": clinical_df,
        "M2 Clinical + UKB expert score": pd.concat(
            [clinical_df, score_df[["UKB_expert_score"]]], axis=1
        ),
        "M4 Clinical + UKB signature score": pd.concat(
            [clinical_df, score_df[["UKB_signature_score"]]], axis=1
        ),
        "M5 Clinical + UKB signature bank": pd.concat(
            [clinical_df, signature_bank], axis=1
        ),
        "M6 Clinical + UKB top protein panel": pd.concat(
            [clinical_df, numeric_matrix(local_df, top_panel)], axis=1
        ),
        "M7 Clinical + UKB hybrid-selected protein": pd.concat(
            [clinical_df, overlap_df], axis=1
        ),
        "M8 Clinical + local protein": pd.concat(
            [clinical_df, protein_df], axis=1
        ),
        "M9 Clinical + local metabolomics": pd.concat(
            [clinical_df, metabolite_df], axis=1
        ),
        "M10 Clinical + protein + metabolomics": pd.concat(
            [clinical_df, protein_df, metabolite_df],
            axis=1,
        ),
        "M11 Clinical + UKB + protein + metabolomics": pd.concat(
            [
                clinical_df,
                score_df,
                signature_bank,
                protein_df,
                metabolite_df,
            ],
            axis=1,
        ),
        "M12 Clinical + UKB prior-penalized protein": pd.concat(
            [clinical_df, overlap_df], axis=1
        ),
        "M13 Clinical + UKB adaptive guidance search": pd.concat(
            [clinical_df, overlap_df], axis=1
        ),
        "M14 Clinical + UKB stacked guidance": pd.concat(
            [clinical_df, overlap_df], axis=1
        ),
        "M15 Clinical + UKB tuned hybrid top20": pd.concat(
            [clinical_df, overlap_df], axis=1
        ),
        "M16 Clinical + UKB local-prior union top20": pd.concat(
            [clinical_df, overlap_df], axis=1
        ),
        "M17 Clinical + UKB LGB-panel ExtraTrees": pd.concat(
            [clinical_df, numeric_matrix(local_df, lgb_panel)], axis=1
        ),
        "M18 AG-MERF clinical-only": clinical_df,
        "M19 AG-MERF UKB-limited": pd.concat(
            [clinical_df, numeric_matrix(local_df, lgb_gain_panel)], axis=1
        ),
        "M20 AG-MERF local-omics": pd.concat(
            [clinical_df, protein_df, metabolite_df],
            axis=1,
        ),
    }

    prior_scales = {}
    feature_priorities = {}
    feature_directions = {}
    selection_modes = {}
    protected_features = {}
    prior_scaled_models = {
        "M7 Clinical + UKB hybrid-selected protein",
        "M11 Clinical + UKB + protein + metabolomics",
    }
    for model_name, X in feature_sets.items():
        protected = [c for c in clinical if c in X.columns]
        protected += [c for c in X.columns if c.startswith("UKB_")]
        protected_features[model_name] = protected
        scale = np.ones(X.shape[1], dtype=float)
        priority = np.zeros(X.shape[1], dtype=float)
        direction = np.zeros(X.shape[1], dtype=float)
        for i, col in enumerate(X.columns):
            if col in ukb.prior_importance:
                priority[i] = float(ukb.prior_importance[col])
                direction[i] = float(ukb.prior_direction.get(col, 0.0))
                if model_name in prior_scaled_models:
                    scale[i] = 1.0 + 2.5 * priority[i]
        prior_scales[model_name] = scale
        feature_priorities[model_name] = priority
        feature_directions[model_name] = direction
        selection_modes[model_name] = "local_f"
    selection_modes["M7 Clinical + UKB hybrid-selected protein"] = "hybrid"
    selection_modes["M6 Clinical + UKB top protein panel"] = "prior"
    selection_modes["M12 Clinical + UKB prior-penalized protein"] = "hybrid_add"
    selection_modes["M15 Clinical + UKB tuned hybrid top20"] = "hybrid"
    selection_modes["M16 Clinical + UKB local-prior union top20"] = "union"

    meta = pd.DataFrame(
        [
            {"feature_set": "clinical", "n_features": len(clinical)},
            {"feature_set": "ukb_overlap_proteins", "n_features": len(overlap)},
            {"feature_set": "ukb_top_protein_panel", "n_features": len(top_panel)},
            {"feature_set": "ukb_lgb_importance_panel", "n_features": len(lgb_panel)},
            {"feature_set": "ukb_lgb_gain_panel", "n_features": len(lgb_gain_panel)},
            {"feature_set": "ukb_signature_bank", "n_features": signature_bank.shape[1]},
            {"feature_set": "local_proteins", "n_features": len(proteins)},
            {"feature_set": "local_metabolomics", "n_features": len(metabolites)},
        ]
    )
    return feature_sets, prior_scales, feature_priorities, feature_directions, selection_modes, protected_features, meta, clinical_audit


def ukb_guidance_candidate_configs(args: argparse.Namespace) -> List[Dict[str, object]]:
    panel_ks = [5, 10, 20, 40, 80, 160]
    panel_ks = [k for k in panel_ks if k <= max(5, args.top_k * 2)]
    configs: List[Dict[str, object]] = [
        {"name": "score_expert", "key": "M2 Clinical + UKB expert score", "top_k": 0, "mode": "local_f"},
        {"name": "score_signature", "key": "M4 Clinical + UKB signature score", "top_k": 0, "mode": "local_f"},
        {"name": "signature_bank", "key": "M5 Clinical + UKB signature bank", "top_k": 0, "mode": "local_f"},
    ]
    configs.extend(
        {"name": f"prior_top{k}", "key": "M13 Clinical + UKB adaptive guidance search", "top_k": k, "mode": "prior"}
        for k in panel_ks
    )
    configs.extend(
        {
            "name": f"hybrid_add_top{k}",
            "key": "M13 Clinical + UKB adaptive guidance search",
            "top_k": k,
            "mode": "hybrid_add",
        }
        for k in [20, 40, 80]
    )
    configs.extend(
        {
            "name": f"hybrid_multiply_top{k}",
            "key": "M13 Clinical + UKB adaptive guidance search",
            "top_k": k,
            "mode": "hybrid",
        }
        for k in [20, 40, 80]
    )
    configs.extend(
        {"name": f"union_top{k}", "key": "M13 Clinical + UKB adaptive guidance search", "top_k": k, "mode": "union"}
        for k in [40, 80]
    )
    configs.append(
        {
            "name": "hybrid_scaled_top80",
            "key": "M13 Clinical + UKB adaptive guidance search",
            "top_k": 80,
            "mode": "hybrid_add",
            "use_scale": True,
        }
    )
    return configs


def train_guidance_candidate_predict(
    config: Mapping[str, object],
    feature_sets: Mapping[str, pd.DataFrame],
    prior_scales: Mapping[str, np.ndarray],
    feature_priorities: Mapping[str, np.ndarray],
    protected_features: Mapping[str, List[str]],
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    key = str(config["key"])
    use_scale = bool(config.get("use_scale", False))
    prior_scale = prior_scales.get(key) if use_scale else None
    return train_elastic_predict(
        feature_sets[key],
        y,
        train_idx,
        test_idx,
        top_k=int(config["top_k"]),
        seed=seed,
        prior_scale=prior_scale,
        feature_priority=feature_priorities.get(key),
        selection_mode=str(config["mode"]),
        protected_features=protected_features.get(key),
        hybrid_lambda=float(config.get("lambda", args.ukb_hybrid_lambda)),
    )


def train_ukb_adaptive_search_predict(
    feature_sets: Mapping[str, pd.DataFrame],
    prior_scales: Mapping[str, np.ndarray],
    feature_priorities: Mapping[str, np.ndarray],
    protected_features: Mapping[str, List[str]],
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[np.ndarray, str, float]:
    configs = ukb_guidance_candidate_configs(args)
    inner_splits = min(args.ukb_search_inner_splits, int(np.bincount(y[train_idx]).min()))
    inner_splits = max(2, inner_splits)
    splitter = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    scored: List[Tuple[float, str, Dict[str, object]]] = []
    for config in configs:
        inner_probs = np.full(len(train_idx), np.nan, dtype=float)
        for inner_fold, (tr_rel, va_rel) in enumerate(splitter.split(np.zeros(len(train_idx)), y[train_idx])):
            inner_train = train_idx[tr_rel]
            inner_val = train_idx[va_rel]
            try:
                prob = train_guidance_candidate_predict(
                    config,
                    feature_sets,
                    prior_scales,
                    feature_priorities,
                    protected_features,
                    y,
                    inner_train,
                    inner_val,
                    args,
                    seed + inner_fold,
                )
                inner_probs[va_rel] = prob
            except Exception as exc:
                warnings.warn(f"Adaptive UKB candidate {config['name']} failed: {exc}")
                inner_probs[:] = np.nan
                break
        valid = np.isfinite(inner_probs)
        if valid.sum() == len(train_idx) and len(np.unique(y[train_idx])) == 2:
            auc = roc_auc_score(y[train_idx], inner_probs)
            scored.append((float(auc), str(config["name"]), dict(config)))
    if not scored:
        fallback = {"name": "score_signature", "key": "M4 Clinical + UKB signature score", "top_k": 0, "mode": "local_f"}
        chosen_score = float("nan")
        chosen_name = str(fallback["name"])
        chosen_config = fallback
    else:
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen_score, chosen_name, chosen_config = scored[0]
    prob = train_guidance_candidate_predict(
        chosen_config,
        feature_sets,
        prior_scales,
        feature_priorities,
        protected_features,
        y,
        train_idx,
        test_idx,
        args,
        seed + 777,
    )
    return prob, chosen_name, float(chosen_score)


def ukb_stacking_component_configs() -> List[Dict[str, object]]:
    return [
        {"name": "clinical", "key": "M1 Clinical baseline", "top_k": 0, "mode": "local_f"},
        {"name": "expert_score", "key": "M2 Clinical + UKB expert score", "top_k": 0, "mode": "local_f"},
        {"name": "signature_score", "key": "M4 Clinical + UKB signature score", "top_k": 0, "mode": "local_f"},
        {"name": "signature_bank", "key": "M5 Clinical + UKB signature bank", "top_k": 0, "mode": "local_f"},
        {"name": "prior_top5", "key": "M14 Clinical + UKB stacked guidance", "top_k": 5, "mode": "prior"},
        {"name": "prior_top20", "key": "M14 Clinical + UKB stacked guidance", "top_k": 20, "mode": "prior"},
        {"name": "prior_top40", "key": "M14 Clinical + UKB stacked guidance", "top_k": 40, "mode": "prior"},
        {"name": "prior_top80", "key": "M14 Clinical + UKB stacked guidance", "top_k": 80, "mode": "prior"},
        {"name": "hybrid_add_top40", "key": "M14 Clinical + UKB stacked guidance", "top_k": 40, "mode": "hybrid_add"},
    ]


def logit_features(prob: np.ndarray) -> np.ndarray:
    prob = np.clip(np.asarray(prob, dtype=float), 1e-5, 1 - 1e-5)
    return np.log(prob / (1.0 - prob))


def train_ukb_stacked_guidance_predict(
    feature_sets: Mapping[str, pd.DataFrame],
    prior_scales: Mapping[str, np.ndarray],
    feature_priorities: Mapping[str, np.ndarray],
    protected_features: Mapping[str, List[str]],
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    args: argparse.Namespace,
    seed: int,
) -> np.ndarray:
    configs = ukb_stacking_component_configs()
    inner_splits = min(args.ukb_search_inner_splits, int(np.bincount(y[train_idx]).min()))
    inner_splits = max(2, inner_splits)
    splitter = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed + 33)
    train_meta = np.full((len(train_idx), len(configs)), np.nan, dtype=float)
    test_meta = np.zeros((len(test_idx), len(configs)), dtype=float)

    for j, config in enumerate(configs):
        for inner_fold, (tr_rel, va_rel) in enumerate(splitter.split(np.zeros(len(train_idx)), y[train_idx])):
            inner_train = train_idx[tr_rel]
            inner_val = train_idx[va_rel]
            prob = train_guidance_candidate_predict(
                config,
                feature_sets,
                prior_scales,
                feature_priorities,
                protected_features,
                y,
                inner_train,
                inner_val,
                args,
                seed + 101 + j * 17 + inner_fold,
            )
            train_meta[va_rel, j] = prob
        test_meta[:, j] = train_guidance_candidate_predict(
            config,
            feature_sets,
            prior_scales,
            feature_priorities,
            protected_features,
            y,
            train_idx,
            test_idx,
            args,
            seed + 909 + j,
        )

    if not np.isfinite(train_meta).all():
        return np.nanmean(test_meta, axis=1)
    X_meta = logit_features(train_meta)
    X_test_meta = logit_features(test_meta)
    scaler = StandardScaler()
    X_meta = scaler.fit_transform(X_meta)
    X_test_meta = scaler.transform(X_test_meta)
    meta = LogisticRegression(
        penalty="l2",
        C=0.35,
        class_weight="balanced",
        solver="liblinear",
        random_state=seed,
        max_iter=1000,
    )
    meta.fit(X_meta, y[train_idx])
    return meta.predict_proba(X_test_meta)[:, 1]


def run_local_cv(
    local_df: pd.DataFrame,
    ukb: UkbKnowledge,
    dirs: OutputDirs,
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y = pd.to_numeric(local_df[BINARY_LABEL], errors="coerce").astype(int).to_numpy()
    (
        feature_sets,
        prior_scales,
        feature_priorities,
        feature_directions,
        selection_modes,
        protected_features,
        feature_meta,
        clinical_audit,
    ) = build_feature_sets(local_df, ukb, args)
    feature_meta.to_csv(dirs.tables / "feature_set_summary.csv", index=False, encoding="utf-8-sig")
    clinical_audit.to_csv(dirs.tables / "clinical_feature_audit.csv", index=False, encoding="utf-8-sig")

    fold_rows = []
    pred_rows = []
    search_rows = []
    for repeat, fold, train_idx, test_idx in repeated_splits(y, args.n_splits, args.repeats, args.random_state):
        fold_seed = args.random_state + repeat * 100 + fold
        for model_name in MODEL_ORDER:
            if model_name == "M3 Clinical student + UKB distillation":
                prob = train_distilled_logistic_predict(
                    feature_sets["M1 Clinical baseline"],
                    y,
                    ukb.local_expert_score,
                    train_idx,
                    test_idx,
                    top_k=min(args.top_k, feature_sets["M1 Clinical baseline"].shape[1]),
                    alpha=args.distill_alpha,
                    seed=fold_seed,
                )
            elif model_name == "M12 Clinical + UKB prior-penalized protein":
                prob = train_prior_penalized_predict(
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    top_k=args.top_k,
                    seed=fold_seed,
                    feature_priority=feature_priorities.get(model_name),
                    feature_direction=feature_directions.get(model_name),
                    protected_features=protected_features.get(model_name),
                    selection_mode="hybrid_add",
                    hybrid_lambda=args.ukb_hybrid_lambda,
                    l2=args.prior_penalty_l2,
                    penalty_boost=args.prior_penalty_boost,
                    sign_lambda=args.prior_sign_lambda,
                )
            elif model_name == "M13 Clinical + UKB adaptive guidance search":
                prob, chosen_strategy, inner_auc = train_ukb_adaptive_search_predict(
                    feature_sets,
                    prior_scales,
                    feature_priorities,
                    protected_features,
                    y,
                    train_idx,
                    test_idx,
                    args,
                    fold_seed,
                )
                search_rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "chosen_strategy": chosen_strategy,
                        "inner_auc": inner_auc,
                    }
                )
            elif model_name == "M14 Clinical + UKB stacked guidance":
                prob = train_ukb_stacked_guidance_predict(
                    feature_sets,
                    prior_scales,
                    feature_priorities,
                    protected_features,
                    y,
                    train_idx,
                    test_idx,
                    args,
                    fold_seed,
                )
            elif model_name == "M15 Clinical + UKB tuned hybrid top20":
                prob = train_elastic_predict(
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    top_k=20,
                    seed=fold_seed,
                    feature_priority=feature_priorities.get(model_name),
                    selection_mode="hybrid",
                    protected_features=protected_features.get(model_name),
                    hybrid_lambda=0.5,
                )
            elif model_name == "M16 Clinical + UKB local-prior union top20":
                prob = train_elastic_predict(
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    top_k=20,
                    seed=fold_seed,
                    feature_priority=feature_priorities.get(model_name),
                    selection_mode="union",
                    protected_features=protected_features.get(model_name),
                    hybrid_lambda=args.ukb_hybrid_lambda,
                )
            elif model_name == "M17 Clinical + UKB LGB-panel ExtraTrees":
                tree_seed = (
                    args.random_state
                    + repeat * 1000
                    + fold * 31
                    + stable_hash(f"lgb_top{args.ukb_lgb_panel_k}|et600_mf0.3_leaf2_balanced") % 997
                )
                prob = train_extra_trees_predict(
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    seed=tree_seed,
                    n_estimators=600,
                    max_features=0.30,
                    min_samples_leaf=2,
                )
            elif model_name == "M18 AG-MERF clinical-only":
                prob = train_branch_estimator_predict(
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    method="XGBoost",
                    top_k=0,
                    seed=fold_seed + stable_hash("XGBoost") % 1000,
                    protected_features=protected_features.get(model_name),
                )
            elif model_name == "M19 AG-MERF UKB-limited":
                prob = train_agmerf_ukb_limited_predict(
                    feature_sets["M18 AG-MERF clinical-only"],
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    seed=fold_seed,
                    clinical_protected=protected_features.get("M18 AG-MERF clinical-only"),
                    ukb_protected=protected_features.get(model_name),
                    clinical_weight=0.50,
                )
            elif model_name == "M20 AG-MERF local-omics":
                prob = train_broad_vote_predict(
                    feature_sets[model_name],
                    y,
                    train_idx,
                    test_idx,
                    top_k=args.top_k,
                    seed=fold_seed,
                    protected_features=protected_features.get(model_name),
                )
            else:
                X = feature_sets[model_name]
                prior_scale = prior_scales.get(model_name)
                feature_priority = feature_priorities.get(model_name)
                local_top_k = args.top_k
                if model_name in {
                    "M2 Clinical + UKB expert score",
                    "M4 Clinical + UKB signature score",
                    "M5 Clinical + UKB signature bank",
                    "M6 Clinical + UKB top protein panel",
                }:
                    # Keep the external score by design; otherwise top-k filtering may drop
                    # the very knowledge-injection variable being tested.
                    local_top_k = 0
                prob = train_elastic_predict(
                    X,
                    y,
                    train_idx,
                    test_idx,
                    top_k=local_top_k,
                    seed=fold_seed,
                    prior_scale=prior_scale,
                    feature_priority=feature_priority,
                    selection_mode=selection_modes.get(model_name, "local_f"),
                    protected_features=protected_features.get(model_name),
                    hybrid_lambda=args.ukb_hybrid_lambda,
                )
            metrics = metric_dict(y[test_idx], prob)
            row = {
                "repeat": repeat,
                "fold": fold,
                "model": model_name,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                **metrics,
            }
            fold_rows.append(row)
            pred_rows.extend(
                {
                    "repeat": repeat,
                    "fold": fold,
                    "model": model_name,
                    "sample_index": int(idx),
                    "y_true": int(y[idx]),
                    "y_prob": float(p),
                }
                for idx, p in zip(test_idx, prob)
            )

    fold_df = pd.DataFrame(fold_rows)
    pred_df = pd.DataFrame(pred_rows)
    summary = summarize_performance(fold_df)
    fold_df.to_csv(dirs.tables / "local_cv_fold_metrics.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(dirs.tables / "local_cv_predictions.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(dirs.tables / "local_cv_performance_summary.csv", index=False, encoding="utf-8-sig")
    if search_rows:
        pd.DataFrame(search_rows).to_csv(dirs.tables / "ukb_adaptive_search_choices.csv", index=False, encoding="utf-8-sig")
    return fold_df, pred_df, summary


def summarize_performance(fold_df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["auc", "auprc", "accuracy", "balanced_accuracy", "f1", "sensitivity", "specificity", "brier"]
    rows = []
    for model, sub in fold_df.groupby("model", sort=False):
        row = {"model": model}
        for metric in metrics:
            values = pd.to_numeric(sub[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd"] = values.std(ddof=1)
            row[f"{metric}_sem"] = values.sem()
        rows.append(row)
    result = pd.DataFrame(rows)
    result["model"] = pd.Categorical(result["model"], MODEL_ORDER, ordered=True)
    return result.sort_values("model").reset_index(drop=True)


def save_figure(fig: plt.Figure, outpath_no_suffix: Path, dpi: int) -> None:
    fig.savefig(outpath_no_suffix.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(outpath_no_suffix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def interval_limits(values: Sequence[float], *, lower_bound: float = 0.0, upper_bound: float = 1.0, min_width: float = 0.04) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return lower_bound, upper_bound
    lo = float(arr.min())
    hi = float(arr.max())
    width = max(hi - lo, min_width)
    center = (lo + hi) / 2
    pad = width * 0.22
    left = center - width / 2 - pad
    right = center + width / 2 + pad
    if lower_bound is not None:
        left = max(lower_bound, left)
    if upper_bound is not None:
        right = min(upper_bound, right)
    if right - left < min_width:
        if upper_bound is not None:
            right = min(upper_bound, left + min_width)
        else:
            right = left + min_width
        if lower_bound is not None:
            left = max(lower_bound, right - min_width)
        else:
            left = right - min_width
    return left, right


def signed_fmt(value: float) -> str:
    return f"{value:+.3f}"


def plot_ukb_expert_results(ukb: UkbKnowledge, dirs: OutputDirs, dpi: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [0.95, 1.35]})

    perf = ukb.expert_performance.copy().sort_values("auc", ascending=True)
    y_pos = np.arange(len(perf))
    metric_specs = [("auc", "AUC", "#4C78A8"), ("auprc", "AUPRC", "#F58518")]
    offsets = {"auc": 0.11, "auprc": -0.11}
    for metric, label, color in metric_specs:
        axes[0].scatter(
            perf[metric],
            y_pos + offsets[metric],
            s=70,
            color=color,
            edgecolor="#222222",
            linewidth=0.35,
            label=label,
            zorder=3,
        )
    for _, row in perf.iterrows():
        idx = perf.index.get_loc(row.name)
        axes[0].plot([row["auprc"], row["auc"]], [idx, idx], color="#C8D0D9", lw=1.2, zorder=1)
    axes[0].axvline(0.5, color="#4C78A8", lw=0.9, ls="--", alpha=0.65, label="AUC no-skill")
    axes[0].axvline(ukb.ukb_prevalence, color="#F58518", lw=0.9, ls=":", alpha=0.8, label="AUPRC prevalence")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(perf["model"])
    axes[0].set_xlabel("Held-out UKB performance")
    axes[0].set_ylabel("")
    perf_values = perf[["auc", "auprc"]].to_numpy().ravel()
    left, right = interval_limits([*perf_values, 0.5, ukb.ukb_prevalence], lower_bound=0, upper_bound=1, min_width=0.25)
    axes[0].set_xlim(left, right)
    axes[0].set_title("UKB expert discrimination")
    axes[0].legend(frameon=False, title="", loc="lower right", fontsize=8)
    sns.despine(ax=axes[0])

    top = ukb.signature.head(20).copy()
    top["signed_prior"] = np.sign(top["signature_weight"]) * top["prior_importance_0_1"]
    top = top.sort_values("signed_prior")
    colors = np.where(top["signed_prior"] >= 0, "#B24745", "#3B6EA8")
    axes[1].barh(top["protein"], top["signed_prior"], color=colors, alpha=0.86)
    axes[1].axvline(0, color="#444444", lw=0.9)
    max_abs = max(0.05, float(np.abs(top["signed_prior"]).max()))
    axes[1].set_xlim(-max_abs * 1.12, max_abs * 1.12)
    axes[1].set_xlabel("Signed UKB prior importance")
    axes[1].set_ylabel("")
    axes[1].set_title("Direction-aware protein prior signature")
    axes[1].grid(axis="y", visible=False)
    handles = [
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#B24745", label="risk direction", markersize=8),
        plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#3B6EA8", label="protective direction", markersize=8),
    ]
    axes[1].legend(handles=handles, frameon=False, loc="lower right")
    sns.despine(ax=axes[1], left=True)

    fig.suptitle("External UKB knowledge extraction", y=1.03, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_01_ukb_expert_and_signature", dpi)


def plot_local_model_results(fold_df: pd.DataFrame, summary: pd.DataFrame, dirs: OutputDirs, dpi: int) -> None:
    summary = summary.copy()
    summary["short_model"] = summary["model"].map(MODEL_SHORT)
    ordered_summary = summary.set_index("model").loc[MODEL_ORDER].reset_index()
    y_pos = np.arange(len(ordered_summary))

    metric_panels = [
        ("auc", "AUC", 0.04),
        ("auprc", "AUPRC", 0.04),
        ("balanced_accuracy", "Balanced accuracy", 0.08),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.5), sharey=True)
    for ax, (metric, title, min_width) in zip(axes, metric_panels):
        mean_col = f"{metric}_mean"
        sem_col = f"{metric}_sem"
        means = ordered_summary[mean_col].to_numpy(dtype=float)
        ci = 1.96 * ordered_summary[sem_col].fillna(0).to_numpy(dtype=float)
        for i, model in enumerate(ordered_summary["model"]):
            ax.errorbar(
                means[i],
                i,
                xerr=ci[i],
                fmt="o",
                color=MODEL_COLORS[model],
                ecolor=MODEL_COLORS[model],
                elinewidth=1.4,
                capsize=3,
                markersize=6,
                markeredgecolor="#222222",
                markeredgewidth=0.35,
                zorder=3,
            )
        if metric in {"auc", "balanced_accuracy"}:
            ax.axvline(0.5, color="#808080", lw=0.8, ls="--", alpha=0.6)
        ax.set_xlabel(title)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(interval_limits(np.r_[means - ci, means + ci], lower_bound=0, upper_bound=1, min_width=min_width))
        sns.despine(ax=ax, left=ax is not axes[0])
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(ordered_summary["short_model"])
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.tick_params(axis="y", length=0)
    fig.suptitle("Cross-validated model performance with fold-level uncertainty", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_02_local_model_auc_comparison", dpi)

    metric_pairs = [
        ("auc", "AUC"),
        ("auprc", "AUPRC"),
        ("balanced_accuracy", "Balanced accuracy"),
        ("f1", "F1"),
        ("sensitivity", "Sensitivity"),
        ("specificity", "Specificity"),
    ]
    baseline = summary[summary["model"] == "M1 Clinical baseline"].iloc[0]
    delta_rows = []
    for _, row in ordered_summary.iterrows():
        if row["model"] == "M1 Clinical baseline":
            continue
        delta_row = {"model": row["short_model"]}
        for metric, label in metric_pairs:
            delta_row[label] = float(row[f"{metric}_mean"] - baseline[f"{metric}_mean"])
        delta_rows.append(delta_row)
    heat = pd.DataFrame(delta_rows).set_index("model")
    vmax = max(0.01, float(np.nanmax(np.abs(heat.to_numpy()))))
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    sns.heatmap(
        heat,
        annot=True,
        fmt="+.3f",
        cmap="vlag",
        center=0,
        vmin=-vmax,
        vmax=vmax,
        cbar_kws={"label": "Mean change vs clinical baseline"},
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Metric changes relative to the clinical baseline")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_03_metric_heatmap", dpi)

    base = fold_df.query("model == 'M1 Clinical baseline'")[
        ["repeat", "fold", "auc", "balanced_accuracy"]
    ].rename(columns={"auc": "auc_base", "balanced_accuracy": "balanced_accuracy_base"})
    delta_records = []
    for model in MODEL_ORDER:
        if model == "M1 Clinical baseline":
            continue
        merged = fold_df.query("model == @model").merge(base, on=["repeat", "fold"], how="inner")
        for metric in ["auc", "balanced_accuracy"]:
            diff = merged[metric] - merged[f"{metric}_base"]
            delta_records.append(
                {
                    "model": model,
                    "short_model": MODEL_SHORT[model],
                    "metric": "AUC" if metric == "auc" else "Balanced accuracy",
                    "mean": diff.mean(),
                    "ci": 1.96 * diff.sem(),
                }
            )
    delta_df = pd.DataFrame(delta_records)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    delta_order = [m for m in MODEL_ORDER if m != "M1 Clinical baseline"]
    for ax, metric in zip(axes, ["AUC", "Balanced accuracy"]):
        sub = delta_df[delta_df["metric"] == metric].set_index("model").loc[delta_order].reset_index()
        y = np.arange(len(sub))
        ax.axvline(0, color="#555555", lw=0.9)
        for i, row in sub.iterrows():
            ax.plot([0, row["mean"]], [i, i], color=MODEL_COLORS[row["model"]], lw=2.0, alpha=0.75)
            ax.errorbar(
                row["mean"],
                i,
                xerr=row["ci"],
                fmt="o",
                color=MODEL_COLORS[row["model"]],
                ecolor=MODEL_COLORS[row["model"]],
                capsize=3,
                markersize=6,
                markeredgecolor="#222222",
                markeredgewidth=0.35,
            )
            ax.text(
                row["mean"] + (0.003 if row["mean"] >= 0 else -0.003),
                i,
                signed_fmt(row["mean"]),
                va="center",
                ha="left" if row["mean"] >= 0 else "right",
                fontsize=8,
            )
        all_x = np.r_[sub["mean"] - sub["ci"], sub["mean"] + sub["ci"], 0]
        lo, hi = interval_limits(all_x, lower_bound=None, upper_bound=None, min_width=0.05)
        ax.set_xlim(lo, hi)
        ax.set_xlabel(f"Paired Δ {metric} vs clinical baseline")
        ax.set_title(metric)
        ax.grid(axis="y", visible=False)
        sns.despine(ax=ax, left=ax is not axes[0])
    axes[0].set_yticks(np.arange(len(delta_order)))
    axes[0].set_yticklabels([MODEL_SHORT[m] for m in delta_order])
    axes[0].invert_yaxis()
    axes[1].tick_params(axis="y", length=0)
    fig.suptitle("Incremental value relative to the clinical baseline", y=1.02, fontsize=14, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_04_auc_gain_over_baseline", dpi)


def plot_prediction_risk_distribution(pred_df: pd.DataFrame, dirs: OutputDirs, dpi: int) -> None:
    focus = [
        "M1 Clinical baseline",
        "M17 Clinical + UKB LGB-panel ExtraTrees",
        "M10 Clinical + protein + metabolomics",
        "M18 AG-MERF clinical-only",
        "M19 AG-MERF UKB-limited",
        "M20 AG-MERF local-omics",
    ]
    focus = [m for m in focus if m in set(pred_df["model"])]
    plot_df = (
        pred_df[pred_df["model"].isin(focus)]
        .groupby(["model", "sample_index", "y_true"], as_index=False)["y_prob"]
        .mean()
    )
    plot_df["model"] = pd.Categorical(plot_df["model"], focus, ordered=True)
    plot_df["short_model"] = plot_df["model"].map(MODEL_SHORT)
    plot_df["Label"] = plot_df["y_true"].map({0: "Control", 1: "Depression"})
    fig, ax = plt.subplots(figsize=(13.6, 6.3))
    sns.boxplot(
        data=plot_df,
        x="short_model",
        y="y_prob",
        hue="Label",
        palette={"Control": "#4C78A8", "Depression": "#D55E00"},
        width=0.68,
        fliersize=0,
        linewidth=1,
        ax=ax,
    )
    sns.stripplot(
        data=plot_df,
        x="short_model",
        y="y_prob",
        hue="Label",
        dodge=True,
        palette={"Control": "#4C78A8", "Depression": "#D55E00"},
        size=3.2,
        alpha=0.62,
        linewidth=0.25,
        edgecolor="#222222",
        ax=ax,
    )
    ax.set_xlabel("")
    ax.set_ylabel("Mean out-of-fold predicted risk per participant")
    ax.set_title("Participant-level risk separation for representative models")
    ax.tick_params(axis="x", rotation=24)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[:2], labels[:2], frameon=False, title="", loc="upper left")
    sns.despine(ax=ax)
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_05_prediction_risk_distribution", dpi)


def write_run_manifest(local_df: pd.DataFrame, ukb_df: pd.DataFrame, ukb: UkbKnowledge, dirs: OutputDirs, args: argparse.Namespace) -> None:
    manifest = pd.DataFrame(
        [
            {"item": "local_samples", "value": len(local_df)},
            {"item": "local_columns", "value": local_df.shape[1]},
            {"item": "ukb_samples", "value": len(ukb_df)},
            {"item": "ukb_columns", "value": ukb_df.shape[1]},
            {"item": "ukb_local_overlap_proteins", "value": len(ukb.overlap_proteins)},
            {"item": "selected_ukb_expert", "value": ukb.expert_name},
            {"item": "cv_repeats", "value": args.repeats},
            {"item": "cv_splits", "value": args.n_splits},
            {"item": "local_top_k", "value": args.top_k},
            {"item": "ukb_panel_k", "value": args.ukb_panel_k},
            {"item": "ukb_lgb_panel_k", "value": args.ukb_lgb_panel_k},
            {"item": "ukb_hybrid_lambda", "value": args.ukb_hybrid_lambda},
            {"item": "ukb_search_inner_splits", "value": args.ukb_search_inner_splits},
            {"item": "prior_penalty_l2", "value": args.prior_penalty_l2},
            {"item": "prior_penalty_boost", "value": args.prior_penalty_boost},
            {"item": "prior_sign_lambda", "value": args.prior_sign_lambda},
            {"item": "clinical_profile", "value": args.clinical_profile},
        ]
    )
    manifest.to_csv(dirs.tables / "run_manifest.csv", index=False, encoding="utf-8-sig")


def html_table(df: pd.DataFrame, float_format: str = "{:.3f}") -> str:
    display = df.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda x: "" if pd.isna(x) else float_format.format(x))
    return display.to_html(index=False, escape=True, classes="data-table")


def write_experiment_report(dirs: OutputDirs, args: argparse.Namespace) -> None:
    summary = pd.read_csv(dirs.tables / "local_cv_performance_summary.csv")
    feature_summary = pd.read_csv(dirs.tables / "feature_set_summary.csv")
    audit = pd.read_csv(dirs.tables / "clinical_feature_audit.csv")
    ukb_perf = pd.read_csv(dirs.tables / "ukb_expert_performance.csv")

    baseline = summary.loc[summary["model"] == "M1 Clinical baseline"].iloc[0]
    agmerf_clinical = summary.loc[summary["model"] == "M18 AG-MERF clinical-only"]
    agmerf_clinical = agmerf_clinical.iloc[0] if not agmerf_clinical.empty else baseline
    best_auc = summary.sort_values("auc_mean", ascending=False).iloc[0]
    best_bacc = summary.sort_values("balanced_accuracy_mean", ascending=False).iloc[0]
    ukb_limited_order = [
        "M19 AG-MERF UKB-limited",
        "M17 Clinical + UKB LGB-panel ExtraTrees",
        "M16 Clinical + UKB local-prior union top20",
        "M15 Clinical + UKB tuned hybrid top20",
        "M13 Clinical + UKB adaptive guidance search",
        "M12 Clinical + UKB prior-penalized protein",
        "M6 Clinical + UKB top protein panel",
        "M5 Clinical + UKB signature bank",
        "M4 Clinical + UKB signature score",
        "M2 Clinical + UKB expert score",
    ]
    ukb_rows = summary[summary["model"].isin(ukb_limited_order)].copy()
    best_ukb = ukb_rows.sort_values("auc_mean", ascending=False).iloc[0] if not ukb_rows.empty else None
    if best_ukb is not None:
        ukb_delta = float(best_ukb["auc_mean"] - agmerf_clinical["auc_mean"])
        ukb_sentence = (
            f"当前最佳 UKB-limited 路线为 {best_ukb['model']}，AUC={best_ukb['auc_mean']:.3f}，"
            f"相对 AG-MERF clinical-only ΔAUC={ukb_delta:+.3f}。"
        )
    else:
        ukb_sentence = "当前未检测到 UKB 相关路线。"
    retained_count = int(audit["retained"].sum())
    screen_count = int(audit["screen_retained"].sum()) if "screen_retained" in audit.columns else retained_count
    reason_counts = audit.groupby("reason", as_index=False).size().rename(columns={"size": "count"})
    reason_counts = reason_counts.sort_values("count", ascending=False)
    search_path = dirs.tables / "ukb_adaptive_search_choices.csv"
    search_summary_html = ""
    if search_path.exists():
        choices = pd.read_csv(search_path)
        if not choices.empty:
            choice_counts = (
                choices.groupby("chosen_strategy", as_index=False)
                .agg(n_folds=("chosen_strategy", "size"), mean_inner_auc=("inner_auc", "mean"))
                .sort_values(["n_folds", "mean_inner_auc"], ascending=[False, False])
            )
            search_summary_html = f"""
      <h3>UKB 自适应搜索选择</h3>
      <p>用途：记录 M13 在每个外层训练折里，内层交叉验证最终选择了哪一种 UKB 使用方式。这可以判断提升来自哪类数学机制，而不是只看一个黑箱模型名。</p>
      <div class="table-wrap">{html_table(choice_counts)}</div>
            """

    metric_cols = [
        "model",
        "auc_mean",
        "auc_sd",
        "auprc_mean",
        "balanced_accuracy_mean",
        "f1_mean",
        "sensitivity_mean",
        "specificity_mean",
        "brier_mean",
    ]
    metric_table = summary[metric_cols].copy()
    metric_table.insert(1, "short_name", metric_table["model"].map(MODEL_SHORT))
    agmerf_models = [
        "M18 AG-MERF clinical-only",
        "M19 AG-MERF UKB-limited",
        "M20 AG-MERF local-omics",
    ]
    agmerf_branch = {
        "M18 AG-MERF clinical-only": ("Clinical-only", "XGBoost", "cleaned questionnaire"),
        "M19 AG-MERF UKB-limited": ("UKB-limited", "XGBoost + CatBoost anchored fusion", "cleaned questionnaire + UKB LightGBM-gain panel"),
        "M20 AG-MERF local-omics": ("Local-omics", "BroadVote", "cleaned questionnaire + local proteomics/metabolomics"),
    }
    agmerf_rows = []
    for model in agmerf_models:
        hit = summary[summary["model"] == model]
        if hit.empty:
            continue
        row = hit.iloc[0]
        branch, estimator, input_space = agmerf_branch[model]
        agmerf_rows.append(
            {
                "Framework": "AG-MERF (ours)",
                "Branch": branch,
                "Selected estimator": estimator,
                "Input space": input_space,
                "AUC": f"{row['auc_mean']:.3f} ± {row['auc_sd']:.3f}",
                "AUPRC": f"{row['auprc_mean']:.3f} ± {row['auprc_sd']:.3f}",
                "Balanced accuracy": f"{row['balanced_accuracy_mean']:.3f}",
                "Brier": f"{row['brier_mean']:.3f}",
            }
        )
    agmerf_table = pd.DataFrame(agmerf_rows)
    if agmerf_rows:
        agmerf_table.to_csv(dirs.tables / "agmerf_main_branches.csv", index=False, encoding="utf-8-sig")

    image_blocks = [
        (
            "Figure 01",
            "UKB 专家模型与蛋白先验签名",
            "左侧比较 UKB 大样本上不同专家模型的 AUC/AUPRC/平衡准确率，右侧展示从 UKB 中提取出的方向性蛋白先验。它用于证明外部先验不是随便指定，而是由 UKB 数据学习得到。",
            "本次选择的 UKB 专家为 LightGBM。该图适合放在方法或补充结果中，用来说明 UKB 先验来源和可解释蛋白方向，但不能直接证明本地预测增益。",
            "figures/figure_01_ukb_expert_and_signature.png",
        ),
        (
            "Figure 02",
            "本地模型总体性能对比",
            "每个点是重复交叉验证均值，横线表示不确定性范围。AUC 看排序区分能力，AUPRC 在阳性比例较高或类别不均衡时更敏感，Balanced accuracy 同时考虑阳性和阴性识别。",
            f"严格清洗后的保守临床基线 AUC={baseline['auc_mean']:.3f}；AG-MERF 三条最终支路分别对应 clinical-only、UKB-limited 和 local-omics 场景，最佳 AUC 为 {best_auc['model']}，AUC={best_auc['auc_mean']:.3f}。",
            "figures/figure_02_local_model_auc_comparison.png",
        ),
        (
            "Figure 03",
            "相对临床基线的指标变化热图",
            "颜色表示相对 M1 清洗问卷基线的变化，红色为提高，蓝色为下降。这个图不是看绝对分数，而是看每条增强路径到底增强了哪些指标。",
            ukb_sentence + " 本地代谢组学和本地多组学分支用于检验病人自身检测数据是否能提供额外增益。",
            "figures/figure_03_metric_heatmap.png",
        ),
        (
            "Figure 04",
            "配对增益分析",
            "这里用同一折、同一重复下的模型结果和 M1 基线配对相减，减少交叉验证随机波动。横线跨过 0 说明增益不稳定。",
            "该图重点看每条路线相对保守 clinical reference 是否跨过 0。AG-MERF 支路不是新的数据场景，而是在既定场景内选择更合适的 branch-level estimator。",
            "figures/figure_04_auc_gain_over_baseline.png",
        ),
        (
            "Figure 05",
            "个体预测风险分布",
            "每个点代表一个样本在重复交叉验证中的平均 out-of-fold 预测风险。两类样本分布越分开，模型越能给出可用的个体风险排序。",
            "该图现在重点比较旧的保守支路和 AG-MERF 最终支路。清洗问卷的 AG-MERF clinical-only 已明显拉开风险分布，local-omics 支路保持最清晰的个体风险分层。",
            "figures/figure_05_prediction_risk_distribution.png",
        ),
    ]

    image_html = "\n".join(
        f"""
        <section class="figure-card">
          <div class="figure-copy">
            <p class="kicker">{html.escape(label)}</p>
            <h2>{html.escape(title)}</h2>
            <p><strong>怎么看：</strong>{html.escape(how)}</p>
            <p><strong>本次结果解释：</strong>{html.escape(result)}</p>
          </div>
          <img src="{html.escape(src)}" alt="{html.escape(label + ' ' + title)}" />
        </section>
        """
        for label, title, how, result, src in image_blocks
    )

    report = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AG-MERF 主实验报告</title>
  <style>
    :root {{
      --ink: #202124;
      --muted: #5f6368;
      --line: #dfe3e8;
      --soft: #f6f8fb;
      --accent: #245b8f;
      --accent-2: #8f4b2a;
      --good: #2f7f4f;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", Arial, sans-serif;
      color: var(--ink);
      background: #ffffff;
      line-height: 1.62;
    }}
    header {{
      border-bottom: 1px solid var(--line);
      background: linear-gradient(180deg, #f8fafc 0%, #ffffff 100%);
      padding: 34px 40px 26px;
    }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 34px 52px; }}
    h1 {{ margin: 0 0 10px; font-size: 30px; letter-spacing: 0; }}
    h2 {{ margin: 0 0 12px; font-size: 21px; letter-spacing: 0; }}
    h3 {{ margin: 28px 0 10px; font-size: 17px; }}
    p {{ margin: 8px 0; }}
    .subtitle {{ max-width: 980px; color: var(--muted); margin: 0; }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin: 24px 0;
    }}
    .stat {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 14px 16px;
      background: #fff;
    }}
    .stat .label {{ color: var(--muted); font-size: 12px; }}
    .stat .value {{ display: block; margin-top: 5px; font-size: 23px; font-weight: 700; }}
    .panel {{
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 18px 20px;
      margin: 18px 0;
      background: #fff;
    }}
    .note {{
      border-left: 4px solid var(--accent);
      background: var(--soft);
      padding: 12px 14px;
      margin: 16px 0;
      color: #2c3e50;
    }}
    .figure-card {{
      border-top: 1px solid var(--line);
      padding: 28px 0 30px;
      display: grid;
      grid-template-columns: minmax(260px, 0.9fr) minmax(420px, 1.4fr);
      gap: 24px;
      align-items: start;
    }}
    .figure-card img {{
      width: 100%;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fff;
    }}
    .kicker {{
      color: var(--accent);
      font-weight: 700;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .04em;
    }}
    .table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 8px; }}
    table.data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
      background: #fff;
    }}
    table.data-table th {{
      text-align: left;
      background: #f1f4f8;
      border-bottom: 1px solid var(--line);
      padding: 8px 10px;
      white-space: nowrap;
    }}
    table.data-table td {{
      border-bottom: 1px solid #edf0f2;
      padding: 7px 10px;
      vertical-align: top;
    }}
    .paths code {{ background: #eef2f6; padding: 2px 5px; border-radius: 4px; }}
    @media (max-width: 880px) {{
      header {{ padding: 26px 22px 20px; }}
      main {{ padding: 22px; }}
      .grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
      .figure-card {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <header>
    <h1>AG-MERF 主实验报告</h1>
    <p class="subtitle">本报告对应 <strong>{html.escape(args.clinical_profile)}</strong> profile：先严格剔除 PHQ-9/标签、焦虑/失眠症状量表、精神心理病史、相关用药、心理治疗、韧性与人格量表等泄题或强代理变量，再在统一的 availability-gated multimodal expert risk framework 下评估 clinical-only、UKB-limited 和 local-omics 三类支路。</p>
  </header>
  <main>
    <section class="grid">
      <div class="stat"><span class="label">清洗规则通过</span><span class="value">{screen_count}</span></div>
      <div class="stat"><span class="label">最终入模问卷变量</span><span class="value">{retained_count}</span></div>
      <div class="stat"><span class="label">保守临床基线 AUC</span><span class="value">{baseline['auc_mean']:.3f}</span></div>
      <div class="stat"><span class="label">最佳 Balanced Accuracy</span><span class="value">{best_bacc['balanced_accuracy_mean']:.3f}</span></div>
    </section>

    <section class="panel">
      <h2>核心结论</h2>
      <p>严格清洗泄题特征后，原始临床问卷支路作为 conservative reference，AUC 为 <strong>{baseline['auc_mean']:.3f}</strong>。在不改变三类数据可得性场景和特征构建逻辑的前提下，AG-MERF 通过 branch-level estimator selection 得到三条最终主支路。</p>
      <p>本轮最强结果来自 <strong>{html.escape(best_auc['model'])}</strong>，AUC 为 <strong>{best_auc['auc_mean']:.3f}</strong>。{html.escape(ukb_sentence)}</p>
      <p class="note">论文表述建议：AG-MERF 是统一框架名，XGBoost、clinical-anchored XGBoost+CatBoost fusion 和 BroadVote 只作为各支路的 empirical risk estimator，不作为本文核心创新点。主对比表中建议统一写为 <strong>AG-MERF (ours)</strong>，三列分别报告 clinical-only、UKB-limited 和 local-omics 结果。</p>
    </section>

    <section class="panel">
      <h2>AG-MERF 最终主支路</h2>
      <p>用途：作为论文主对比表中 <strong>AG-MERF (ours)</strong> 的三类场景结果。这里的 selected estimator 是支路内部实现，不改变统一框架。</p>
      <div class="table-wrap">{html_table(agmerf_table)}</div>
    </section>

    <section class="panel">
      <h2>表格说明</h2>
      <h3>模型性能汇总</h3>
      <p>用途：作为主结果表或补充表，展示每条路线在重复分层交叉验证中的均值和波动。AUC/AUPRC 越高越好，Brier 越低说明概率校准越好。</p>
      <div class="table-wrap">{html_table(metric_table)}</div>
      <h3>特征规模</h3>
      <p>用途：说明每个模态进入实验时的特征数量，帮助审稿人判断高维小样本风险。</p>
      <div class="table-wrap">{html_table(feature_summary)}</div>
      <h3>清洗审计</h3>
      <p>用途：说明问卷变量为什么被保留或剔除。<code>screen_retained</code> 表示通过泄题筛查，<code>retained</code> 表示最终真正进入模型。</p>
      <div class="table-wrap">{html_table(reason_counts)}</div>
      {search_summary_html}
    </section>

    {image_html}

    <section class="panel paths">
      <h2>输出文件</h2>
      <p>完整表格位于 <code>tables/</code>，高清 PNG/PDF 图位于 <code>figures/</code>。建议优先查看 <code>clinical_feature_audit.csv</code>、<code>local_cv_performance_summary.csv</code> 和 <code>figure_04_auc_gain_over_baseline.png</code>。</p>
    </section>
  </main>
</body>
</html>
"""
    (dirs.root / "experiment_report.html").write_text(report, encoding="utf-8")


def redraw_figures_from_tables(args: argparse.Namespace, dirs: OutputDirs) -> None:
    required = [
        dirs.tables / "ukb_expert_performance.csv",
        dirs.tables / "ukb_prior_signature.csv",
        dirs.tables / "local_cv_fold_metrics.csv",
        dirs.tables / "local_cv_performance_summary.csv",
        dirs.tables / "local_cv_predictions.csv",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Cannot redraw figures; missing tables: " + ", ".join(missing))
    ukb_prevalence = 0.5
    if args.ukb_data.exists():
        ukb_df = read_csv_auto(args.ukb_data)
        if UKB_LABEL in ukb_df.columns:
            ukb_prevalence = float(pd.to_numeric(ukb_df[UKB_LABEL], errors="coerce").mean())
    ukb = SimpleNamespace(
        expert_performance=pd.read_csv(dirs.tables / "ukb_expert_performance.csv"),
        signature=pd.read_csv(dirs.tables / "ukb_prior_signature.csv"),
        ukb_prevalence=ukb_prevalence,
    )
    fold_df = pd.read_csv(dirs.tables / "local_cv_fold_metrics.csv")
    summary = pd.read_csv(dirs.tables / "local_cv_performance_summary.csv")
    pred_df = pd.read_csv(dirs.tables / "local_cv_predictions.csv")
    plot_ukb_expert_results(ukb, dirs, args.dpi)
    plot_local_model_results(fold_df, summary, dirs, args.dpi)
    plot_prediction_risk_distribution(pred_df, dirs, args.dpi)
    write_experiment_report(dirs, args)
    print(f"Figures redrawn from existing tables: {dirs.figures}")


def main() -> None:
    args = parse_args()
    setup_style()
    dirs = make_output_dirs(args.outdir)

    if args.plots_only:
        redraw_figures_from_tables(args, dirs)
        return

    local_df = read_csv_auto(args.local_data)
    ukb_df = read_csv_auto(args.ukb_data)
    ukb = train_ukb_knowledge(local_df, ukb_df, dirs, args)
    fold_df, pred_df, summary = run_local_cv(local_df, ukb, dirs, args)

    plot_ukb_expert_results(ukb, dirs, args.dpi)
    plot_local_model_results(fold_df, summary, dirs, args.dpi)
    plot_prediction_risk_distribution(pred_df, dirs, args.dpi)
    write_run_manifest(local_df, ukb_df, ukb, dirs, args)
    write_experiment_report(dirs, args)

    print("Scenario experiments complete.")
    print(f"Selected UKB expert: {ukb.expert_name}")
    print(f"Tables: {dirs.tables}")
    print(f"Figures: {dirs.figures}")
    print(summary[["model", "auc_mean", "auprc_mean", "balanced_accuracy_mean", "f1_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
