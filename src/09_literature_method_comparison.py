#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reproduce recent named depression-prediction methods on local data.

The comparison is organized by the same data-availability settings used in the
paper draft:
    1. cleaned clinical questionnaire only
    2. clinical + UKB-guided limited protein panel
    3. clinical + local omics

Example:
    conda run -n cancerdetection python src/09_literature_method_comparison.py
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import math
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import f_classif

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
except Exception:  # pragma: no cover
    TabNetClassifier = None

try:
    import torch
    import torch.nn as nn
except Exception:  # pragma: no cover
    torch = None
    nn = None

warnings.filterwarnings("ignore", category=UserWarning)


SCRIPT_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_ROOT.parent


def load_scenario_module():
    path = SCRIPT_ROOT / "02_scenario_experiments.py"
    spec = importlib.util.spec_from_file_location("scenario_experiments", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load scenario module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


scenario = load_scenario_module()


@dataclass
class Dirs:
    root: Path
    tables: Path
    figures: Path


METHOD_META: Dict[str, Dict[str, str]] = {
    "TabNet-SHAP": {
        "reference": "Predicting Depression Using Interpretable TabNet, Mathematics 2023",
        "source_url": "https://www.mdpi.com/2227-7390/11/14/3145",
        "core": "Attentive tabular deep learning model; SHAP used for interpretation in the source paper.",
    },
    "WRF": {
        "reference": "Detecting depression severity using weighted random forest and oxidative stress biomarkers, Scientific Reports 2024",
        "source_url": "https://www.nature.com/articles/s41598-024-67251-y",
        "core": "Class-weighted random forest for imbalanced depression prediction.",
    },
    "JointAE-classifier": {
        "reference": "Decoding depression with blood DNA methylation ML/DL, Translational Psychiatry 2024",
        "source_url": "https://www.nature.com/articles/s41398-024-02992-y",
        "core": "Joint autoencoder reconstruction and phenotype classification.",
    },
    "CrossAMF": {
        "reference": "Automatic depression prediction via CrossAMF, Computers and Electrical Engineering 2024",
        "source_url": "https://www.sciencedirect.com/science/article/abs/pii/S0045790624003410",
        "core": "Separate modality encoders followed by cross-modal attention fusion.",
    },
    "GCN-Attention": {
        "reference": "GCN with attention for MDD diagnosis using plasma biomarkers and neuroimaging, Journal of Affective Disorders 2024",
        "source_url": "https://www.sciencedirect.com/science/article/abs/pii/S0165032724008802",
        "core": "Feature-graph message passing with attention-weighted classification.",
    },
}


SETTING_ORDER = [
    "Clinical questionnaire only",
    "Clinical + UKB-guided panel",
    "Clinical + local omics",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run literature-method comparison experiments.")
    parser.add_argument("--local-data", type=Path, default=PROJECT_ROOT / "data" / "depression_data4_sheet1.csv")
    parser.add_argument(
        "--ukb-signature",
        type=Path,
        default=PROJECT_ROOT / "results" / "01_main_experiment" / "tables" / "ukb_prior_signature.csv",
    )
    parser.add_argument(
        "--main-summary",
        type=Path,
        default=PROJECT_ROOT / "results" / "01_main_experiment" / "tables" / "local_cv_performance_summary.csv",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=PROJECT_ROOT / "results" / "05_literature_comparison_2026-06-07",
    )
    parser.add_argument("--random-state", type=int, default=2026)
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--local-top-k", type=int, default=120)
    parser.add_argument("--ukb-panel-k", type=int, default=75)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--tabnet-epochs", type=int, default=80)
    parser.add_argument("--dpi", type=int, default=500)
    return parser.parse_args()


def make_dirs(root: Path) -> Dirs:
    tables = root / "tables"
    figures = root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return Dirs(root=root, tables=tables, figures=figures)


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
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


def repeated_splits(y: np.ndarray, n_splits: int, repeats: int, seed: int):
    for repeat in range(repeats):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(np.zeros_like(y), y)):
            yield repeat, fold, train_idx, test_idx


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


def summarize_metrics(fold_df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["auc", "auprc", "accuracy", "balanced_accuracy", "f1", "sensitivity", "specificity", "brier"]
    rows = []
    for (setting, method), sub in fold_df.groupby(["setting", "method"], sort=False):
        row = {"setting": setting, "method": method}
        for metric in metrics:
            values = pd.to_numeric(sub[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_sd"] = values.std(ddof=1)
            row[f"{metric}_sem"] = values.sem()
        row["n_folds"] = len(sub)
        rows.append(row)
    out = pd.DataFrame(rows)
    out["setting"] = pd.Categorical(out["setting"], SETTING_ORDER, ordered=True)
    return out.sort_values(["setting", "auc_mean"], ascending=[True, False]).reset_index(drop=True)


def build_inputs(local_df: pd.DataFrame, ukb_signature: pd.DataFrame, args: argparse.Namespace):
    modalities = scenario.infer_modalities(local_df)
    raw_clinical = [c for c in modalities["clinical"] if c in local_df.columns]
    clinical = [c for c in raw_clinical if scenario.clean_questionnaire_exclusion_reason(c) is None]
    clinical = scenario.usable_columns(local_df, clinical, min_nonmissing=0.8)
    proteins = scenario.usable_columns(local_df, modalities["proteomics"], min_nonmissing=0.8)
    metabolites = scenario.usable_columns(local_df, modalities["metabolomics"], min_nonmissing=0.8)

    lgb_ranked = ukb_signature.sort_values(["lightgbm_importance", "ukb_fdr_q"], ascending=[False, True])
    ukb_panel = [p for p in lgb_ranked["protein"].tolist() if p in proteins][: args.ukb_panel_k]

    clinical_df = scenario.numeric_matrix(local_df, clinical)
    ukb_df = pd.concat([clinical_df, scenario.numeric_matrix(local_df, ukb_panel)], axis=1)
    local_omics_df = pd.concat(
        [
            clinical_df,
            scenario.numeric_matrix(local_df, proteins),
            scenario.numeric_matrix(local_df, metabolites),
        ],
        axis=1,
    )
    y = pd.to_numeric(local_df[scenario.BINARY_LABEL], errors="coerce").astype(int).to_numpy()
    feature_meta = pd.DataFrame(
        [
            {"setting": "Clinical questionnaire only", "n_features": clinical_df.shape[1]},
            {"setting": "Clinical + UKB-guided panel", "n_features": ukb_df.shape[1]},
            {"setting": "Clinical + local omics", "n_features": local_omics_df.shape[1]},
            {"setting": "clinical_features", "n_features": len(clinical)},
            {"setting": "ukb_panel_proteins", "n_features": len(ukb_panel)},
            {"setting": "local_proteins", "n_features": len(proteins)},
            {"setting": "local_metabolites", "n_features": len(metabolites)},
        ]
    )
    modalities_by_feature = {}
    for c in clinical:
        modalities_by_feature[c] = "clinical"
    for c in ukb_panel:
        modalities_by_feature[c] = "ukb_panel"
    for c in proteins:
        modalities_by_feature[c] = "proteomics"
    for c in metabolites:
        modalities_by_feature[c] = "metabolomics"
    settings = {
        "Clinical questionnaire only": {"X": clinical_df, "top_k": 0, "methods": ["TabNet-SHAP", "WRF", "JointAE-classifier"]},
        "Clinical + UKB-guided panel": {"X": ukb_df, "top_k": 0, "methods": ["TabNet-SHAP", "WRF", "JointAE-classifier", "CrossAMF", "GCN-Attention"]},
        "Clinical + local omics": {"X": local_omics_df, "top_k": args.local_top_k, "methods": ["TabNet-SHAP", "WRF", "JointAE-classifier", "CrossAMF", "GCN-Attention"]},
    }
    return settings, y, feature_meta, modalities_by_feature


def transform_fold(
    X: pd.DataFrame,
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    top_k: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    X_num = scenario.numeric_matrix(X, X.columns)
    X_train_raw = X_num.iloc[train_idx].to_numpy(dtype=float)
    X_test_raw = X_num.iloc[test_idx].to_numpy(dtype=float)
    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(X_train_raw)
    X_test = imputer.transform(X_test_raw)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0, posinf=0.0, neginf=0.0)
    names = list(X.columns)

    keep = np.where(X_train.var(axis=0) > 1e-10)[0]
    X_train = X_train[:, keep]
    X_test = X_test[:, keep]
    names = [names[i] for i in keep]
    if top_k and X_train.shape[1] > top_k:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scores, _ = f_classif(X_train, y[train_idx])
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        chosen = np.argsort(scores)[::-1][:top_k]
        chosen = np.sort(chosen)
        X_train = X_train[:, chosen]
        X_test = X_test[:, chosen]
        names = [names[i] for i in chosen]
    return X_train, X_test, names


def class_pos_weight(y_train: np.ndarray) -> float:
    pos = max(1, int(np.sum(y_train == 1)))
    neg = max(1, int(np.sum(y_train == 0)))
    return neg / pos


def predict_wrf(X_train, y_train, X_test, seed: int) -> np.ndarray:
    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)[:, 1]


def predict_tabnet(X_train, y_train, X_test, seed: int, epochs: int) -> np.ndarray:
    if TabNetClassifier is None:
        raise RuntimeError("pytorch_tabnet is not installed.")
    model = TabNetClassifier(
        n_d=8,
        n_a=8,
        n_steps=3,
        gamma=1.3,
        lambda_sparse=1e-3,
        seed=seed,
        verbose=0,
        optimizer_params={"lr": 0.02},
        mask_type="entmax",
    )
    model.fit(
        X_train.astype(np.float32),
        y_train.astype(int),
        eval_set=[(X_train.astype(np.float32), y_train.astype(int))],
        max_epochs=epochs,
        patience=12,
        batch_size=16,
        virtual_batch_size=8,
        num_workers=0,
        drop_last=False,
    )
    return model.predict_proba(X_test.astype(np.float32))[:, 1]


class JointAEClassifier(nn.Module):
    def __init__(self, n_features: int, latent_dim: int = 12):
        super().__init__()
        hidden = max(16, min(64, n_features // 2))
        self.encoder = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(0.15), nn.Linear(hidden, latent_dim), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent_dim, hidden), nn.ReLU(), nn.Linear(hidden, n_features))
        self.classifier = nn.Linear(latent_dim, 1)

    def forward(self, x):
        z = self.encoder(x)
        recon = self.decoder(z)
        logits = self.classifier(z).squeeze(1)
        return logits, recon


def predict_jointae(X_train, y_train, X_test, seed: int, epochs: int) -> np.ndarray:
    if torch is None:
        raise RuntimeError("torch is not installed.")
    torch.manual_seed(seed)
    model = JointAEClassifier(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    x_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    x_te = torch.tensor(X_test, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(class_pos_weight(y_train), dtype=torch.float32))
    mse = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits, recon = model(x_t)
        loss = bce(logits, y_t) + 0.15 * mse(recon, x_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(x_te)[0]).cpu().numpy()
    return prob


class CrossModalAttentionNet(nn.Module):
    def __init__(self, input_dims: Sequence[int], embed_dim: int = 16):
        super().__init__()
        self.encoders = nn.ModuleList([nn.Sequential(nn.Linear(d, embed_dim), nn.ReLU(), nn.Dropout(0.10)) for d in input_dims])
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(embed_dim, 12), nn.ReLU(), nn.Linear(12, 1))

    def forward(self, blocks):
        tokens = torch.stack([enc(block) for enc, block in zip(self.encoders, blocks)], dim=1)
        attended, _ = self.attn(tokens, tokens, tokens)
        pooled = attended.mean(dim=1)
        return self.head(pooled).squeeze(1)


def modality_blocks(names: List[str], modalities_by_feature: Dict[str, str]) -> List[np.ndarray]:
    labels = [modalities_by_feature.get(name, "other") for name in names]
    order = []
    for label in labels:
        if label not in order:
            order.append(label)
    return [np.array([i for i, label in enumerate(labels) if label == group], dtype=int) for group in order]


def predict_crossamf(
    X_train,
    y_train,
    X_test,
    names: List[str],
    modalities_by_feature: Dict[str, str],
    seed: int,
    epochs: int,
) -> np.ndarray:
    if torch is None:
        raise RuntimeError("torch is not installed.")
    blocks = [idx for idx in modality_blocks(names, modalities_by_feature) if len(idx) > 0]
    if len(blocks) < 2:
        return predict_jointae(X_train, y_train, X_test, seed, epochs)
    torch.manual_seed(seed)
    model = CrossModalAttentionNet([len(idx) for idx in blocks])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    train_blocks = [torch.tensor(X_train[:, idx], dtype=torch.float32) for idx in blocks]
    test_blocks = [torch.tensor(X_test[:, idx], dtype=torch.float32) for idx in blocks]
    y_t = torch.tensor(y_train, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(class_pos_weight(y_train), dtype=torch.float32))
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(train_blocks)
        loss = bce(logits, y_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(test_blocks)).cpu().numpy()
    return prob


class FeatureGCNAttentionNet(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.gate = nn.Parameter(torch.zeros(n_features))
        self.fc1 = nn.Linear(n_features, 24)
        self.fc2 = nn.Linear(24, 1)

    def forward(self, x, adj):
        weights = torch.softmax(self.gate, dim=0)
        x_msg = torch.matmul(x, adj)
        x_att = x_msg * weights
        h = torch.relu(self.fc1(x_att))
        return self.fc2(h).squeeze(1)


def make_feature_graph(X_train: np.ndarray, top_neighbors: int = 6) -> np.ndarray:
    corr = np.corrcoef(X_train, rowvar=False)
    corr = np.nan_to_num(np.abs(corr), nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(corr, 0.0)
    adj = np.zeros_like(corr)
    k = min(top_neighbors, max(1, corr.shape[0] - 1))
    for i in range(corr.shape[0]):
        idx = np.argsort(corr[i])[::-1][:k]
        adj[i, idx] = corr[i, idx]
    adj = np.maximum(adj, adj.T)
    adj = adj + np.eye(adj.shape[0])
    row_sum = adj.sum(axis=1, keepdims=True) + 1e-8
    return adj / row_sum


def predict_gcn_attention(X_train, y_train, X_test, seed: int, epochs: int) -> np.ndarray:
    if torch is None:
        raise RuntimeError("torch is not installed.")
    torch.manual_seed(seed)
    adj = torch.tensor(make_feature_graph(X_train), dtype=torch.float32)
    model = FeatureGCNAttentionNet(X_train.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    x_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    x_te = torch.tensor(X_test, dtype=torch.float32)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(class_pos_weight(y_train), dtype=torch.float32))
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        logits = model(x_t, adj)
        loss = bce(logits, y_t)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(x_te, adj)).cpu().numpy()
    return prob


def predict_method(
    method: str,
    X_train,
    y_train,
    X_test,
    names: List[str],
    modalities_by_feature: Dict[str, str],
    seed: int,
    args: argparse.Namespace,
) -> np.ndarray:
    if method == "TabNet-SHAP":
        return predict_tabnet(X_train, y_train, X_test, seed, args.tabnet_epochs)
    if method == "WRF":
        return predict_wrf(X_train, y_train, X_test, seed)
    if method == "JointAE-classifier":
        return predict_jointae(X_train, y_train, X_test, seed, args.epochs)
    if method == "CrossAMF":
        return predict_crossamf(X_train, y_train, X_test, names, modalities_by_feature, seed, args.epochs)
    if method == "GCN-Attention":
        return predict_gcn_attention(X_train, y_train, X_test, seed, args.epochs)
    raise KeyError(method)


def run_cv(settings, y, modalities_by_feature, args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame]:
    fold_rows = []
    pred_rows = []
    for repeat, fold, train_idx, test_idx in repeated_splits(y, args.n_splits, args.repeats, args.random_state):
        seed = args.random_state + repeat * 100 + fold
        for setting, spec in settings.items():
            X = spec["X"]
            X_train, X_test, names = transform_fold(X, y, train_idx, test_idx, int(spec["top_k"]))
            for method in spec["methods"]:
                prob = predict_method(method, X_train, y[train_idx], X_test, names, modalities_by_feature, seed, args)
                metrics = metric_dict(y[test_idx], prob)
                fold_rows.append(
                    {
                        "setting": setting,
                        "method": method,
                        "repeat": repeat,
                        "fold": fold,
                        "n_train": len(train_idx),
                        "n_test": len(test_idx),
                        "n_features_selected": len(names),
                        **metrics,
                    }
                )
                for local_idx, p in zip(test_idx, prob):
                    pred_rows.append(
                        {
                            "setting": setting,
                            "method": method,
                            "repeat": repeat,
                            "fold": fold,
                            "sample_index": int(local_idx),
                            "y_true": int(y[local_idx]),
                            "y_prob": float(p),
                        }
                    )
    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)


def add_ours_rows(summary: pd.DataFrame, main_summary_path: Path) -> pd.DataFrame:
    if not main_summary_path.exists():
        return summary
    main = pd.read_csv(main_summary_path)
    mapping = [
        ("Clinical questionnaire only", "AG-MERF (ours)", "M18 AG-MERF clinical-only"),
        ("Clinical + UKB-guided panel", "AG-MERF (ours)", "M19 AG-MERF UKB-limited"),
        ("Clinical + local omics", "AG-MERF (ours)", "M20 AG-MERF local-omics"),
    ]
    rows = []
    for setting, method, source_model in mapping:
        hit = main.loc[main["model"] == source_model]
        if hit.empty:
            continue
        row = {"setting": setting, "method": method, "n_folds": np.nan}
        for col in main.columns:
            if col.endswith("_mean") or col.endswith("_sd") or col.endswith("_sem"):
                row[col] = float(hit.iloc[0][col])
        rows.append(row)
    if not rows:
        return summary
    out = pd.concat([summary, pd.DataFrame(rows)], axis=0, ignore_index=True)
    out["setting"] = pd.Categorical(out["setting"], SETTING_ORDER, ordered=True)
    return out.sort_values(["setting", "auc_mean"], ascending=[True, False]).reset_index(drop=True)


def write_method_table(dirs: Dirs) -> None:
    rows = []
    for method, meta in METHOD_META.items():
        rows.append({"method": method, **meta})
    pd.DataFrame(rows).to_csv(dirs.tables / "literature_method_definitions.csv", index=False, encoding="utf-8-sig")


def plot_auc(summary: pd.DataFrame, dirs: Dirs, dpi: int) -> None:
    plot_df = summary.copy()
    plot_df["label"] = plot_df["method"]
    plot_df["is_ours"] = plot_df["method"].str.startswith("Ours") | plot_df["method"].str.startswith("AG-MERF")
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), sharex=True)
    colors = {False: "#86A7C5", True: "#245B8F"}
    for ax, setting in zip(axes, SETTING_ORDER):
        sub = plot_df[plot_df["setting"] == setting].sort_values("auc_mean", ascending=True)
        ax.barh(np.arange(len(sub)), sub["auc_mean"], xerr=sub["auc_sd"], color=[colors[v] for v in sub["is_ours"]], alpha=0.92)
        ax.set_yticks(np.arange(len(sub)))
        ax.set_yticklabels(sub["label"], fontsize=8)
        ax.set_title(setting)
        ax.set_xlabel("AUC")
        ax.set_xlim(0.35, 1.02)
        for i, (_, row) in enumerate(sub.iterrows()):
            ax.text(float(row["auc_mean"]) + 0.012, i, f"{row['auc_mean']:.3f}", va="center", fontsize=7)
    fig.suptitle("Reproduced literature-method comparison by data-availability setting", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_01_auc_by_setting", dpi)


def plot_metric_heatmap(summary: pd.DataFrame, dirs: Dirs, dpi: int) -> None:
    metrics = ["auc_mean", "auprc_mean", "balanced_accuracy_mean", "f1_mean", "brier_mean"]
    labels = ["AUC", "AUPRC", "Balanced accuracy", "F1", "Brier\n(raw)"]
    plot_df = summary.copy()
    plot_df["row"] = plot_df["setting"].astype(str) + " | " + plot_df["method"]
    matrix = plot_df.set_index("row")[metrics]
    z = matrix.copy()
    z["brier_mean"] = 1 - z["brier_mean"]
    fig, ax = plt.subplots(figsize=(9.8, max(5.6, 0.34 * len(matrix))))
    sns.heatmap(
        z,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        annot=matrix.round(3),
        fmt="",
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"label": "Darker is better; Brier color = 1 - raw Brier"},
    )
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Multi-metric comparison of reproduced literature methods")
    fig.tight_layout()
    save_figure(fig, dirs.figures / "figure_02_metric_heatmap", dpi)


def write_html(summary: pd.DataFrame, dirs: Dirs, args: argparse.Namespace) -> None:
    display = summary.copy()
    for metric in ["auc", "auprc", "balanced_accuracy", "f1", "brier"]:
        display[metric] = display.apply(
            lambda r: f"{r[f'{metric}_mean']:.3f} ± {r[f'{metric}_sd']:.3f}"
            if pd.notna(r.get(f"{metric}_sd"))
            else f"{r[f'{metric}_mean']:.3f}",
            axis=1,
        )
    rows = []
    for setting in SETTING_ORDER:
        sub = display[display["setting"] == setting]
        rows.append(f"<tr class='section'><td colspan='7'>{html.escape(setting)}</td></tr>")
        for _, row in sub.iterrows():
            method = str(row["method"])
            rows.append(
                "<tr>"
                f"<td>{html.escape(method)}</td>"
                f"<td>{html.escape(METHOD_META.get(method, {}).get('reference', 'This study'))}</td>"
                f"<td>{html.escape(row['auc'])}</td>"
                f"<td>{html.escape(row['auprc'])}</td>"
                f"<td>{html.escape(row['balanced_accuracy'])}</td>"
                f"<td>{html.escape(row['f1'])}</td>"
                f"<td>{html.escape(row['brier'])}</td>"
                "</tr>"
            )
    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>文献方法复现实验对比</title>
  <style>
    body {{ margin:0; font-family:"Microsoft YaHei", Arial, sans-serif; color:#202124; line-height:1.68; background:#fff; }}
    header {{ padding:34px 42px 28px; background:#f8fafc; border-bottom:1px solid #dfe3e8; }}
    main {{ max-width:1180px; margin:0 auto; padding:28px 34px 58px; }}
    h1 {{ margin:0 0 8px; font-size:30px; }}
    h2 {{ margin:34px 0 12px; padding-bottom:8px; border-bottom:1px solid #dfe3e8; font-size:22px; }}
    p {{ color:#4f5661; margin:8px 0; }}
    code {{ background:#eef2f6; padding:2px 5px; border-radius:4px; }}
    .grid {{ display:grid; grid-template-columns:1fr 1fr; gap:16px; margin:16px 0; }}
    .card {{ border:1px solid #dfe3e8; border-radius:8px; padding:14px 16px; background:#fff; }}
    .card img {{ width:100%; border:1px solid #edf0f3; border-radius:6px; }}
    table {{ width:100%; border-collapse:collapse; margin-top:14px; font-size:14px; }}
    th, td {{ border-bottom:1px solid #dfe3e8; padding:9px 10px; text-align:left; vertical-align:top; }}
    th {{ background:#f3f6f9; color:#27364a; }}
    tr.section td {{ background:#eef4f9; color:#245b8f; font-weight:700; }}
    @media (max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} main {{ padding:24px; }} }}
  </style>
</head>
<body>
  <header>
    <h1>文献方法复现实验对比</h1>
    <p>将近年抑郁预测论文中的命名方法复现在本地数据上，并按临床问卷、UKB 有限蛋白面板、本地组学三类数据可得性场景分块比较。</p>
  </header>
  <main>
    <section>
      <h2>实验说明</h2>
      <p>本报告保留论文方法名称作为表格行名，例如 <code>TabNet-SHAP</code>、<code>WRF</code>、<code>JointAE-classifier</code>、<code>CrossAMF</code> 和 <code>GCN-Attention</code>。这些方法均使用同一份本地标签和对应场景的输入特征重新训练评估。</p>
      <p>当前运行参数：repeats={args.repeats}, folds={args.n_splits}, local_top_k={args.local_top_k}, ukb_panel_k={args.ukb_panel_k}。</p>
    </section>
    <section>
      <h2>结果图</h2>
      <div class="grid">
        <div class="card"><img src="figures/figure_01_auc_by_setting.png" alt="AUC comparison"></div>
        <div class="card"><img src="figures/figure_02_metric_heatmap.png" alt="Metric heatmap"></div>
      </div>
    </section>
    <section>
      <h2>主对比表</h2>
      <table>
        <thead><tr><th>Model / Method</th><th>Reference</th><th>AUC</th><th>AUPRC</th><th>Balanced accuracy</th><th>F1</th><th>Brier</th></tr></thead>
        <tbody>
          {''.join(rows)}
        </tbody>
      </table>
    </section>
  </main>
</body>
</html>"""
    (dirs.root / "literature_method_comparison_report.html").write_text(html_text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    setup_style()
    dirs = make_dirs(args.outdir)
    local_df = scenario.read_csv_auto(args.local_data)
    ukb_signature = pd.read_csv(args.ukb_signature)
    settings, y, feature_meta, modalities_by_feature = build_inputs(local_df, ukb_signature, args)
    feature_meta.to_csv(dirs.tables / "comparison_feature_sets.csv", index=False, encoding="utf-8-sig")
    write_method_table(dirs)
    fold_df, pred_df = run_cv(settings, y, modalities_by_feature, args)
    fold_df.to_csv(dirs.tables / "literature_method_fold_metrics.csv", index=False, encoding="utf-8-sig")
    pred_df.to_csv(dirs.tables / "literature_method_cv_predictions.csv", index=False, encoding="utf-8-sig")
    summary = summarize_metrics(fold_df)
    summary_with_ours = add_ours_rows(summary, args.main_summary)
    summary.to_csv(dirs.tables / "literature_method_cv_summary.csv", index=False, encoding="utf-8-sig")
    summary_with_ours.to_csv(dirs.tables / "literature_method_comparison_with_ours.csv", index=False, encoding="utf-8-sig")
    plot_auc(summary_with_ours, dirs, args.dpi)
    plot_metric_heatmap(summary_with_ours, dirs, args.dpi)
    write_html(summary_with_ours, dirs, args)
    print(f"Wrote literature comparison results to {dirs.root}")


if __name__ == "__main__":
    main()
