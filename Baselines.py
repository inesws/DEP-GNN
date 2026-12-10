"""Train reproducible logistic-regression and dense-GCN baselines.

The vector and graph datasets are never independently split: one persisted set
of subject indices is used by both pipelines and by every sparsity level.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from tqdm.auto import tqdm

sys.path.insert(0, "/home/isampaio/Desktop/Ines/DEPGNN/DEP-GNN/")

from utils.customDataset import BrainGraphDataset
from utils.model_utils import read_yaml

LOGGER = logging.getLogger("baselines")
SPLIT_REPEATS = 2
SPLIT_FOLDS = 5
LR_GRID = tuple([0.01, 0.1, 1.0, 10.0]) # tuple([0.01, 0.1, 1.0, 10.0]) #tuple(np.logspace(-4, 2, 7))


@dataclass(frozen=True)
class Splits:
    """Persisted train/test and repeated train/validation indices."""

    test_idx: np.ndarray
    folds: tuple[tuple[np.ndarray, np.ndarray], ...]
    subject_ids: tuple[str, ...]


def setup_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (including CUDA) RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _as_subject_id(value: Any) -> str:
    """Convert NumPy/HDF5 subject identifiers to comparable strings."""
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.generic):
        value = value.item()
    return str(value)


def _labels_from_graphs(dataset: BrainGraphDataset) -> np.ndarray:
    """Read graph labels in dataset order."""
    return np.asarray([int(dataset[i].y.item()) for i in range(len(dataset))])

def transform_labels(dataset: BrainGraphDataset, y: np.ndarray ) -> tuple[BrainGraphDataset, np.ndarray]:
    """Read graph labels in dataset order."""
    
    if np.array_equal(np.unique(y), np.array([1, 2])):
        y = y - 1

    graph_labels = _labels_from_graphs(dataset)

    def normalize_graph(data: Data) -> Data:
        """Apply the existing transform and normalize the graph label."""
        
        data.y = data.y.to(dtype=torch.long) - 1
        
        return data

    if np.array_equal(np.unique(graph_labels), np.array([1, 2])):
            dataset.transform = normalize_graph


    if not np.array_equal(_labels_from_graphs(dataset), y):
        raise ValueError("Graph labels were not normalized consistently")
    
    return dataset, y


def load_or_create_splits(
    labels: np.ndarray, subject_ids: Sequence[Any], split_path: Path, seed: int
) -> Splits:
    """Load persisted indices or create one stratified 80/20 split and 2x5 folds."""
    ids = tuple(_as_subject_id(x) for x in subject_ids)
    if split_path.exists():
        payload = json.loads(split_path.read_text())
        loaded_ids = tuple(payload["subject_ids"])
        if loaded_ids != ids:
            raise ValueError(f"Subject order differs from persisted split {split_path}")
        folds = tuple(
            (np.asarray(pair["train_idx"], dtype=int), np.asarray(pair["val_idx"], dtype=int))
            for pair in payload["folds"]
        )
        return Splits(np.asarray(payload["test_idx"], dtype=int), folds, ids)

    all_idx = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        all_idx, test_size=0.2, random_state=seed, stratify=labels
    )
    # The splitter returns positions into the 80% array; translate them back to
    # original subject indices before persisting.
    splitter = RepeatedStratifiedKFold(
        n_splits=SPLIT_FOLDS, n_repeats=SPLIT_REPEATS, random_state=seed
    )
    folds = tuple(
        (train_idx[tr].astype(int), train_idx[val].astype(int))
        for tr, val in splitter.split(train_idx, labels[train_idx])
    )
    split_path.parent.mkdir(parents=True, exist_ok=True)
    split_path.write_text(
        json.dumps(
            {
                "test_idx": test_idx.tolist(),
                "folds": [
                    {"train_idx": tr.tolist(), "val_idx": val.tolist()} for tr, val in folds
                ],
                "subject_ids": list(ids),
            },
            indent=2,
        )
    )
    return Splits(test_idx, folds, ids)


def metric_values(
    labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Return AUC and thresholded classification metrics."""
    try:
        auc = float(roc_auc_score(labels, scores))
    except ValueError:
        auc = float("nan")
    predictions = scores >= threshold
    return {
        "auc": auc,
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "threshold": float(threshold),
    }


def mean_std(values: Iterable[float]) -> dict[str, float]:
    """Summarize finite fold metrics."""
    array = np.asarray(list(values), dtype=float)
    return {"mean": float(np.nanmean(array)), "std": float(np.nanstd(array))}

def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising TPR - FPR. Fit on validation only."""
    fpr, tpr, thr = roc_curve(labels, scores)
    j = tpr - fpr
    best = thr[np.argmax(j)]
    return float(best) if np.isfinite(best) else 0.5   # roc_curve's first thr is +inf


def run_logistic_regression(
    X: np.ndarray, y: np.ndarray, splits: Splits, lr_l1: bool = False
) -> dict[str, Any]:
    """Tune and evaluate a leakage-free standardized logistic regression."""
    LOGGER.info(
        "Logistic regression: testing %d C values over %d CV folds",
        len(LR_GRID),
        len(splits.folds),
    )
    candidates: list[dict[str, Any]] = []
    for c_value in tqdm(LR_GRID, desc="LR hyperparameters", unit="C"):
        fold_metrics = []
        selected_features_by_fold: list[list[int]] = []
        selection_weights_by_fold: list[np.ndarray] = []
        selection_masks_by_fold: list[np.ndarray] = []
        for fold_train, fold_val in splits.folds:
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(
                            C=float(c_value),
                            max_iter=2000,
                            penalty="l1" if lr_l1 else "l2",
                            solver="liblinear",
                        ),
                    ),
                ]
            )
            model.fit(X[fold_train], y[fold_train])
            val_scores = model.predict_proba(X[fold_val])[:, 1]
            threshold = youden_threshold(y[fold_val], val_scores)
            if lr_l1:
                coefficients = np.asarray(model.named_steps["classifier"].coef_).reshape(-1)
                selection_mask = (coefficients != 0).astype(np.uint8)
                selection_weights_by_fold.append(coefficients.copy())
                selection_masks_by_fold.append(selection_mask)
                selected_features_by_fold.append(
                    np.flatnonzero(selection_mask).astype(int).tolist()
                )
            fold_metrics.append({
                **metric_values(y[fold_val], val_scores, threshold),
                "test": metric_values(
                    y[splits.test_idx],
                    model.predict_proba(X[splits.test_idx])[:, 1],
                    threshold,
                ),
            })
        candidates.append({
            "C": float(c_value),
            "folds": fold_metrics,
            "selected_features_by_fold": selected_features_by_fold,
            "selection_weights_by_fold": selection_weights_by_fold,
            "selection_masks_by_fold": selection_masks_by_fold,
        })
        LOGGER.info(
            "LR C=%g: mean CV AUC=%.4f, F1=%.4f, balanced accuracy=%.4f",
            c_value,
            np.nanmean([metric["auc"] for metric in fold_metrics]),
            np.nanmean([metric["f1"] for metric in fold_metrics]),
            np.nanmean([metric["balanced_accuracy"] for metric in fold_metrics]),
        )
    best = max(candidates, key=lambda item: np.nanmean([m["auc"] for m in item["folds"]]))
    LOGGER.info("LR best C=%g", best["C"])
    test_metrics = {
        metric: mean_std(fold["test"][metric] for fold in best["folds"])
        for metric in ("auc", "f1", "balanced_accuracy")
    }
    LOGGER.info(
        "LR test AUC=%.4f +/- %.4f, F1=%.4f +/- %.4f, "
        "balanced accuracy=%.4f +/- %.4f",
        test_metrics["auc"]["mean"],
        test_metrics["auc"]["std"],
        test_metrics["f1"]["mean"],
        test_metrics["f1"]["std"],
        test_metrics["balanced_accuracy"]["mean"],
        test_metrics["balanced_accuracy"]["std"],
    )
    result: dict[str, Any] = {
        "best_hyperparameters": {
            "C": best["C"],
            "penalty": "l1" if lr_l1 else "l2",
        },
        "folds": best["folds"],
        "cv": {
            "auc": mean_std(m["auc"] for m in best["folds"]),
            "f1": mean_std(m["f1"] for m in best["folds"]),
            "balanced_accuracy": mean_std(m["balanced_accuracy"] for m in best["folds"]),
        },
        "test": test_metrics,
    }
    if lr_l1:
        selected_features_by_fold = best["selected_features_by_fold"]
        result["selection_artifacts"] = [
            {"weights": weights, "mask": mask}
            for weights, mask in zip(
                best["selection_weights_by_fold"],
                best["selection_masks_by_fold"],
            )
        ]
        selected_feature_percentages = [
            100.0 * len(features) / X.shape[1]
            for features in selected_features_by_fold
        ]
        result["selected_feature_percentage"] = {
            "by_fold": selected_feature_percentages,
            **mean_std(selected_feature_percentages),
        }
    return result


class DenseGCN(nn.Module):
    """Small dense (non-learned-sparsity) graph classifier."""

    def __init__(self, input_dim: int, hidden_dim: int, layers: int, dropout: float, use_edge_weight: bool):
        super().__init__()
        self.dropout = dropout
        self.use_edge_weight = use_edge_weight
        self.convs = nn.ModuleList(
            [GCNConv(input_dim, hidden_dim)]
            + [GCNConv(hidden_dim, hidden_dim) for _ in range(max(0, layers - 1))]
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, data: Data) -> torch.Tensor:
        edge_weight = None
        if self.use_edge_weight and getattr(data, "edge_attr", None) is not None:
            # GCNConv normalizes with degree^(-1/2); signed weights can create
            # negative degrees and NaN values, so retain magnitudes only.
            edge_weight = data.edge_attr.abs()
            if edge_weight.ndim > 1:
                edge_weight = edge_weight.squeeze(-1)
        x = data.x
        for conv in self.convs:
            x = F.relu(conv(x, data.edge_index, edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.classifier(global_mean_pool(x, data.batch))


def _loader(dataset: Any, indices: np.ndarray, batch_size: int, seed: int, shuffle: bool) -> DataLoader:
    """Create a deterministic PyG loader for a selected index array."""
    selected = dataset[indices.tolist()]
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(selected, batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_gcn_fold(
    dataset: BrainGraphDataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    input_dim: int,
    config: dict[str, Any],
    seed: int,
    test_idx: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, float], int]:
    """Train one fold with validation-AUC early stopping."""
    setup_seed(seed)
    model = DenseGCN(
        input_dim, int(config["hidden_dim"]), int(config.get("num_layers", 2)),
        float(config["dropout"]), bool(config["use_edge_weight"])
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]), weight_decay=float(config["weight_decay"]))
    criterion = nn.CrossEntropyLoss()
    train_loader = _loader(dataset, train_idx, int(config["batch_size"]), seed, True)
    val_loader = _loader(dataset, val_idx, int(config["batch_size"]), seed, False)
    test_loader = _loader(dataset, test_idx, int(config["batch_size"]), seed, False)
    best_auc, best_epoch, stale, best_state = -np.inf, 0, 0, None
    epoch_bar = tqdm(
        range(1, int(config["epochs"]) + 1),
        desc="GCN epochs",
        unit="epoch",
        leave=False,
    )
    for epoch in epoch_bar:
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch.y.view(-1))
            loss.backward()
            optimizer.step()
        metrics = evaluate_gcn(model, val_loader, device)
        epoch_bar.set_postfix(val_auc=f"{metrics['auc']:.4f}", val_f1=f"{metrics['f1']:.4f}")
        if metrics["auc"] > best_auc:
            best_auc, best_epoch, stale = metrics["auc"], epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= int(config["patience"]):
                LOGGER.info(
                    "GCN early stopping at epoch %d (best epoch=%d, val AUC=%.4f)",
                    epoch,
                    best_epoch,
                    best_auc,
                )
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    val_labels, val_scores = predict_gcn(model, val_loader, device)
    test_labels, test_scores = predict_gcn(model, test_loader, device)
    threshold = youden_threshold(val_labels, val_scores)
    return (
        metric_values(val_labels, val_scores, threshold),
        metric_values(test_labels, test_scores, threshold),
        best_epoch,
    )


def predict_gcn(
    model: DenseGCN, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return labels and positive-class scores for a graph model."""
    model.eval()
    labels, scores = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch.to(device))
            labels.extend(batch.y.view(-1).cpu().numpy())
            scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.asarray(labels), np.asarray(scores)


def evaluate_gcn(model: DenseGCN, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Evaluate a graph model and return AUC/F1."""
    labels, scores = predict_gcn(model, loader, device)
    return metric_values(labels, scores, youden_threshold(labels, scores))


def config_grid(config_path: Path | None) -> list[dict[str, Any]]:
    """Normalize the repository YAML format into the GCN training settings."""
    raw = read_yaml(str(config_path)) if config_path else [{}]
    result = []
    for item in raw:
        result.append(
            {
                "hidden_dim": item.get("hidden_dim", 64),
                "num_layers": item.get("num_layers", 2),
                "dropout": item.get("dropout", 0.5),
                "lr": item.get("lr", 1e-3),
                "weight_decay": item.get("weight_decay", 1e-4),
                "batch_size": item.get("batch_size", 32),
                "epochs": item.get("epochs", 100),
                "patience": item.get("patience", 15),
                "use_edge_weight": item.get("use_edge_weight", item.get("edge_attr") is not None),
            }
        )
    return result


def run_gcn(
    dataset: BrainGraphDataset, splits: Splits, configs: list[dict[str, Any]],
    seed: int, device: torch.device,
) -> dict[str, Any]:
    """Tune GCN settings and evaluate every fold model on the held-out test set."""
    input_dim = int(dataset[0].x.shape[-1])
    candidates = []
    LOGGER.info(
        "GCN hyperparameter tuning: testing %d configurations over %d CV folds on %s",
        len(configs),
        len(splits.folds),
        device,
    )
    for config_number, config in enumerate(
        tqdm(configs, desc="GCN configurations", unit="config"), start=1
    ):
        LOGGER.info("GCN config %d/%d: %s", config_number, len(configs), config)
        fold_results, epochs = [], []
        fold_bar = tqdm(
            enumerate(splits.folds, start=1),
            total=len(splits.folds),
            desc=f"GCN config {config_number} folds",
            unit="fold",
            leave=False,
        )
        for fold_number, (train_idx, val_idx) in fold_bar:
            result, test_result, best_epoch = train_gcn_fold(
                dataset, train_idx, val_idx, input_dim, config,
                seed + fold_number, splits.test_idx, device,
            )
            result["test"] = test_result
            result["best_epoch"] = best_epoch
            fold_results.append(result)
            epochs.append(best_epoch)
            fold_bar.set_postfix(val_auc=f"{result['auc']:.4f}", val_f1=f"{result['f1']:.4f}")
        candidates.append({"config": config, "folds": fold_results, "epochs": epochs})
        LOGGER.info(
            "GCN config %d: mean CV AUC=%.4f, F1=%.4f, balanced accuracy=%.4f",
            config_number,
            np.nanmean([metric["auc"] for metric in fold_results]),
            np.nanmean([metric["f1"] for metric in fold_results]),
            np.nanmean([metric["balanced_accuracy"] for metric in fold_results]),
        )
    best = max(candidates, key=lambda item: np.nanmean([m["auc"] for m in item["folds"]]))
    LOGGER.info("GCN best configuration: %s", best["config"])
    LOGGER.info(
        "GCN CV best epoch: %.2f +/- %.2f",
        np.mean(best["epochs"]),
        np.std(best["epochs"]),
    )
    test = {
        metric: mean_std(fold["test"][metric] for fold in best["folds"])
        for metric in ("auc", "f1", "balanced_accuracy")
    }
    LOGGER.info(
        "GCN test AUC=%.4f +/- %.4f, F1=%.4f +/- %.4f, "
        "balanced accuracy=%.4f +/- %.4f",
        test["auc"]["mean"],
        test["auc"]["std"],
        test["f1"]["mean"],
        test["f1"]["std"],
        test["balanced_accuracy"]["mean"],
        test["balanced_accuracy"]["std"],
    )
    return {
        "best_hyperparameters": best["config"],
        "folds": best["folds"],
        "cv": {
            "auc": mean_std(m["auc"] for m in best["folds"]),
            "f1": mean_std(m["f1"] for m in best["folds"]),
            "balanced_accuracy": mean_std(m["balanced_accuracy"] for m in best["folds"]),
            "best_epoch": mean_std(m["best_epoch"] for m in best["folds"]),
        },
        "test": test,
    }


def check_alignment(dataset: BrainGraphDataset, vector_ids: Sequence[Any], vector_labels: np.ndarray) -> None:
    #"""Assert graph/vector order using HDF5 keys, with labels as a fallback."""
    #graph_ids = tuple(_as_subject_id(key) for key in dataset.graph_keys)
    #vector_ids_normalized = tuple(_as_subject_id(value) for value in vector_ids)
    graph_labels = _labels_from_graphs(dataset)
    #if graph_ids != vector_ids_normalized:
    #    if len(graph_ids) != len(vector_ids_normalized) or not np.array_equal(graph_labels, vector_labels):
    #        raise ValueError("Graph and vector subject order/labels are not aligned")
    #    LOGGER.warning("No matching graph IDs; accepted equal length and equal label order.")
    if not np.array_equal(graph_labels, vector_labels):
        raise ValueError("Graph and vector labels differ despite matching subject IDs")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=str, default='FluidIntelligence', help="task name for output directory: Sex ; FluidIntelligence")
    parser.add_argument("--sparsity", choices=("'full_NodeID', full", "top1", "top10", "top30", "top30masked"), default='full_l1_lr')
    parser.add_argument("--data_dir", type=str,
                        default='/mnt/datafast/ines/DEPGNN/')
    parser.add_argument("--dataset_name", type=str,
                        default='PearC_masked_EdgeW_PearC_Sp10_raw_CogFluidComp_AgeAdj_class') #CogFluidComp_AgeAdj_class
    parser.add_argument("--npz_path", type=str,
                        default='/mnt/datafast/ines/DEPGNN/fc_upper_triangle_sp_fully_connected_CogFluidComp_AgeAdj_class.npz') #10_CogFluidComp_AgeAdj_class, fc_upper_triangle_sp_fully_connected_Male
    parser.add_argument("--config", type=str, default='/home/isampaio/Desktop/Ines/DEPGNN/DEP-GNN/model_configs/baseline_gcn.yaml', help='model config files')
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", choices=("lr", "gcn", "both"), default="lr")
    parser.add_argument("--lr_l1", type=bool, default=True, help="use an L1-penalized logistic regression")
    parser.add_argument("--out_dir", default="results")
    return parser.parse_args()


def save_results(results: dict[str, Any], output_dir: Path) -> None:
    """Persist JSON, CSV, and per-fold L1 selection artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    lr_results = results.get("lr", {})
    selection_artifacts = lr_results.get("selection_artifacts", [])
    json_results = dict(results)
    if "lr" in json_results:
        json_results["lr"] = dict(lr_results)
        json_results["lr"].pop("selection_artifacts", None)
    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(json_results, indent=2, allow_nan=True))
    paths.append(results_path)

    row = {"sparsity": results["sparsity"]}
    for name in ("lr", "gcn"):
        if name in results:
            row[f"{name}_auc_mean"] = results[name]["cv"]["auc"]["mean"]
            row[f"{name}_auc_std"] = results[name]["cv"]["auc"]["std"]
            row[f"{name}_f1_mean"] = results[name]["cv"]["f1"]["mean"]
            row[f"{name}_f1_std"] = results[name]["cv"]["f1"]["std"]
            row[f"{name}_balanced_accuracy_mean"] = results[name]["cv"]["balanced_accuracy"]["mean"]
            row[f"{name}_balanced_accuracy_std"] = results[name]["cv"]["balanced_accuracy"]["std"]
            row[f"{name}_test_auc_mean"] = results[name]["test"]["auc"]["mean"]
            row[f"{name}_test_auc_std"] = results[name]["test"]["auc"]["std"]
            row[f"{name}_test_f1_mean"] = results[name]["test"]["f1"]["mean"]
            row[f"{name}_test_f1_std"] = results[name]["test"]["f1"]["std"]
            row[f"{name}_test_balanced_accuracy_mean"] = results[name]["test"]["balanced_accuracy"]["mean"]
            row[f"{name}_test_balanced_accuracy_std"] = results[name]["test"]["balanced_accuracy"]["std"]
            if "selected_feature_percentage" in results[name]:
                row[f"{name}_selected_features_pct_mean"] = results[name]["selected_feature_percentage"]["mean"]
                row[f"{name}_selected_features_pct_std"] = results[name]["selected_feature_percentage"]["std"]
            if "best_epoch" in results[name]["cv"]:
                row[f"{name}_best_epoch_mean"] = results[name]["cv"]["best_epoch"]["mean"]
                row[f"{name}_best_epoch_std"] = results[name]["cv"]["best_epoch"]["std"]

    csv_path = output_dir / "summary.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    paths.append(csv_path)

    for fold_index, artifact in enumerate(selection_artifacts):
        artifact_path = output_dir / f"lr_selection_fold_{fold_index}.npy"
        np.save(artifact_path, artifact, allow_pickle=True)
        paths.append(artifact_path)

    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise OSError(f"Result file was not written correctly: {path}")
        LOGGER.info("Saved results to %s", path.resolve())


def main() -> None:
    """Run selected baselines and write JSON/CSV results."""
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    setup_seed(args.seed)
    npz = np.load(args.npz_path, allow_pickle=True)
    X, y, subject_ids = np.asarray(npz["fc"]), np.asarray(npz["labels"]).astype(int), npz["subject_ids"]
    hdf5_path = os.path.join(args.data_dir, f"{args.dataset_name}.h5")
    dataset = BrainGraphDataset(root=Path(args.data_dir, f"{args.dataset_name}_Dataset"), hdf5_path=hdf5_path)
    if len(dataset) != len(X):
        raise ValueError("Graph and vector dataset lengths differ")
    check_alignment(dataset, subject_ids, y)
    dataset, y = transform_labels(dataset, y)
    split_file = Path("splits") / f"{args.task}_seed{args.seed}.json"
    splits = load_or_create_splits(y, subject_ids, split_file, args.seed)
    results: dict[str, Any] = {"task": args.task, "sparsity": args.sparsity, "seed": args.seed}
    if args.models in ("lr", "both"):
        results["lr"] = run_logistic_regression(X, y, splits, args.lr_l1)
    if args.models in ("gcn", "both"):
        results["gcn"] = run_gcn(dataset, splits, config_grid(Path(args.config) if args.config else None),
                                 args.seed, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    output_dir = (Path(args.out_dir) / args.task / args.sparsity).resolve()
    LOGGER.info("Output directory: %s", output_dir)
    save_results(results, output_dir)
    LOGGER.info("Final summary")
    LOGGER.info(
        "model | CV AUC (mean +/- std) | CV F1 (mean +/- std) | "
        "CV balanced accuracy (mean +/- std) | test AUC (mean +/- std) | "
        "test F1 (mean +/- std) | test balanced accuracy (mean +/- std)"
    )
    for name in ("lr", "gcn"):
        if name in results:
            cv_auc = results[name]["cv"]["auc"]
            cv_f1 = results[name]["cv"]["f1"]
            cv_balanced_accuracy = results[name]["cv"]["balanced_accuracy"]
            test = results[name]["test"]
            LOGGER.info(
                "%s | %.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f | "
                "%.4f +/- %.4f | %.4f +/- %.4f | %.4f +/- %.4f",
                name,
                cv_auc["mean"],
                cv_auc["std"],
                cv_f1["mean"],
                cv_f1["std"],
                cv_balanced_accuracy["mean"],
                cv_balanced_accuracy["std"],
                test["auc"]["mean"],
                test["auc"]["std"],
                test["f1"]["mean"],
                test["f1"]["std"],
                test["balanced_accuracy"]["mean"],
                test["balanced_accuracy"]["std"],
            )


if __name__ == "__main__":
    main()
