"""
mine_main.py — Train MoG (Mixture of Graphs) on BrainGraphDataset.

Supports both GCN and PNA backbones adapted for brain graph data loaded
from HDF5 via the custom BrainGraphDataset (PyG InMemoryDataset).

Usage examples:
    # GCN backbone (default)
    python mine_main.py \
        --dataset_name NodeID_EdgeW_PearC_Sp_fully_connected_raw_Sex \
        --data_dir /home/isampaio/Desktop/Ines/DEPGNN/Data/ \
        --k_list 0.20 0.10 0.01 \
        --epochs 100 \
        --batch_size 16 \
        --gnn_type gcn \
        --num_layers 3 \
        --emb_dim 128

    # PNA backbone
    python mine_main.py \
        --dataset_name NodeID_EdgeW_PearC_Sp_fully_connected_raw_Sex \
        --gnn_type pna \
        --num_layers 4 \
        --emb_dim 128
"""

from email import parser
import sys
import os
from pathlib import Path
import argparse
import time
import json
from xml.parsers.expat import model

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch import tensor
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)

# ── Add MoG directory to path ────────────────────────────────────────────
MOG_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MOG_DIR)
from gnn import DenseGCN, DenseGCNv1, DenseGCNv2, GCN, PNA  # noqa: E402  (graph classifiers)

# ── Add collab/ to path for MoE dependency ───────────────────────────────
COLLAB_DIR = os.path.join(MOG_DIR, "collab")
sys.path.insert(0, COLLAB_DIR)

from MoE import MoE  # noqa: E402  (sparsification learner)


# ── Add DEP-GNN/ to path for BrainGraphDataset ──────────────────────────────
sys.path.insert(1, '/home/isampaio/Desktop/Ines/DEPGNN/DEP-GNN/')

from utils.customDataset import BrainGraphDataset  # noqa: E402
import random


# ─────────────────────────────────────────────────────────────────────────────
# MoG Wrapper: Combines MoE learner + GCN/PNA graph classifier
# ─────────────────────────────────────────────────────────────────────────────
class MoG(torch.nn.Module):
    """
    Mixture of Graphs: MoE sparsification learner + GNN backbone.
    """
    def __init__(self, in_dim, out_channels, edge_dim, device, 
                 gnn_type='gcn', num_layers=4, emb_dim=80, drop_ratio=0.5,
                 hidden_spl=80, num_layers_spl=2, expert_select='softmax', lam=1e-2,
                 k_list=None, aggregators=None, scalers=None, deg=None, **kwargs):
        """
        Args:
            in_dim: Input feature dimension
            out_channels: Number of output classes
            edge_dim: Edge feature dimension
            device: Device to move model to
            gnn_type: 'gcn' or 'pna'
            num_layers: Number of GNN layers
            emb_dim: GNN embedding dimension
            drop_ratio: Dropout ratio
            hidden_spl: MoE hidden dimension
            num_layers_spl: MoE layers
            expert_select: MoE expert selection ('softmax', 'gumbel', etc)
            lam: MoE regularization weight
            k_list: Sparsification levels [0.1, 0.05, ...] (required)
            aggregators: PNA aggregators (for PNA)
            scalers: PNA scalers (for PNA)
            deg: Degree histogram (for PNA)
        """
        super(MoG, self).__init__()
        self.device = device
        
        if k_list is None:
            k_list = [0.20, 0.10, 0.01]
        if isinstance(k_list, list):
            k_list = torch.tensor(k_list, device=device)
        
        # MoE learner for topology sparsification
        self.learner = MoE(
            in_dim=in_dim,
            emb_dim=emb_dim,
            hidden_size=hidden_spl,
            num_experts=k_list.size(0) if isinstance(k_list, torch.Tensor) else len(k_list),
            nlayers=num_layers_spl,
            activation=torch.nn.ReLU(),
            k_list=k_list if isinstance(k_list, torch.Tensor) else torch.tensor(k_list, device=device),
            expert_select=expert_select,
            edge_dim=edge_dim,
            lam=lam
        )
        
        # GNN backbone
        if gnn_type == 'gcn':
            self.gnn = GCN(
                num_class=out_channels,
                num_layer=num_layers,
                input_dim=in_dim,
                emb_dim=emb_dim,
                drop_ratio=drop_ratio
            )
                # GNN backbone
        elif gnn_type == 'densegcn':
            self.gnn = DenseGCN(
                input_dim=in_dim,
                hidden_dim=emb_dim,
                layers=num_layers,
                dropout=drop_ratio,
            )
        elif gnn_type == 'densegcnv1':
            self.gnn = DenseGCNv1(
                input_dim=in_dim,
                hidden_dim=emb_dim,
                layers=num_layers,
                dropout=drop_ratio,
                num_class=out_channels,
            )

        elif gnn_type == 'densegcnv2':
            self.gnn = DenseGCNv2(
                input_dim=in_dim,
                hidden_dim=emb_dim,
                layers=num_layers,
                dropout=drop_ratio,
                num_class=out_channels,
            )
        elif gnn_type == 'pna':
            if deg is None:
                raise ValueError("PNA requires 'deg' parameter (degree histogram)")
            self.gnn = PNA(
                num_class=out_channels,
                num_layer=num_layers,
                input_dim=in_dim,
                emb_dim=emb_dim,
                aggregators=aggregators or ['mean', 'min', 'max', 'std'],
                scalers=scalers or ['identity', 'amplification', 'attenuation'],
                deg=deg,
                edge_dim=edge_dim,
                drop_ratio=drop_ratio
            )
        else:
            raise ValueError(f"Unknown gnn_type: {gnn_type}")
    
    def forward(self, data, mask):
        """Forward pass through GNN."""
        return self.gnn(data, mask)
    
    def reset_parameters(self):
        self.learner.reset_parameters()
        self.gnn.reset_parameters()


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def _labels_from_graphs(dataset):
    """Read graph labels in dataset order."""
    return np.asarray([int(dataset[i].y.item()) for i in range(len(dataset))])


def transform_labels(dataset, y):
    """Normalize binary labels from [1, 2] to [0, 1], matching Baselines."""
    if np.array_equal(np.unique(y), np.array([1, 2])):
        y = y - 1

    graph_labels = _labels_from_graphs(dataset)

    def normalize_graph(data: Data) -> Data:
        data.y = data.y.to(dtype=torch.long) - 1
        return data

    if np.array_equal(np.unique(graph_labels), np.array([1, 2])):
        dataset.transform = normalize_graph

    if not np.array_equal(_labels_from_graphs(dataset), y):
        raise ValueError("Graph labels were not normalized consistently")

    return dataset, y


def load_persisted_splits(dataset, task, seed, batch_size):
    """Build loaders from the persisted Baselines split for ``task``."""
    split_path = Path(__file__).resolve().parents[1] / "splits" / f"{task}_seed{seed}.json"
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file does not exist: {split_path}")

    payload = json.loads(split_path.read_text())

    test_idx = np.asarray(payload["test_idx"], dtype=int)
    test_loader = DataLoader(
        torch.utils.data.Subset(dataset, test_idx.tolist()),
        batch_size=batch_size,
        shuffle=False,
    )

    train_loaders = []
    val_loaders = []
    for fold in payload["folds"]:
        train_idx = np.asarray(fold["train_idx"], dtype=int)
        val_idx = np.asarray(fold["val_idx"], dtype=int)
        train_loaders.append(
            DataLoader(
                torch.utils.data.Subset(dataset, train_idx.tolist()),
                batch_size=batch_size,
                shuffle=True,
            )
        )
        val_loaders.append(
            DataLoader(
                torch.utils.data.Subset(dataset, val_idx.tolist()),
                batch_size=batch_size,
                shuffle=False,
            )
        )

    return train_loaders, val_loaders, test_loader

def youden_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising TPR - FPR. Fit on validation only."""
    fpr, tpr, thr = roc_curve(labels, scores)
    j = tpr - fpr
    best = thr[np.argmax(j)]
    return float(best) if np.isfinite(best) else 0.5   # roc_curve's first thr is +inf

# ─────────────────────────────────────────────────────────────────────────────
# Argument parser
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="MoG on BrainGraphDataset")

    # ── Data ─────────────────────────────────────────────────────────────
    parser.add_argument(
        "--dataset_name", type=str,
        default="PearC_EdgeW_PearC_Sp_fully_connected_raw_Sex",
        help="Name of the dataset (without .h5 extension).",
    )
    parser.add_argument(
        "--data_dir", type=str,
        default="/mnt/datafast/ines/DEPGNN/",
        help="Directory containing the .h5 file and *_Dataset folder.",
    )

    # ── Experiment ───────────────────────────────────────────────────────
    parser.add_argument(
        "--task",
        choices=["Sex", "FluidIntelligence"],
        default="Sex",
        help="Task selecting the persisted split file.",
    )
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200) #200
    parser.add_argument("--patience", type=int, default=20,
                        help="Stop after this many epochs without validation ROC-AUC improvement.")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)

    # ── Optimiser ────────────────────────────────────────────────────────
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--lr_decay_factor", type=float, default=0.5)
    parser.add_argument("--lr_decay_step", type=int, default=0, help="apply decay factor to the LR every N epochs; set 0 to disable.")

    # ── GNN backbone (GCN or PNA) ───────────────────────────────────────
    parser.add_argument("--gnn_type", type=str, default="densegcnv2",
                        choices=["densegcn", "densegcnv1", "densegcnv2", "gcn", "pna"],
                        help="GNN backbone: densegcn, densegcnv1, densegcnv2, gcn (default), or pna.")
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of GNN layers (paper default: 4 for graph classification).")
    parser.add_argument("--emb_dim", type=int, default=128,
                        help="Embedding dimension (paper default: 300 for graph classification).")
    parser.add_argument("--drop_ratio", type=float, default=0.7,
                        help="Dropout ratio in GCN layers.")
    parser.add_argument("--residual", action="store_true", default=False,
                        help="Enable residual connections in GCN layers.")
    parser.add_argument("--jk_mode", type=str, default="last", 
                        choices=["last", "sum"],
                        help="JK aggregation mode: 'last' or 'sum'.")
    parser.add_argument("--graph_pooling_type", type=str, default="mean",
                        choices=["mean", "sum", "max", "attention", "set2set"],
                        help="Graph-level pooling type.")
    parser.add_argument("--final_dropout", type=float, default=0.5,
                        help="Dropout before final classifier.")

    # ── SpLearner / MoE ─────────────────────────────────────────────────
    parser.add_argument("--hidden_spl", type=float, default=128,
                        help="Hidden dimension for SpLearner MLP.")
    parser.add_argument("--num_layers_spl", type=int, default=2,
                        help="Number of layers in SpLearner MLP.")
    parser.add_argument("--expert_select", type=int, default=2,
                        help="Top-k experts to select per node (paper: k=2).")
    parser.add_argument("--k_list", nargs="+", type=float,
                        default=[0.20, 0.10, 0.01], #[0.12, 0.08, 0.05]
                        help="Sparsity levels for experts (n sparsity levels per criterion). "
                             "Values are density levels (%% of edges to keep). "
                             "Default: [0.20, 0.10, 0.01] = 20%%, 10%%, 1%% density. "
                             "Other examples: [0.8, 0.5, 0.4], [0.6, 0.3, 0.2], [0.35, 0.1, 0.1]") 
    parser.add_argument("--lam", type=float, default=1e-2,
                        help="MoE loss scaling factor (paper default: 1e-2).")

    # ── Temperature annealing ────────────────────────────────────────────
    parser.add_argument("--temp_N", type=int, default=50)
    parser.add_argument("--temp_r", type=float, default=1e-3)

    # ── Edge features ────────────────────────────────────────────────────
    parser.add_argument(
        "--use_edge_attr", action="store_true", default=False,
        help="If set, pass the real edge_attr from the dataset to the "
             "SpLearner. Otherwise edge_attr is set to zeros (like collab).",
    )

    # ── Results ──────────────────────────────────────────────────────────
    parser.add_argument(
        "--results_dir", type=str,
        default="/home/isampaio/Desktop/Ines/DEPGNN/results",
        help="Root directory for task and MoG results.",
    )

    args = parser.parse_args()
    return args


# ─────────────────────────────────────────────────────────────────────────────
# Train / Eval helpers
# ─────────────────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, device, use_edge_attr, temp=0.05):
    model.train()
    total_loss = 0
    total_graphs = 0
    mask_one = 0
    mask_numel = 0

    for data in loader:
        data = data.to(device)
        if data.edge_attr is not None:
            data.edge_attr_fc = data.edge_attr.float().view(-1).clone()   # FC weights for the backbone
        optimizer.zero_grad()

        x = data.x.float()
        edge_index = data.edge_index

        # Edge features: use real ones or zeros
        if use_edge_attr and data.edge_attr is not None:
            edge_attr = data.edge_attr.float()
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
        else:
            edge_attr = torch.zeros(
                (edge_index.size(1), 1), device=device, dtype=torch.float
            )

        # Sparsification learner → mask
        model.learner.topo_val = None
        mask, add_loss = model.learner(
            x=x, edge_index=edge_index, temp=temp,
            edge_attr=edge_attr, training=True,
        )

        # ---- DEBUG: find the first non-finite value -----------------------
        def _bad(t): return not torch.isfinite(t).all()

        if _bad(mask) or _bad(add_loss):
            raise RuntimeError(
                f"[debug] learner: mask nan={torch.isnan(mask).sum().item()} "
                f"inf={torch.isinf(mask).sum().item()} min={mask.min().item()} "
                f"max={mask.max().item()} | add_loss={add_loss.item()} | temp={temp}")
        if (mask < 0).any():
            print(f"  [debug] negative mask values: min {mask.min().item():.4g}")
        # -------------------------------------------------------------------

        # Update data.edge_attr with the consistent edge_attr (important for PNA!)
        data.edge_attr = edge_attr
        
        # GNN forward
        out = model.gnn(data, mask)
        
        # -------------------------------------------------------------------
        if _bad(out):
            raise RuntimeError("[debug] GNN output non-finite while mask was finite")
        # -------------------------------------------------------------------

        loss = F.nll_loss(out, data.y.view(-1)) + add_loss * 1e-1
        loss.backward()
        
        # -------------------------------------------------------------------
        bad_grads = [n for n, p in model.named_parameters()
                     if p.grad is not None and _bad(p.grad)]
        if bad_grads:
            raise RuntimeError(f"[debug] non-finite gradients in: {bad_grads[:5]}")
        # -------------------------------------------------------------------

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        n = data.y.size(0)
        total_loss += loss.item() * n
        total_graphs += n
        mask_one += mask.nonzero().size(0)
        mask_numel+=mask.numel()
    sparsity = (mask_one/mask_numel) # this is density not sparsity  
    #print(torch.unique(mask)[:10], mask.min().item(), mask.max().item()) # to confirm is a binary mask
    #print("density:",sparsity)  

    return total_loss / total_graphs, sparsity


@torch.no_grad()
def eval_epoch(model, loader, device, use_edge_attr, temp=0.05, threshold=None):
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    mask_ones = 0
    mask_numel = 0
    
    all_probs = []
    all_targets = []

    for data in loader:
        data = data.to(device)
        if data.edge_attr is not None:
            data.edge_attr_fc = data.edge_attr.float().view(-1).clone()   # FC weights for the backbone

        x = data.x.float()
        edge_index = data.edge_index

        if use_edge_attr and data.edge_attr is not None:
            edge_attr = data.edge_attr.float()
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
        else:
            edge_attr = torch.zeros(
                (edge_index.size(1), 1), device=device, dtype=torch.float
            )

        model.learner.topo_val = None
        mask, add_loss = model.learner(
            x=x, edge_index=edge_index, temp=temp,
            edge_attr=edge_attr, training=True,
        ) # we keep training=True to get the gumbel softmax sampling for evaluation as in the original MoG code, but we don't update the weights

        # Update data.edge_attr with the consistent edge_attr (important for PNA!)
        data.edge_attr = edge_attr
        
        out = model.gnn(data, mask)
        loss = F.nll_loss(out, data.y.view(-1)) + add_loss * 1e-1
        n = data.y.size(0)
        total_loss += loss.item() * n

        total += n

        mask_ones += mask.sum().item()
        mask_numel += mask.numel()
        
        # Collect predictions and probabilities for metrics
        all_targets.extend(data.y.view(-1).cpu().numpy())
        # Get probabilities from log_softmax output
        probs = torch.exp(out).detach().cpu().numpy()
        all_probs.extend(probs)

    avg_loss = total_loss / total
    sparsity = mask_ones / mask_numel if mask_numel > 0 else 0.0
    
    # Compute additional metrics
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    # AUC-ROC and AUC-PR depend on number of classes
    num_classes = all_probs.shape[1] if len(all_probs.shape) > 1 else 1
    
    if num_classes == 2:
        # Binary classification: use class 1 probabilities
        scores = all_probs[:, 1]
        auc_roc = roc_auc_score(all_targets, scores)
        auc_pr = average_precision_score(all_targets, scores)
        if threshold is None:
            threshold = youden_threshold(all_targets, scores)
        all_preds = (scores >= threshold).astype(int)
    elif num_classes > 2:
        # Multiclass: compute one-vs-rest average
        auc_roc = roc_auc_score(all_targets, all_probs, multi_class='ovr', average='weighted', zero_division=0)
        auc_pr = average_precision_score(all_targets, all_probs, average='weighted', zero_division=0)
        all_preds = all_probs.argmax(axis=1)
    else:
        auc_roc = 0.0
        auc_pr = 0.0
        all_preds = np.zeros_like(all_targets)

    acc = float(np.mean(all_preds == all_targets))
    f1 = f1_score(all_targets, all_preds, zero_division=0)
    balanced_accuracy = balanced_accuracy_score(all_targets, all_preds)
    
    return (
        acc, avg_loss, sparsity, f1, balanced_accuracy, auc_roc, auc_pr,
        threshold,
    )


N_NODES = 379
TRIU = np.triu_indices(N_NODES, k=1)
E_UND = TRIU[0].size                                   # 71631, same edge order as the LR/top-k vectors
LOOKUP = -np.ones((N_NODES, N_NODES), dtype=np.int64)
LOOKUP[TRIU] = np.arange(E_UND)
LOOKUP[TRIU[1], TRIU[0]] = np.arange(E_UND)            # i→j and j→i map to the same undirected edge

@torch.no_grad()
def collect_masks_epoch(model, loader, device, use_edge_attr, temp):
    """
    Eval-mode MoG masks for every subject in `loader`.

    Returns:
        M    : bool  [n_subjects, 71631]  undirected edge kept (if either direction is kept)
        y    : int   [n_subjects]         label of each subject (same row order as M)
        dens : float [n_subjects]         directed density per subject (as MoG reports it)
    """
    model.eval()
    all_M, all_y, all_dens = [], [], []

    for data in loader:
        data = data.to(device)
        x = data.x.float()
        edge_index = data.edge_index

        # Edge features: same preprocessing as in training
        if use_edge_attr and data.edge_attr is not None:
            edge_attr = data.edge_attr.float()
            if edge_attr.dim() == 1:
                edge_attr = edge_attr.unsqueeze(-1)
        else:
            edge_attr = torch.zeros((edge_index.size(1), 1), device=device, dtype=torch.float)

        model.learner.topo_val = None
        mask, _ = model.learner(x=x, edge_index=edge_index, temp=temp,
                                edge_attr=edge_attr, training=False)

        kept = (mask.view(-1) != 0).cpu().numpy()             # edge present in message passing

        src, dst = edge_index
        g = data.batch[src]                                   # subject (graph) each edge belongs to
        ls = (src - data.ptr[g]).cpu().numpy()                # local node index 0..378
        ld = (dst - data.ptr[g]).cpu().numpy()
        g = g.cpu().numpy()

        und = LOOKUP[ls, ld]                                  # undirected edge id, -1 for self-loops
        sel = kept & (und >= 0)

        M = np.zeros((data.num_graphs, E_UND), dtype=bool)
        M[g[sel], und[sel]] = True

        all_M.append(M)
        all_y.append(data.y.view(-1).cpu().numpy())
        all_dens.append(np.bincount(g, weights=kept, minlength=data.num_graphs)
                        / np.bincount(g, minlength=data.num_graphs))

    return np.vstack(all_M), np.concatenate(all_y), np.concatenate(all_dens)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = (
        torch.device(f"cuda:{args.device}")
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Selected device: {device}")
    if device.type == "cuda":
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(device)}")

    # ── Load dataset ─────────────────────────────────────────────────────
    setup_seed(args.seed)

    hdf5_path = os.path.join(args.data_dir, f"{args.dataset_name}.h5")
    dataset_dir = os.path.join(args.data_dir, f"{args.dataset_name}_Dataset")
    dataset = BrainGraphDataset(
        root=Path(dataset_dir),
        hdf5_path=hdf5_path,
    )
    print(f"Dataset: {len(dataset)} graphs")

    dataset, _ = transform_labels(dataset, _labels_from_graphs(dataset))

    # Inspect first graph to determine dimensions
    sample = dataset[0]
    num_features = sample.x.size(1)

    # ── Load the persisted Baselines split ──────────────────────────────
    train_loaders, val_loaders, test_loader = load_persisted_splits(
        dataset, args.task, args.seed, args.batch_size
    )

    num_folds = len(train_loaders)
    print(f"  folds        : {num_folds}")
    print()

    # Determine num_classes from the full dataset (before splitting)
    all_labels = torch.tensor([dataset[i].y.item() if dataset[i].y.dim() == 0
                               else dataset[i].y[0].item()
                               for i in range(len(dataset))])
    num_classes = int(torch.unique(all_labels).numel())

    # Edge feature dimension
    if args.use_edge_attr and sample.edge_attr is not None:
        edge_dim = sample.edge_attr.size(-1) if sample.edge_attr.dim() > 1 else 1
    else:
        edge_dim = 1  # zeros placeholder

    print(f"  num_features : {num_features}")
    print(f"  num_classes  : {num_classes}")
    print(f"  edge_dim     : {edge_dim}")
    print(f"  use_edge_attr: {args.use_edge_attr}")
    print(f"  k_list       : {args.k_list}")
    print(f"  expert_select: {args.expert_select}")
    print()

    # Build args dict expected by MoG / MoE (unified interface)
    mog_args = {
        # SpLearner / MoE args
        "k_list": args.k_list,
        "hidden_spl": args.hidden_spl,
        "num_layers_spl": args.num_layers_spl,
        "expert_select": args.expert_select,
        "lam": args.lam,
        
        # GNN backbone args
        "gnn_type": args.gnn_type,
        "num_layers": args.num_layers,
        "emb_dim": args.emb_dim,
        "drop_ratio": args.drop_ratio,
    
        # Optional GCN/PNA advanced features
        "residual": args.residual,
        "jk_mode": args.jk_mode,
        "graph_pooling_type": args.graph_pooling_type,
        "final_dropout": args.final_dropout,
        
        # PNA-specific (for future)
        "aggregators": ['mean', 'min', 'max', 'std'],
        "scalers": ['identity', 'amplification', 'attenuation'],
        "deg": None,  # Will be computed if using PNA
    }

    # ── Training loop over folds ─────────────────────────────────────────
    level_tag = "_".join(f"{k:g}" for k in args.k_list)
    mog_results_dir = os.path.join(
        args.results_dir,
        args.task,
        "MoG",
        f"MoG_{args.gnn_type}_{level_tag}",
    )
    os.makedirs(mog_results_dir, exist_ok=True)

    all_val_accs = []
    all_test_accs = []
    all_best_epochs = []
    all_best_train_losses = []
    all_best_val_losses = []
    all_best_sparsities = []
    all_best_f1s = []
    all_best_balanced_accuracies = []
    all_best_auc_rocs = []
    all_best_auc_prs = []
    all_test_f1s = []
    all_test_balanced_accuracies = []
    all_test_auc_rocs = []
    all_test_auc_prs = []
    time_count = 0.0
    
    # Compute degree histogram for PNA if needed
    if args.gnn_type == 'pna':
        print(f"Computing degree histogram for PNA (from first fold's train data)...")
        from torch_geometric.utils import degree
        deg_list = []
        for batch in train_loaders[0]:
            batch = batch.to(device)
            row, col = batch.edge_index
            deg_list.append(degree(row, batch.num_nodes, dtype=torch.long))
        mog_args['deg'] = torch.cat(deg_list).unique()
        print(f"  degree computed: {len(mog_args['deg'])} unique values\n")

    for fold in range(num_folds):
        setup_seed(args.seed + fold)

        print(f"{'='*60}")
        print(f"Fold {fold + 1}/{num_folds}")
        print(f"{'='*60}")

        train_loader = train_loaders[fold]
        val_loader = val_loaders[fold]

        # ── Build model ─────────────────────────────────────────────────
        model = MoG(
            in_dim=num_features,
            out_channels=num_classes,
            edge_dim=edge_dim,
            device=device,
            gnn_type=mog_args['gnn_type'],
            num_layers=mog_args['num_layers'],
            emb_dim=mog_args['emb_dim'],
            drop_ratio=mog_args['drop_ratio'],
            hidden_spl=mog_args['hidden_spl'],
            num_layers_spl=mog_args['num_layers_spl'],
            expert_select=mog_args['expert_select'],
            lam=mog_args['lam'],
            k_list=mog_args['k_list'],
            aggregators=mog_args.get('aggregators'),
            scalers=mog_args.get('scalers'),
            deg=mog_args.get('deg')
        ).to(device)

        optimizer = Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

        best_val_acc = 0.0
        best_val_auc_roc = -float("inf")
        best_test_acc = 0.0
        best_train_loss = float('inf')
        best_val_loss = float('inf')
        best_sparsity = 0.0
        best_f1 = 0.0
        best_balanced_accuracy = 0.0
        best_auc_roc = 0.0
        best_auc_pr = 0.0
        best_test_f1 = 0.0
        best_test_balanced_accuracy = 0.0
        best_test_auc_roc = 0.0
        best_test_auc_pr = 0.0
        best_model_state = None
        best_temp = 0.05
        epochs_without_improvement = 0

        t_start = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            # Temperature annealing: start at 1.0, decay exponentially, floor at 0.05
            if (epoch - 1) % args.temp_N == 0:
                decay_temp = np.exp(-args.temp_r * epoch)
                temp = max(0.05, decay_temp)

            # LR decay (disabled when lr_decay_step <= 0)
            if args.lr_decay_step > 0 and epoch % args.lr_decay_step == 0:
                for pg in optimizer.param_groups:
                    pg["lr"] *= args.lr_decay_factor

            train_loss, sparsity = train_epoch(
                model, train_loader, optimizer, device, args.use_edge_attr, temp
            )
            (
                val_acc, val_loss, val_spar, val_f1, val_balanced_accuracy,
                val_auc_roc, val_auc_pr, val_threshold,
            ) = eval_epoch(
                model, val_loader, device, args.use_edge_attr, temp
            )
            (
                test_acc, test_loss, test_spar, test_f1, test_balanced_accuracy,
                test_auc_roc, test_auc_pr, _,
            ) = eval_epoch(
                model, test_loader, device, args.use_edge_attr, temp,
                threshold=val_threshold,
            )

            if best_model_state is None or val_auc_roc > best_val_auc_roc:
                best_epoch = epoch
                best_temp = temp
                best_model_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                epochs_without_improvement = 0
                best_val_acc = val_acc
                best_val_auc_roc = val_auc_roc
                best_test_acc = test_acc
                best_train_loss = train_loss
                best_val_loss = val_loss
                best_sparsity = val_spar
                best_f1 = val_f1
                best_balanced_accuracy = val_balanced_accuracy
                best_auc_roc = val_auc_roc
                best_auc_pr = val_auc_pr
                best_test_f1 = test_f1
                best_test_balanced_accuracy = test_balanced_accuracy
                best_test_auc_roc = test_auc_roc
                best_test_auc_pr = test_auc_pr
            else:
                epochs_without_improvement += 1

            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"  Epoch {epoch:3d} | "
                    f"TrLoss {train_loss:.4f} | "
                    f"VaLoss {val_loss:.4f} | "
                    f"Val ROC-AUC {val_auc_roc:.4f} | "
                    f"Val BA {val_balanced_accuracy:.4f}"
                )

            if epochs_without_improvement >= args.patience:
                print(
                    f"  Early stopping at epoch {epoch}: "
                    f"validation ROC-AUC did not improve for {args.patience} epochs."
                )
                break

        elapsed = time.perf_counter() - t_start
        print(
            f"  → Best Epoch {best_epoch:.1f} | "
            f"  → Best Val ROC-AUC {best_val_auc_roc:.4f} | "
            f"Test@BestValROC-AUC {best_test_acc:.4f} | "
            f"Best Sparsity {best_sparsity:.3f} | "
            f"Time {elapsed:.1f}s"
        )
        
        # ── Collect masks from best epoch for topology analysis ──────────
        if best_model_state is None:
            raise RuntimeError("No best model state was saved during training")
        model.load_state_dict(best_model_state)
        print(f"  Collecting masks from best epoch {int(best_epoch)}...")
        tr_M, tr_y, tr_d = collect_masks_epoch(model, train_loader, device, args.use_edge_attr, temp=best_temp)
        va_M, va_y, va_d = collect_masks_epoch(model, val_loader,   device, args.use_edge_attr, temp=best_temp)
        te_M, te_y, te_d = collect_masks_epoch(model, test_loader,  device, args.use_edge_attr, temp=best_temp)

        # Save masks to results directory
        fold_results_dir = os.path.join(mog_results_dir, f"fold_{fold + 1}")
        os.makedirs(fold_results_dir, exist_ok=True)

        np.savez_compressed(
            os.path.join(
                fold_results_dir,
                f"mog_masks_{args.task}_{level_tag}.npz",
            ),
            train_masks=np.packbits(tr_M, axis=1), train_y=tr_y, train_density=tr_d,
            val_masks=np.packbits(va_M, axis=1),   val_y=va_y,   val_density=va_d,
            test_masks=np.packbits(te_M, axis=1),  test_y=te_y,  test_density=te_d,
            n_edges=E_UND, k_list=np.asarray(args.k_list), temp=best_temp,
            best_epoch=best_epoch, fold=fold,
        )
        print(f"  undirected density  train {tr_M.mean():.4f}  val {va_M.mean():.4f}  test {te_M.mean():.4f}")

        #masks_save_dir = os.path.join(args.results_dir, f"masks_fold{fold + 1}")
        #os.makedirs(masks_save_dir, exist_ok=True)
        
        # # Save validation masks
        # val_masks_path = os.path.join(masks_save_dir, f"val_masks_epoch{int(best_epoch)}.pt")
        # torch.save({
        #     'val_masks': val_masks,
        #     'best_epoch': int(best_epoch),
        #     'best_val_acc': best_val_acc,
        #     'best_sparsity': best_sparsity,
        # }, val_masks_path)
        # print(f"  Saved validation masks to {val_masks_path}")
        
        # Save test masks
        #test_masks_path = os.path.join(masks_save_dir, f"test_masks_epoch{int(best_epoch)}.pt")
        #torch.save({
        #    'test_masks': test_masks,
        #    'best_epoch': int(best_epoch),
        #    'best_test_acc': best_test_acc,
        #    'best_sparsity': best_sparsity,
        #}, test_masks_path)
        #print(f"  Saved test masks to {test_masks_path}")
        
        all_val_accs.append(best_val_acc)
        all_test_accs.append(best_test_acc)
        all_best_epochs.append(int(best_epoch))
        all_best_train_losses.append(best_train_loss)
        all_best_val_losses.append(best_val_loss)
        all_best_sparsities.append(best_sparsity)
        all_best_f1s.append(best_f1)
        all_best_balanced_accuracies.append(best_balanced_accuracy)
        all_best_auc_rocs.append(best_auc_roc)
        all_best_auc_prs.append(best_auc_pr)
        all_test_f1s.append(best_test_f1)
        all_test_balanced_accuracies.append(best_test_balanced_accuracy)
        all_test_auc_rocs.append(best_test_auc_roc)
        all_test_auc_prs.append(best_test_auc_pr)
        time_count += elapsed

    # ── Summary ──────────────────────────────────────────────────────────
    val_accs_t = tensor(all_val_accs)
    test_accs_t = tensor(all_test_accs)
    train_losses_t = tensor(all_best_train_losses)
    val_losses_t = tensor(all_best_val_losses)
    sparsities_t = tensor(all_best_sparsities)
    val_f1s_t = tensor(all_best_f1s)
    val_balanced_accuracies_t = tensor(all_best_balanced_accuracies)
    val_auc_rocs_t = tensor(all_best_auc_rocs)
    val_auc_prs_t = tensor(all_best_auc_prs)
    test_f1s_t = tensor(all_test_f1s)
    test_balanced_accuracies_t = tensor(all_test_balanced_accuracies)
    test_auc_rocs_t = tensor(all_test_auc_rocs)
    test_auc_prs_t = tensor(all_test_auc_prs)
    
    # Find best fold by validation ROC-AUC.
    best_fold_idx = int(torch.argmax(val_auc_rocs_t).item())
    best_fold_sparsity = all_best_sparsities[best_fold_idx]
    
    print(f"\n{'='*60}")
    print(f"Final results over {num_folds} folds:")
    print(f"  Val  accuracy: {val_accs_t.mean():.4f} ± {val_accs_t.std():.4f}")
    print(f"  Test accuracy: {test_accs_t.mean():.4f} ± {test_accs_t.std():.4f}")
    print(f"  Val  F1-score: {val_f1s_t.mean():.4f} ± {val_f1s_t.std():.4f}")
    print(f"  Test F1-score: {test_f1s_t.mean():.4f} ± {test_f1s_t.std():.4f}")
    print(
        f"  Val  balanced accuracy: "
        f"{val_balanced_accuracies_t.mean():.4f} ± {val_balanced_accuracies_t.std():.4f}"
    )
    print(
        f"  Test balanced accuracy: "
        f"{test_balanced_accuracies_t.mean():.4f} ± {test_balanced_accuracies_t.std():.4f}"
    )
    print(f"  Val  AUC-ROC: {val_auc_rocs_t.mean():.4f} ± {val_auc_rocs_t.std():.4f}")
    print(f"  Test AUC-ROC: {test_auc_rocs_t.mean():.4f} ± {test_auc_rocs_t.std():.4f}")
    print(f"  Val  AUC-PR: {val_auc_prs_t.mean():.4f} ± {val_auc_prs_t.std():.4f}")
    print(f"  Test AUC-PR: {test_auc_prs_t.mean():.4f} ± {test_auc_prs_t.std():.4f}")
    print(f"  Best train loss: {train_losses_t.min():.4f} ± {train_losses_t.std():.4f}")
    print(f"  Best val loss: {val_losses_t.min():.4f} ± {val_losses_t.std():.4f}")
    print(f"  Best fold sparsity: {best_fold_sparsity:.4f} (fold {best_fold_idx + 1})")
    print(f"{'='*60}")

    # ── Save results to JSON ─────────────────────────────────────────────
    os.makedirs(args.results_dir, exist_ok=True)
    results = {
        "dataset_name": args.dataset_name,
        "task": args.task,
        "epochs": args.epochs,
        "k_list": args.k_list,
        "expert_select": args.expert_select,
        "num_layers": args.num_layers,
        "emb_dim": args.emb_dim,
        "hidden_spl": args.hidden_spl,
        "lr": args.lr,
        "use_edge_attr": args.use_edge_attr,
        "seed": args.seed,
        "time_minutes": time_count / 60,
        
        # Per-fold detailed results
        "per_fold_val_acc": all_val_accs,
        "per_fold_test_acc": all_test_accs,
        "per_fold_best_epoch": all_best_epochs,
        "per_fold_best_train_loss": all_best_train_losses,
        "per_fold_best_val_loss": all_best_val_losses,
        "per_fold_best_sparsity": all_best_sparsities,
        "per_fold_val_f1": all_best_f1s,
        "per_fold_test_f1": all_test_f1s,
        "per_fold_val_balanced_accuracy": all_best_balanced_accuracies,
        "per_fold_test_balanced_accuracy": all_test_balanced_accuracies,
        "per_fold_val_auc_roc": all_best_auc_rocs,
        "per_fold_test_auc_roc": all_test_auc_rocs,
        "per_fold_val_auc_pr": all_best_auc_prs,
        "per_fold_test_auc_pr": all_test_auc_prs,
        
        # Aggregated statistics for accuracy
        "val_acc_mean": val_accs_t.mean().item(),
        "val_acc_std": val_accs_t.std().item(),
        "test_acc_mean": test_accs_t.mean().item(),
        "test_acc_std": test_accs_t.std().item(),
        
        # Aggregated statistics for F1-score
        "val_f1_mean": val_f1s_t.mean().item(),
        "val_f1_std": val_f1s_t.std().item(),
        "test_f1_mean": test_f1s_t.mean().item(),
        "test_f1_std": test_f1s_t.std().item(),
        "val_balanced_accuracy_mean": val_balanced_accuracies_t.mean().item(),
        "val_balanced_accuracy_std": val_balanced_accuracies_t.std().item(),
        "test_balanced_accuracy_mean": test_balanced_accuracies_t.mean().item(),
        "test_balanced_accuracy_std": test_balanced_accuracies_t.std().item(),
        
        # Aggregated statistics for AUC-ROC
        "val_auc_roc_mean": val_auc_rocs_t.mean().item(),
        "val_auc_roc_std": val_auc_rocs_t.std().item(),
        "test_auc_roc_mean": test_auc_rocs_t.mean().item(),
        "test_auc_roc_std": test_auc_rocs_t.std().item(),
        
        # Aggregated statistics for AUC-PR
        "val_auc_pr_mean": val_auc_prs_t.mean().item(),
        "val_auc_pr_std": val_auc_prs_t.std().item(),
        "test_auc_pr_mean": test_auc_prs_t.mean().item(),
        "test_auc_pr_std": test_auc_prs_t.std().item(),
        
        # Aggregated statistics for loss
        "train_loss_mean": train_losses_t.mean().item(),
        "train_loss_std": train_losses_t.std().item(),
        "val_loss_mean": val_losses_t.mean().item(),
        "val_loss_std": val_losses_t.std().item(),
        "sparsity_mean": sparsities_t.mean().item(),
        "sparsity_std": sparsities_t.std().item(),
        
        # Best fold info
        "best_fold_index": best_fold_idx + 1,
        "best_fold_sparsity": best_fold_sparsity,
        
        "masks_info": f"Sparsification masks saved in {mog_results_dir}/fold_*/",
    }
    results_path = os.path.join(
        mog_results_dir,
        f"MoG_{args.dataset_name}_seed{args.seed}.json",
    )
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    main()
