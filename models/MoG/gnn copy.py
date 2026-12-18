"""
Unified GNN module supporting both GCN and PNA backbones for graph classification.
Provides graph-level models: GCN and PNA (both with MoG mask support).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing, global_mean_pool, global_add_pool, global_max_pool
from torch_geometric.nn import GlobalAttention, Set2Set, Linear
from torch_geometric.utils import degree
from torch.nn import ModuleList, Sequential, BatchNorm1d
from torch_geometric.nn.aggr import DegreeScalerAggregation
from torch_geometric.nn.inits import reset
from torch_geometric.nn.resolver import activation_resolver
from typing import List, Optional, Union, Any, Callable, Dict
from torch import Tensor


# ─────────────────────────────────────────────────────────────────────────────
# GCN Convolution
# ─────────────────────────────────────────────────────────────────────────────
class GCNConv(MessagePassing):
    """Custom GCN Convolution with mask support for topology sparsification."""
    
    def __init__(self, input_dim, emb_dim):
        super(GCNConv, self).__init__(aggr='add')
        self.linear = nn.Linear(input_dim, emb_dim)

    def forward(self, x, edge_index, data_mask=None):
        x = self.linear(x)
        row, col = edge_index
        
        # Degree normalization
        deg = degree(row, x.size(0), dtype=x.dtype) + 1
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0

        # Apply mask if provided (for topology sparsification)
        if data_mask is not None:
            norm = deg_inv_sqrt[row] * data_mask * deg_inv_sqrt[col]
        else:
            norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        return self.propagate(edge_index, x=x, norm=norm)

    def message(self, x_j, norm):
        return norm.view(-1, 1) * F.relu(x_j)

    def update(self, aggr_out):
        return aggr_out

    def reset_parameters(self):
        self.linear.reset_parameters()


# ─────────────────────────────────────────────────────────────────────────────
# PNA Convolution (Principal Neighbourhood Aggregation)
# ─────────────────────────────────────────────────────────────────────────────
class PNAConv(MessagePassing):
    r"""The Principal Neighbourhood Aggregation graph convolution operator
    from the `"Principal Neighbourhood Aggregation for Graph Nets"
    <https://arxiv.org/abs/2004.05718>`_ paper
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        aggregators: List[str],
        scalers: List[str],
        deg: Tensor,
        edge_dim: Optional[int] = None,
        towers: int = 1,
        pre_layers: int = 1,
        post_layers: int = 1,
        divide_input: bool = False,
        act: Union[str, Callable, None] = "relu",
        act_kwargs: Optional[Dict[str, Any]] = None,
        train_norm: bool = False,
        **kwargs,
    ):

        aggr = DegreeScalerAggregation(aggregators, scalers, deg, train_norm)
        super().__init__(aggr=aggr, node_dim=0, **kwargs)

        if divide_input:
            assert in_channels % towers == 0
        assert out_channels % towers == 0

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.edge_dim = edge_dim
        self.towers = towers
        self.divide_input = divide_input

        self.F_in = in_channels // towers if divide_input else in_channels
        self.F_out = self.out_channels // towers

        if self.edge_dim is not None:
            self.edge_encoder = Linear(edge_dim, self.F_in)

        self.pre_nns = ModuleList()
        self.post_nns = ModuleList()
        for _ in range(towers):
            modules = [Linear((3 if edge_dim else 2) * self.F_in, self.F_in)]
            for _ in range(pre_layers - 1):
                modules += [activation_resolver(act, **(act_kwargs or {}))]
                modules += [Linear(self.F_in, self.F_in)]
            self.pre_nns.append(Sequential(*modules))

            in_channels = (len(aggregators) * len(scalers) + 1) * self.F_in
            modules = [Linear(in_channels, self.F_out)]
            for _ in range(post_layers - 1):
                modules += [activation_resolver(act, **(act_kwargs or {}))]
                modules += [Linear(self.F_out, self.F_out)]
            self.post_nns.append(Sequential(*modules))

        self.lin = Linear(out_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        if self.edge_dim is not None:
            self.edge_encoder.reset_parameters()
        for nn in self.pre_nns:
            reset(nn)
        for nn in self.post_nns:
            reset(nn)
        self.lin.reset_parameters()

    def forward(self, x: Tensor, edge_index, edge_attr: Optional[Tensor] = None, 
                edge_mask: Optional[Tensor] = None) -> Tensor:
        if isinstance(edge_mask, Tensor):
            self.edge_mask = edge_mask
        else:
            self.register_parameter("edge_mask", None)
        
        if self.divide_input:
            x = x.view(-1, self.towers, self.F_in)
        else:
            x = x.view(-1, 1, self.F_in).repeat(1, self.towers, 1)

        out = self.propagate(edge_index, x=x, edge_attr=edge_attr, size=None)

        out = torch.cat([x, out], dim=-1)
        outs = [nn(out[:, i]) for i, nn in enumerate(self.post_nns)]
        out = torch.cat(outs, dim=1)

        return self.lin(out)

    def message(self, x_i: Tensor, x_j: Tensor, edge_attr: Optional[Tensor]) -> Tensor:
        h: Tensor = x_i
        if edge_attr is not None:
            edge_attr = self.edge_encoder(edge_attr)
            edge_attr = edge_attr.view(-1, 1, self.F_in)
            edge_attr = edge_attr.repeat(1, self.towers, 1)
            h = torch.cat([x_i, x_j, edge_attr], dim=-1)
        else:
            h = torch.cat([x_i, x_j], dim=-1)
        
        # Apply mask if available
        if self.edge_mask is not None:
            h = h * self.edge_mask.reshape(-1, 1, 1)
        
        hs = [nn(h[:, i]) for i, nn in enumerate(self.pre_nns)]
        hs = torch.stack(hs, dim=1)
        return hs

    def __repr__(self):
        return (f'{self.__class__.__name__}({self.in_channels}, '
                f'{self.out_channels}, towers={self.towers}, '
                f'edge_dim={self.edge_dim})')


# ─────────────────────────────────────────────────────────────────────────────
# Node-level GNN (GCN or PNA)
# ─────────────────────────────────────────────────────────────────────────────
class GNN_node(torch.nn.Module):
    """
    Node embedding generator supporting GCN or PNA.
    """
    def __init__(self, num_layer, input_dim, emb_dim, drop_ratio=0.5, JK="last",
                 residual=False, gnn_type='gcn', edge_dim=None,
                 aggregators=None, scalers=None, deg=None):
        '''
        Args:
            num_layer: number of GNN layers
            input_dim: input feature dimension
            emb_dim: embedding dimension
            drop_ratio: dropout ratio
            JK: Jumping Knowledge aggregation ("last" or "sum")
            residual: whether to use residual connections
            gnn_type: "gcn" or "pna"
            edge_dim: edge feature dimension (for PNA)
            aggregators: PNA aggregators (for PNA)
            scalers: PNA scalers (for PNA)
            deg: degree histogram (for PNA)
        '''
        super(GNN_node, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        self.residual = residual
        self.gnn_type = gnn_type

        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # List of GNN convolutions
        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()

        for layer in range(num_layer):
            if gnn_type == 'gcn':
                if layer == 0:
                    self.convs.append(GCNConv(input_dim, emb_dim))
                else:
                    self.convs.append(GCNConv(emb_dim, emb_dim))
                self.batch_norms.append(BatchNorm1d(emb_dim))
                
            elif gnn_type == 'pna':
                if layer == 0:
                    self.convs.append(PNAConv(
                        in_channels=input_dim,
                        out_channels=emb_dim,
                        aggregators=aggregators,
                        scalers=scalers,
                        deg=deg,
                        edge_dim=edge_dim,
                        towers=5
                    ))
                else:
                    self.convs.append(PNAConv(
                        in_channels=emb_dim,
                        out_channels=emb_dim,
                        aggregators=aggregators,
                        scalers=scalers,
                        deg=deg,
                        edge_dim=edge_dim,
                        towers=5
                    ))
                self.batch_norms.append(BatchNorm1d(emb_dim))
            else:
                raise ValueError(f'Undefined GNN type: {gnn_type}')

    def forward(self, batched_data, mask):
        x, edge_index, edge_attr, batch = (
            batched_data.x, batched_data.edge_index, 
            batched_data.edge_attr, batched_data.batch
        )
        
        h_list = [x]
        for layer in range(self.num_layer):
            if self.gnn_type == 'gcn':
                h = self.convs[layer](h_list[layer], edge_index, mask)
            elif self.gnn_type == 'pna':
                h = self.convs[layer](h_list[layer], edge_index, edge_attr, mask)
            
            h = self.batch_norms[layer](h)

            # No ReLU on final layer
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)

            if self.residual and h.size(-1) == h_list[layer].size(-1):
                h = h + h_list[layer]

            h_list.append(h)

        # JK aggregation
        if self.JK == "last":
            node_representation = h_list[-1]
        elif self.JK == "sum":
            node_representation = torch.zeros_like(h_list[-1])
            for h in h_list:
                node_representation = node_representation + h
        else:
            raise ValueError(f"Invalid JK mode: {self.JK}")

        return node_representation

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.batch_norms:
            bn.reset_parameters()


# ─────────────────────────────────────────────────────────────────────────────
# Graph-Level Models: GCN and PNA
# ─────────────────────────────────────────────────────────────────────────────

class GCN(torch.nn.Module):
    """
    Graph-level GCN for graph classification.
    Uses custom GCNConv with mask support for MoG topology sparsification.
    """
    def __init__(self, num_class, num_layer=4, input_dim=80, emb_dim=80, 
                 drop_ratio=0.5, residual=False, JK="last", graph_pooling="mean"):
        '''
        Args:
            num_class: Number of output classes
            num_layer: Number of GCN layers
            input_dim: Input feature dimension
            emb_dim: Embedding dimension
            drop_ratio: Dropout ratio
            residual: Whether to use residual connections
            JK: Jumping Knowledge mode ("last" or "sum")
            graph_pooling: Pooling type (mean, sum, max, attention, set2set)
        '''
        super(GCN, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        self.emb_dim = emb_dim
        self.num_class = num_class
        self.graph_pooling = graph_pooling
        
        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # GCN node embedding generator
        self.gnn_node = GNN_node(
            num_layer=num_layer,
            input_dim=input_dim,
            emb_dim=emb_dim,
            drop_ratio=drop_ratio,
            JK=JK,
            residual=residual,
            gnn_type='gcn'
        )
        
        # Pooling function
        if self.graph_pooling == "sum":
            self.pool = global_add_pool
        elif self.graph_pooling == "mean":
            self.pool = global_mean_pool
        elif self.graph_pooling == "max":
            self.pool = global_max_pool
        elif self.graph_pooling == "attention":
            self.pool = GlobalAttention(
                gate_nn=torch.nn.Sequential(
                    torch.nn.Linear(emb_dim, 2*emb_dim),
                    torch.nn.BatchNorm1d(2*emb_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(2*emb_dim, 1)
                )
            )
        elif self.graph_pooling == "set2set":
            self.pool = Set2Set(emb_dim, processing_steps=2)
        else:
            raise ValueError("Invalid graph pooling type.")

        self.lin1 = Linear(emb_dim, emb_dim)
        
        if graph_pooling == "set2set":
            self.graph_pred_linear = torch.nn.Linear(2*self.emb_dim, self.num_class)
        else:
            self.graph_pred_linear = torch.nn.Linear(self.emb_dim, self.num_class)

    def forward(self, batched_data, mask):
        h_node = self.gnn_node(batched_data, mask)
        h_graph = self.pool(h_node, batched_data.batch)
        h_graph = F.relu(self.lin1(h_graph))
        h_graph = F.dropout(h_graph, p=0.5, training=self.training)
        h_graph = self.graph_pred_linear(h_graph)
        return F.log_softmax(h_graph, dim=-1)
    
    def reset_parameters(self):
        self.gnn_node.reset_parameters()
        self.lin1.reset_parameters()
        self.graph_pred_linear.reset_parameters()


class PNA(torch.nn.Module):
    """
    Graph-level PNA for graph classification.
    Uses Principal Neighbourhood Aggregation with mask support for MoG topology sparsification.
    """
    def __init__(self, num_class, num_layer=4, input_dim=80, emb_dim=80,
                 aggregators=None, scalers=None, deg=None, edge_dim=None,
                 drop_ratio=0.5, residual=False, JK="last", graph_pooling="mean"):
        '''
        Args:
            num_class: Number of output classes
            num_layer: Number of PNA layers
            input_dim: Input feature dimension
            emb_dim: Embedding dimension
            aggregators: List of aggregators (default: mean, min, max, std)
            scalers: List of scalers (default: identity, amplification, attenuation)
            deg: Degree histogram (required for PNA)
            edge_dim: Edge feature dimension
            drop_ratio: Dropout ratio
            residual: Whether to use residual connections
            JK: Jumping Knowledge mode ("last" or "sum")
            graph_pooling: Pooling type (mean, sum, max, attention, set2set)
        '''
        super(PNA, self).__init__()
        self.num_layer = num_layer
        self.drop_ratio = drop_ratio
        self.JK = JK
        self.emb_dim = emb_dim
        self.num_class = num_class
        self.graph_pooling = graph_pooling
        
        if self.num_layer < 2:
            raise ValueError("Number of GNN layers must be greater than 1.")

        # Set default aggregators and scalers if not provided
        if aggregators is None:
            aggregators = ['mean', 'min', 'max', 'std']
        if scalers is None:
            scalers = ['identity', 'amplification', 'attenuation']
        if deg is None:
            raise ValueError("deg (degree histogram) is required for PNA initialization")

        # PNA node embedding generator
        self.gnn_node = GNN_node(
            num_layer=num_layer,
            input_dim=input_dim,
            emb_dim=emb_dim,
            drop_ratio=drop_ratio,
            JK=JK,
            residual=residual,
            gnn_type='pna',
            edge_dim=edge_dim,
            aggregators=aggregators,
            scalers=scalers,
            deg=deg
        )
        
        # Pooling function
        if self.graph_pooling == "sum":
            self.pool = global_add_pool
        elif self.graph_pooling == "mean":
            self.pool = global_mean_pool
        elif self.graph_pooling == "max":
            self.pool = global_max_pool
        elif self.graph_pooling == "attention":
            self.pool = GlobalAttention(
                gate_nn=torch.nn.Sequential(
                    torch.nn.Linear(emb_dim, 2*emb_dim),
                    torch.nn.BatchNorm1d(2*emb_dim),
                    torch.nn.ReLU(),
                    torch.nn.Linear(2*emb_dim, 1)
                )
            )
        elif self.graph_pooling == "set2set":
            self.pool = Set2Set(emb_dim, processing_steps=2)
        else:
            raise ValueError("Invalid graph pooling type.")

        self.lin1 = Linear(emb_dim, emb_dim)
        
        if graph_pooling == "set2set":
            self.graph_pred_linear = torch.nn.Linear(2*self.emb_dim, self.num_class)
        else:
            self.graph_pred_linear = torch.nn.Linear(self.emb_dim, self.num_class)

    def forward(self, batched_data, mask):
        h_node = self.gnn_node(batched_data, mask)
        h_graph = self.pool(h_node, batched_data.batch)
        h_graph = F.relu(self.lin1(h_graph))
        h_graph = F.dropout(h_graph, p=0.5, training=self.training)
        h_graph = self.graph_pred_linear(h_graph)
        return F.log_softmax(h_graph, dim=-1)
    
    def reset_parameters(self):
        self.gnn_node.reset_parameters()
        self.lin1.reset_parameters()
        self.graph_pred_linear.reset_parameters()


if __name__ == '__main__':
    # Test GCN model
    model_gcn = GCN(num_class=10)
    print(f"GCN model created: {model_gcn}")
    
    # Test PNA model (requires degree histogram)
    import torch_geometric
    # In real usage, deg would come from training data

class DenseGCN(nn.Module):
    """Baseline-style GCN classifier with MoG edge-mask support."""

    def __init__(self, input_dim: int, hidden_dim: int, layers: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList(
            [GCNConv(input_dim, hidden_dim)]
            + [GCNConv(hidden_dim, hidden_dim) for _ in range(max(0, layers - 1))]
        )
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, data, mask) -> torch.Tensor:
        x = data.x
        for conv in self.convs:
            x = F.relu(conv(x, data.edge_index, mask))
            x = F.dropout(x, p=self.dropout, training=self.training)
        logits = self.classifier(global_mean_pool(x, data.batch))
        return F.log_softmax(logits, dim=-1)


class DenseGCNv1(nn.Module):
    """Baseline-style masked GCN with normalization for MoG optimization."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        layers: int,
        dropout: float,
        num_class: int,
    ):
        super().__init__()
        if layers < 1:
            raise ValueError("Number of GCN layers must be at least 1.")

        self.dropout = dropout
        self.convs = nn.ModuleList(
            [GCNConv(input_dim, hidden_dim)]
            + [GCNConv(hidden_dim, hidden_dim) for _ in range(layers - 1)]
        )
        self.batch_norms = nn.ModuleList(
            [BatchNorm1d(hidden_dim) for _ in range(layers)]
        )
        self.classifier = nn.Linear(hidden_dim, num_class)

    def forward(self, data, mask) -> torch.Tensor:
        x = data.x
        for layer, (conv, batch_norm) in enumerate(
            zip(self.convs, self.batch_norms)
        ):
            x = batch_norm(conv(x, data.edge_index, mask))
            if layer < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        logits = self.classifier(global_mean_pool(x, data.batch))
        return F.log_softmax(logits, dim=-1)

from torch_geometric.nn import GCNConv as PyGGCNConv

class DenseGCNv2(nn.Module):
    """Same operator as GCN_baseline; MoG mask applied to |FC| edge weights."""
    def __init__(self, input_dim, hidden_dim, layers, dropout, num_class):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList(
            [PyGGCNConv(input_dim, hidden_dim)]
            + [PyGGCNConv(hidden_dim, hidden_dim) for _ in range(layers - 1)])
        self.classifier = nn.Linear(hidden_dim, num_class)

    def forward(self, data, mask):

        if getattr(data, "edge_attr_fc", None) is None:
            raise ValueError("DenseGCNv2 needs data.edge_attr_fc (FC edge weights)")
        w = data.edge_attr_fc.abs().view(-1) * mask.view(-1)   # |FC| x MoG mask
        x = data.x
        for conv in self.convs:
            x = F.relu(conv(x, data.edge_index, w))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return F.log_softmax(self.classifier(global_mean_pool(x, data.batch)), dim=-1)