"""
Unified MoG (Mixture of Graphs) wrapper supporting GCN and PNA backbones.
Imports directly from local gnn.py file.
"""

from gnn import GNN
from collab.MoE import MoE
import torch
import torch.nn as nn


class MoG(nn.Module):
    """
    Mixture of Graphs with GCN or PNA backbone.
    """
    def __init__(self, in_dim, emb_dim, out_channels, edge_dim, args, device, params=None):
        super(MoG, self).__init__()
        self.args = args
        self.device = device
        self.k_list = torch.tensor(args["k_list"], device=device)
        
        # Sparsification learner (MoE)
        self.learner = MoE(
            in_dim=in_dim,
            emb_dim=emb_dim,
            hidden_size=args["hidden_spl"],
            num_experts=self.k_list.size(0),
            nlayers=args["num_layers_spl"],
            activation=nn.ReLU(),
            k_list=self.k_list,
            expert_select=args['expert_select'],
            edge_dim=edge_dim,
            lam=args['lam']
        )
        
        # GNN backbone (GCN or PNA)
        gnn_type = args.get('gnn_type', 'gcn')
        
        if gnn_type == 'gcn':
            self.gnn = GNN(
                num_class=out_channels,
                num_layer=args['num_layers'],
                input_dim=in_dim,
                emb_dim=args['emb_dim'],
                gnn_type='gcn',
                drop_ratio=args['drop_ratio'],
                JK="last",
                graph_pooling="mean"
            )
        elif gnn_type == 'pna':
            # PNA requires aggregators, scalers, and degree histogram
            aggregators = args.get('aggregators', ['mean', 'min', 'max', 'std'])
            scalers = args.get('scalers', ['identity', 'amplification', 'attenuation'])
            deg = args.get('deg', None)
            
            self.gnn = GNN(
                num_class=out_channels,
                num_layer=args['num_layers'],
                input_dim=in_dim,
                emb_dim=args['emb_dim'],
                gnn_type='pna',
                drop_ratio=args['drop_ratio'],
                JK="last",
                graph_pooling="mean",
                edge_dim=edge_dim,
                aggregators=aggregators,
                scalers=scalers,
                deg=deg
            )
        else:
            raise ValueError(f"Unknown GNN type: {gnn_type}")
    
    def reset_parameters(self):
        self.learner.reset_parameters()
        self.gnn.reset_parameters()
