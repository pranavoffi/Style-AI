"""
rgcn_model.py
─────────────
FashionRGCN model definition — matches the architecture used
during training. Used to load fashion_rgcn.pt weights.
"""
import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv


class FashionRGCN(nn.Module):
    def __init__(self, num_entities, num_relations, emb_dim=256):
        super().__init__()
        self.embedding = nn.Embedding(num_entities, emb_dim)
        self.rgcn1 = RGCNConv(emb_dim, emb_dim, num_relations)
        self.rgcn2 = RGCNConv(emb_dim, emb_dim, num_relations)

    def forward(self, edge_index, edge_type):
        x = self.embedding.weight
        x = self.rgcn1(x, edge_index, edge_type)
        x = torch.relu(x)
        x = self.rgcn2(x, edge_index, edge_type)
        return x  # [num_entities, 256]
