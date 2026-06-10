"""
gnn.py — heterogeneous graph neural network components.

Extracted verbatim from CELL 2 of info-ddi.ipynb.

Classes
-------
MetadataGNN
    Two-layer SAGEConv GNN over ATC / DME / DTT auxiliary edges and the
    DDI message-passing topology.
SharedDrugEncoder
    Full drug encoder: StructuralDrugEncoder + MetadataGNN + fusion MLP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from info_ddi.models.encoders import HierarchicalATCEncoder, StructuralDrugEncoder


class MetadataGNN(nn.Module):
    """GNN over auxiliary metadata edges (ATC / DME / DTT) and the
    explicitly-provided DDI message-passing topology.
    DDI edges are passed directly as mp_edge_index.

    Args:
        num_atc (int): Number of ATC nodes.
        num_dme (int): Number of DME nodes.
        num_dtt (int): Number of DTT nodes.
        hidden_dim (int): Feature dimensionality throughout the network.
        atc_vocab_sizes (dict | None): Passed to HierarchicalATCEncoder.
        atc_feat_dim (int): Dimensionality of one-hot ATC node features.
            Set to 0 to use learned embeddings instead.
    """

    def __init__(self, num_atc, num_dme, num_dtt, hidden_dim=256,
                 atc_vocab_sizes=None, atc_feat_dim=16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.atc_encoder = HierarchicalATCEncoder(atc_vocab_sizes or {}, hidden_dim)
        self.atc_proj = nn.Linear(atc_feat_dim, hidden_dim) if atc_feat_dim > 0 else None
        self.atc_emb = nn.Embedding(max(num_atc, 1), hidden_dim)
        self.dme_emb = nn.Embedding(max(num_dme, 1), hidden_dim)
        self.dtt_emb = nn.Embedding(max(num_dtt, 1), hidden_dim)
        self.ddi_conv1 = SAGEConv(hidden_dim, hidden_dim)
        self.atc_conv1 = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        self.rev_atc_conv1 = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        self.dme_rev_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        self.dtt_rev_conv = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ddi_conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.rev_atc_conv2 = SAGEConv((hidden_dim, hidden_dim), hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

    def forward(self, x_dict, edge_index_dict, mp_edge_index=None):
        device = x_dict['xpubchem'].device
        missing_mask = x_dict.get('missing_mask')
        has_dme = (~missing_mask[:, 0]).float().unsqueeze(-1) if missing_mask is not None else None
        has_dtt = (~missing_mask[:, 1]).float().unsqueeze(-1) if missing_mask is not None else None
        has_atc = (~missing_mask[:, 2]).float().unsqueeze(-1) if missing_mask is not None else None

        h_drug = self.atc_encoder(
            x_dict['atcl1'], x_dict['atcl2'], x_dict['atcl3'], x_dict['atcl4'])
        if has_atc is not None:
            h_drug = h_drug * has_atc

        if 'atc_x' in x_dict and self.atc_proj is not None:
            h_atc = self.atc_proj(x_dict['atc_x'])
        elif 'atc' in x_dict:
            h_atc = self.atc_emb(x_dict['atc'])
        else:
            h_atc = None
        h_dme = self.dme_emb(x_dict['dme']) if 'dme' in x_dict else None
        h_dtt = self.dtt_emb(x_dict['dtt']) if 'dtt' in x_dict else None

        out1 = torch.zeros_like(h_drug)
        if mp_edge_index is not None and mp_edge_index.size(1) > 0:
            out1 = out1 + self.ddi_conv1(h_drug, mp_edge_index)

        ei_atc = edge_index_dict.get(('drug', 'hasatc', 'atc'))
        out_atc1 = torch.zeros_like(h_atc) if h_atc is not None else None
        if ei_atc is not None and h_atc is not None:
            out_atc1 = out_atc1 + self.atc_conv1((h_drug, h_atc), ei_atc)

        ei_rev_atc = edge_index_dict.get(('atc', 'revhasatc', 'drug'))
        if ei_rev_atc is not None and h_atc is not None:
            out1 = out1 + self.rev_atc_conv1((h_atc, h_drug), ei_rev_atc)

        dme_stream = torch.zeros_like(h_drug)
        ei_dme_rev = edge_index_dict.get(('dme', 'revmetabolizedby', 'drug'))
        if ei_dme_rev is not None and h_dme is not None:
            dme_stream = self.dme_rev_conv((h_dme, h_drug), ei_dme_rev)
            if has_dme is not None:
                dme_stream = dme_stream * has_dme
            out1 = out1 + dme_stream

        dtt_stream = torch.zeros_like(h_drug)
        ei_dtt_rev = edge_index_dict.get(('dtt', 'revtargets', 'drug'))
        if ei_dtt_rev is not None and h_dtt is not None:
            dtt_stream = self.dtt_rev_conv((h_dtt, h_drug), ei_dtt_rev)
            if has_dtt is not None:
                dtt_stream = dtt_stream * has_dtt
            out1 = out1 + dtt_stream

        h_drug = F.leaky_relu(self.norm1(out1 + h_drug))
        if out_atc1 is not None:
            h_atc = F.leaky_relu(out_atc1)

        out2 = torch.zeros_like(h_drug)
        if mp_edge_index is not None and mp_edge_index.size(1) > 0:
            out2 = out2 + self.ddi_conv2(h_drug, mp_edge_index)
        if ei_rev_atc is not None and h_atc is not None:
            out2 = out2 + self.rev_atc_conv2((h_atc, h_drug), ei_rev_atc)

        h_drug = F.leaky_relu(self.norm2(out2 + h_drug))
        return h_drug


class SharedDrugEncoder(nn.Module):
    """Full drug encoder combining structural and metadata streams.

    Runs StructuralDrugEncoder and MetadataGNN in parallel, fuses the
    outputs, then gathers per-pair embeddings for downstream scoring.

    Args:
        num_atc (int): Number of ATC nodes.
        num_dme (int): Number of DME nodes.
        num_dtt (int): Number of DTT nodes.
        atc_vocab_sizes (dict): Passed to MetadataGNN.
        hidden_dim (int): Internal/output dimensionality.
        atc_feat_dim (int): ATC node feature dimensionality.

    Returns (forward):
        Tuple of 9 tensors:
            src_fused, dst_fused,
            src_struct, dst_struct,
            src_meta, dst_meta,
            h_fused, h_struct, h_meta
    """

    def __init__(self, num_atc, num_dme, num_dtt,
                 atc_vocab_sizes, hidden_dim=256, atc_feat_dim=16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.structural = StructuralDrugEncoder(hidden_dim)
        self.metadata = MetadataGNN(
            num_atc, num_dme, num_dtt, hidden_dim,
            atc_vocab_sizes=atc_vocab_sizes, atc_feat_dim=atc_feat_dim)
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.ReLU(),
            nn.LayerNorm(hidden_dim))

    def forward(self, x_dict, edge_index_dict, mp_edge_index, prediction_edge_index):
        h_struct = self.structural(x_dict['xpubchem'], x_dict['xmolformer'])
        h_meta = self.metadata(x_dict, edge_index_dict, mp_edge_index)
        h_fused = self.fusion(torch.cat([h_struct, h_meta], dim=-1))
        si, di = prediction_edge_index[0], prediction_edge_index[1]
        return (
            h_fused[si], h_fused[di],
            h_struct[si], h_struct[di],
            h_meta[si], h_meta[di],
            h_fused, h_struct, h_meta,
        )
