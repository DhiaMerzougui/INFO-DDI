"""
heads.py — prediction heads.

Extracted verbatim from CELL 3 of info-ddi.ipynb.

Classes
-------
BinaryBouncer
    Stage 1 binary DDI detection head (interaction / no interaction).
"""

import torch
import torch.nn as nn


class BinaryBouncer(nn.Module):
    """Binary interaction detection head (Stage 1 — The Bouncer).

    Wraps a SharedDrugEncoder and scores each drug pair as interacting or not.
    The pair representation is:
        [h_i || h_j || h_i ⊙ h_j || |h_i − h_j|]   (4 × hidden_dim)

    Args:
        encoder (SharedDrugEncoder): Shared drug encoder instance.

    Returns (forward):
        logits (torch.Tensor): shape [E], raw binary logit per pair.
        None, None, None — placeholders for compatibility with multi-stage API.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hd = encoder.hidden_dim
        self.head = nn.Sequential(
            nn.Linear(hd * 4, hd), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(hd, hd // 2), nn.ReLU(), nn.Dropout(0.075),
            nn.Linear(hd // 2, 1))

    def forward(self, x_dict, edge_index_dict, mp_edge_index, prediction_edge_index):
        (src_fused, dst_fused,
         src_struct, dst_struct,
         src_meta, dst_meta,
         h_fused, h_struct, h_meta) = self.encoder(
            x_dict, edge_index_dict, mp_edge_index, prediction_edge_index)
        pair = torch.cat([
            src_fused, dst_fused,
            src_fused * dst_fused,
            torch.abs(src_fused - dst_fused),
        ], dim=-1)
        logits = self.head(pair).squeeze(-1)
        return logits, None, None, None
