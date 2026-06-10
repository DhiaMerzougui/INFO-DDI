"""
encoders.py — molecular feature encoders.

Extracted verbatim from CELL 2 of info-ddi.ipynb.

Classes
-------
HierarchicalATCEncoder
    Gated attention over four ATC hierarchy levels (L1–L4 embeddings).
StructuralDrugEncoder
    Gated fusion of PubChem fingerprints and MoLFormer embeddings.
"""

import torch
import torch.nn as nn


class HierarchicalATCEncoder(nn.Module):
    """Encode a drug's ATC codes using gated attention over hierarchy levels.

    The ATC system is a 5-level pharmacological classification. This encoder
    learns separate embeddings for each level and fuses them via a soft gate,
    then projects to *hidden_dim*.

    Args:
        vocab_sizes (dict): Keys 'l1', 'l2', 'l3', 'l4' with vocabulary sizes.
        hidden_dim (int): Output dimensionality.
        emb_dim (int): Embedding dimensionality per level.
    """

    def __init__(self, vocab_sizes, hidden_dim=256, emb_dim=32):
        super().__init__()
        self.emb_l1 = nn.Embedding(vocab_sizes.get('l1', 15), emb_dim, padding_idx=0)
        self.emb_l2 = nn.Embedding(vocab_sizes.get('l2', 81), emb_dim, padding_idx=0)
        self.emb_l3 = nn.Embedding(vocab_sizes.get('l3', 251), emb_dim, padding_idx=0)
        self.emb_l4 = nn.Embedding(vocab_sizes.get('l4', 801), emb_dim, padding_idx=0)
        self.gate = nn.Sequential(nn.Linear(emb_dim * 4, 4), nn.Softmax(dim=-1))
        self.proj = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim), nn.ReLU(), nn.LayerNorm(hidden_dim))

    def forward(self, atcl1, atcl2, atcl3, atcl4):
        e1, e2 = self.emb_l1(atcl1), self.emb_l2(atcl2)
        e3, e4 = self.emb_l3(atcl3), self.emb_l4(atcl4)
        g = self.gate(torch.cat([e1, e2, e3, e4], dim=-1)).unsqueeze(-1)
        combined = (g * torch.stack([e1, e2, e3, e4], dim=1)).sum(dim=1)
        return self.proj(combined)


class StructuralDrugEncoder(nn.Module):
    """Fuse PubChem fingerprints and MoLFormer embeddings into a single vector.

    Uses a learned sigmoid gate to interpolate between the two modalities.

    Args:
        hidden_dim (int): Output (and internal) dimensionality.
    """

    def __init__(self, hidden_dim=256):
        super().__init__()
        self.pubchem_proj = nn.Sequential(
            nn.Linear(881, 512), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(512, hidden_dim))
        self.molformer_proj = nn.Sequential(
            nn.Linear(768, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU())
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())

    def forward(self, xpubchem, xmolformer):
        z_p = self.pubchem_proj(xpubchem)
        z_m = self.molformer_proj(xmolformer)
        g = self.fusion_gate(torch.cat([z_p, z_m], dim=-1))
        return g * z_p + (1 - g) * z_m
