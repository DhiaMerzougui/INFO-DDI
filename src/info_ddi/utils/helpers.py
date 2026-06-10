"""
helpers.py — general utility functions shared across modules.

Extracted verbatim from CELL 4 and CELL 8 of info-ddi.ipynb.

Public API
----------
canonicalize_pair(a, b) -> tuple
prepare_x_dict(data) -> dict
set_global_seed(seed) -> None
"""

import random

import numpy as np
import torch


def canonicalize_pair(a, b):
    """Return (min, max) tuple for undirected pair deduplication.

    Ensures that the canonical representation of drug pair (a, b) is
    identical regardless of edge direction.

    Args:
        a (int): First drug ID.
        b (int): Second drug ID.

    Returns:
        tuple: (min(a, b), max(a, b))
    """
    return (min(a, b), max(a, b))


def prepare_x_dict(data):
    """Build the x_dict input for a forward pass from a HeteroData object.

    Collects all drug-level features and auxiliary node indices into a
    flat dictionary expected by MetadataGNN and SharedDrugEncoder.

    Args:
        data (HeteroData): Graph data object with drug, atc, dme, dtt nodes.

    Returns:
        dict: Keys include 'xpubchem', 'xmolformer', 'atcl1'–'atcl4',
              'missing_mask', and optionally 'atc_x', 'atc', 'dme', 'dtt'.
    """
    device = data['drug'].xpubchem.device
    res = {
        'xpubchem': data['drug'].xpubchem,
        'xmolformer': data['drug'].xmolformer,
        'atcl1': data['drug'].atcl1.to(device),
        'atcl2': data['drug'].atcl2.to(device),
        'atcl3': data['drug'].atcl3.to(device),
        'atcl4': data['drug'].atcl4.to(device),
        'missing_mask': data['drug'].missingmask.to(device),
    }
    if 'atc' in data.node_types:
        if hasattr(data['atc'], 'x') and data['atc'].x is not None:
            res['atc_x'] = data['atc'].x.to(device)
        else:
            res['atc'] = torch.arange(data['atc'].num_nodes, device=device)
    if 'dme' in data.node_types:
        res['dme'] = torch.arange(data['dme'].num_nodes, device=device)
    if 'dtt' in data.node_types:
        res['dtt'] = torch.arange(data['dtt'].num_nodes, device=device)
    return res


def set_global_seed(seed):
    """Set all random seeds for reproducibility.

    Sets seeds for Python's random, NumPy, and PyTorch (CPU and GPU).

    Args:
        seed (int): The random seed value.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
