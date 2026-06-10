"""
preprocessing.py — low-level field parsing utilities.

Extracted verbatim from CELL 1 of info-ddi.ipynb.
"""

import ast

import numpy as np
import pandas as pd
import torch


def parse_list_field(value):
    """
    Robustly parse a field that may be:
    - a Python list/array (return as list)
    - a '[a,b,c]' string (ast.literal_eval or strip+split)
    - a 'a|b|c' pipe-delimited string
    - a 'a,b,c' comma-delimited string
    - a single scalar value
    Returns a flat Python list of stripped strings.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        return [str(x).strip() for x in value]
    if not isinstance(value, str):
        return [str(value).strip()]
    s = value.strip()
    if not s:
        return []
    # Case: Python list string '[..., ...]'
    if s.startswith('[') and s.endswith(']'):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (list, tuple)):
                return [str(x).strip() for x in parsed]
        except (ValueError, SyntaxError):
            pass
        # Fallback: strip brackets and split on commas
        inner = s[1:-1]
        return [x.strip().strip("'").strip('"') for x in inner.split(',') if x.strip()]
    # Case: pipe-delimited (no brackets)
    if '|' in s:
        return [x.strip() for x in s.split('|') if x.strip()]
    # Case: comma-delimited (no pipes, no brackets)
    if ',' in s:
        return [x.strip() for x in s.split(',') if x.strip()]
    # Single value
    return [s]


def create_edge_index_and_mapping(df, src_col, dst_col):
    """Build a COO edge index tensor from a DataFrame with list-valued dst column.

    Returns:
        edge_index (torch.LongTensor): shape [2, E]
        num_unique_dst (int): vocabulary size for dst nodes
        dst_mapping (dict): str -> contiguous int index for dst node tokens
    """
    df_clean = df.dropna(subset=[src_col, dst_col]).copy()
    src_list, dst_list = [], []
    for _, row in df_clean.iterrows():
        src, dst = row[src_col], row[dst_col]
        dst_items = parse_list_field(dst)
        for item in dst_items:
            if pd.isna(item) or str(item).strip().lower() == 'nan':
                continue
            src_list.append(src)
            dst_list.append(item)
    df_parsed = pd.DataFrame({src_col: src_list, dst_col: dst_list})
    if df_parsed.empty:
        return torch.empty((2, 0), dtype=torch.long), 0, {}
    unique_dst = df_parsed[dst_col].unique()
    dst_mapping = {val: idx for idx, val in enumerate(unique_dst)}
    df_parsed['mapped_dst'] = df_parsed[dst_col].map(dst_mapping)
    src_tensor = torch.tensor(df_parsed[src_col].astype(int).values, dtype=torch.long)
    dst_tensor = torch.tensor(df_parsed['mapped_dst'].values, dtype=torch.long)
    return torch.stack([src_tensor, dst_tensor], dim=0), len(unique_dst), dst_mapping
