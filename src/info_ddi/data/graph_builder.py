"""
graph_builder.py — HeteroData construction for DDI prediction.

Extracted verbatim from CELL 1 of info-ddi.ipynb.

Public API
----------
build_heterodata(train_drug_ids=None, **kwargs) -> HeteroData
parse_atc_hierarchy(df_atc, num_drugs) -> tuple
"""

import os

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from info_ddi.data.preprocessing import parse_list_field, create_edge_index_and_mapping

# ---------------------------------------------------------------------------
# Default data path — update this to point at your local data directory.
# ---------------------------------------------------------------------------
DEFAULT_BASE_PATH = '/kaggle/input/datasets/dhiaeddinemerzougui/ddi-model/'


def parse_atc_hierarchy(df_atc, num_drugs):
    """Parse ATC codes into 4 hierarchy levels and return per-drug level indices.

    Args:
        df_atc (pd.DataFrame): DataFrame with columns ['drug_counter', 'atc_codes'].
        num_drugs (int): Total number of drug nodes.

    Returns:
        atcl1, atcl2, atcl3, atcl4 (torch.LongTensor): Index tensors of shape [num_drugs].
        has_atc_mask (torch.BoolTensor): True for drugs that have at least one ATC code.
        vocab_sizes (dict): {'l1': int, 'l2': int, 'l3': int, 'l4': int}.
        drug_atc_codes (dict): drug_id -> list of raw ATC code strings.
    """
    l1_vocab, l2_vocab, l3_vocab, l4_vocab = (
        {'<UNK>': 0}, {'<UNK>': 0}, {'<UNK>': 0}, {'<UNK>': 0}
    )
    drug_atc_codes = {}
    for _, row in df_atc.dropna(subset=['drug_counter', 'atc_codes']).iterrows():
        drug_id = int(row['drug_counter'])
        codes_raw = row['atc_codes']
        codes = parse_list_field(codes_raw)
        clean_codes = [str(c).strip() for c in codes if not pd.isna(c) and str(c).strip()]
        if clean_codes:
            drug_atc_codes[drug_id] = clean_codes
            for c in clean_codes:
                if len(c) >= 1:
                    v = c[:1]
                    if v not in l1_vocab:
                        l1_vocab[v] = len(l1_vocab)
                if len(c) >= 3:
                    v = c[:3]
                    if v not in l2_vocab:
                        l2_vocab[v] = len(l2_vocab)
                if len(c) >= 4:
                    v = c[:4]
                    if v not in l3_vocab:
                        l3_vocab[v] = len(l3_vocab)
                if len(c) >= 5:
                    v = c[:5]
                    if v not in l4_vocab:
                        l4_vocab[v] = len(l4_vocab)

    atcl1 = torch.zeros(num_drugs, dtype=torch.long)
    atcl2 = torch.zeros(num_drugs, dtype=torch.long)
    atcl3 = torch.zeros(num_drugs, dtype=torch.long)
    atcl4 = torch.zeros(num_drugs, dtype=torch.long)
    has_atc_mask = torch.zeros(num_drugs, dtype=torch.bool)

    for drug_id, codes in drug_atc_codes.items():
        if drug_id >= num_drugs:
            continue
        # FIX 2: use most specific (longest) ATC code so multi-ATC drugs retain
        #         their deepest hierarchy level instead of defaulting to codes[0]
        c = max(codes, key=len)
        has_atc_mask[drug_id] = True
        if len(c) >= 1:
            atcl1[drug_id] = l1_vocab.get(c[:1], 0)
        if len(c) >= 3:
            atcl2[drug_id] = l2_vocab.get(c[:3], 0)
        if len(c) >= 4:
            atcl3[drug_id] = l3_vocab.get(c[:4], 0)
        if len(c) >= 5:
            atcl4[drug_id] = l4_vocab.get(c[:5], 0)

    vocab_sizes = {
        'l1': len(l1_vocab), 'l2': len(l2_vocab),
        'l3': len(l3_vocab), 'l4': len(l4_vocab),
    }
    return atcl1, atcl2, atcl3, atcl4, has_atc_mask, vocab_sizes, drug_atc_codes


# ══════════════════════════════════════════════════════════════
# build_heterodata — v8.8: raw DDI supervision + deduplicated MP
# ══════════════════════════════════════════════════════════════
def build_heterodata(train_drug_ids=None, base_path=None, **kwargs):
    """Build HeteroData graph for DDI prediction.

    v8.8 changes:
    - Removed bio_similar_to edge support entirely.
    - Supervision edges (interacts_with) are RAW — every CSV row is kept,
      no canonical-pair deduplication.
    - A separate deduplicated, bidirectional message-passing graph is stored
      as data.mp_ddi_edge_index (untyped topology only).
    - kwargs accepted for backward compatibility (use_bio_similarity etc.)
      but silently ignored.

    Args:
        train_drug_ids (torch.LongTensor | None): Drug IDs to restrict metadata
            edges to. If None, all drugs are included (used for the full graph).
        base_path (str | None): Directory containing the CSV data files.
            Defaults to DEFAULT_BASE_PATH.

    Returns:
        HeteroData: Populated heterogeneous graph object.
    """
    if base_path is None:
        base_path = DEFAULT_BASE_PATH

    df_ddi = pd.read_csv(f'{base_path}ddi_interactions.csv').dropna(
        subset=['d1', 'd2', 'type'])
    MIN_SUPPORT = 15
    type_counts = df_ddi['type'].value_counts()
    valid_types = type_counts[type_counts >= MIN_SUPPORT].index
    df_ddi = df_ddi[df_ddi['type'].isin(valid_types)].reset_index(drop=True)

    df_atc = pd.read_csv(f'{base_path}drug_atc_codes.csv')
    df_dme_dtt = pd.read_csv(f'{base_path}drug_dme_dtt_counters.csv')
    df_feat = pd.read_csv(f'{base_path}drug_molformer_pubchem.csv').fillna(0)

    data = HeteroData()

    # Drug Features
    df_feat = df_feat.sort_values('drug_counter').drop_duplicates(
        subset=['drug_counter'])
    pubchem_cols = [
        f'PubchemFP{i}' for i in range(881) if f'PubchemFP{i}' in df_feat.columns
    ]
    molformer_cols = [
        f'MoLFormer_{i}' for i in range(768) if f'MoLFormer_{i}' in df_feat.columns
    ]
    data['drug'].xpubchem = torch.tensor(
        df_feat[pubchem_cols].values, dtype=torch.float32)
    data['drug'].xmolformer = torch.tensor(
        df_feat[molformer_cols].values, dtype=torch.float32)
    data['drug'].num_nodes = len(df_feat)
    num_drugs = len(df_feat)

    # Hierarchical ATC
    atcl1, atcl2, atcl3, atcl4, has_atc, atc_vocab, drug_atc_codes = parse_atc_hierarchy(
        df_atc, num_drugs)
    data['drug'].atcl1 = atcl1
    data['drug'].atcl2 = atcl2
    data['drug'].atcl3 = atcl3
    data['drug'].atcl4 = atcl4
    data.atc_vocab_sizes = atc_vocab

    train_set = set(train_drug_ids.tolist()) if train_drug_ids is not None else None

    def _filter_edges_by_train(edge_idx, num_aux_nodes, aux_mapping):
        if train_set is None:
            return edge_idx, num_aux_nodes, aux_mapping
        mask = torch.tensor(
            [s.item() in train_set for s in edge_idx[0]], dtype=torch.bool)
        filtered = edge_idx[:, mask]
        if filtered.size(1) == 0:
            return torch.empty((2, 0), dtype=torch.long), num_aux_nodes, aux_mapping
        return filtered, num_aux_nodes, aux_mapping

    has_dme = torch.zeros(num_drugs, dtype=torch.bool)
    has_dtt = torch.zeros(num_drugs, dtype=torch.bool)

    # ATC edges
    atc_mapping = {}
    if 'atc_codes' in df_atc.columns:
        edge_idx, num_nodes, atc_mapping = create_edge_index_and_mapping(
            df_atc, 'drug_counter', 'atc_codes')
        edge_idx, num_nodes, _ = _filter_edges_by_train(
            edge_idx, num_nodes, atc_mapping)
        data['drug', 'hasatc', 'atc'].edge_index = edge_idx
        data['atc', 'revhasatc', 'drug'].edge_index = edge_idx.flip(0)
        if num_nodes > 0:
            data['atc'].num_nodes = num_nodes
            level3_groups = set()
            atc_to_l3 = {}
            for code_str in atc_mapping.keys():
                code = str(code_str).strip()
                l3 = code[:4] if len(code) >= 4 else code
                level3_groups.add(l3)
                atc_to_l3[code_str] = l3
            l3_list = sorted(level3_groups)
            l3_to_idx = {g: i for i, g in enumerate(l3_list)}
            onehot = torch.zeros(num_nodes, len(l3_list))
            for code_str, atc_idx in atc_mapping.items():
                if atc_idx >= num_nodes:
                    continue
                l3 = atc_to_l3.get(code_str)
                if l3 and l3 in l3_to_idx:
                    onehot[atc_idx, l3_to_idx[l3]] = 1.0
            data['atc'].x = onehot

    # DME edges
    if 'dme_counters' in df_dme_dtt.columns:
        full_dme_ei, num_nodes, dme_map = create_edge_index_and_mapping(
            df_dme_dtt, 'drug_counter', 'dme_counters')
        edge_idx, num_nodes, _ = _filter_edges_by_train(
            full_dme_ei, num_nodes, dme_map)
        data['drug', 'metabolizedby', 'dme'].edge_index = edge_idx
        data['dme', 'revmetabolizedby', 'drug'].edge_index = edge_idx.flip(0)
        if num_nodes > 0:
            data['dme'].num_nodes = num_nodes
        for drug_id in edge_idx[0].unique().tolist():
            if drug_id < num_drugs:
                has_dme[drug_id] = True

    # DTT edges
    if 'dtt_counters' in df_dme_dtt.columns:
        full_dtt_ei, num_nodes, dtt_map = create_edge_index_and_mapping(
            df_dme_dtt, 'drug_counter', 'dtt_counters')
        edge_idx, num_nodes, _ = _filter_edges_by_train(
            full_dtt_ei, num_nodes, dtt_map)
        data['drug', 'targets', 'dtt'].edge_index = edge_idx
        data['dtt', 'revtargets', 'drug'].edge_index = edge_idx.flip(0)
        if num_nodes > 0:
            data['dtt'].num_nodes = num_nodes
        for drug_id in edge_idx[0].unique().tolist():
            if drug_id < num_drugs:
                has_dtt[drug_id] = True

    data['drug'].missingmask = torch.stack([~has_dme, ~has_dtt, ~has_atc], dim=1)

    # ── DDI edges — RAW supervision (no canonical dedup) ──────────
    if train_set is not None:
        mask = df_ddi.apply(
            lambda r: int(r['d1']) in train_set and int(r['d2']) in train_set,
            axis=1)
        df_ddi_filtered = df_ddi[mask].reset_index(drop=True)
    else:
        df_ddi_filtered = df_ddi

    # ── Semantic relabeling from ddi_relabeling_audit_v3.csv ──
    _csv_path = os.path.join(
        os.path.dirname(base_path.rstrip('/')), 'ddi_relabeling_audit_v3.csv')
    if not os.path.exists(_csv_path):
        # fallback: same directory as the other CSVs
        _csv_path = f'{base_path}ddi_relabeling_audit_v3.csv'
    df_relabel = pd.read_csv(_csv_path)

    # Build idx -> new_v3_type mapping (many raw types -> one semantic type)
    _idx_to_semantic = dict(
        zip(df_relabel['idx'].astype(int), df_relabel['new_v3_type']))

    # Build idx -> class_weight mapping (take max weight per semantic type)
    _sem_weights = df_relabel.groupby('new_v3_type')['class_weight'].max().to_dict()

    # Map df_ddi_filtered['type'] -> semantic string
    df_ddi_filtered = df_ddi_filtered.copy()
    df_ddi_filtered['semantic_type'] = (
        df_ddi_filtered['type'].astype(int).map(_idx_to_semantic))
    _n_unmapped = df_ddi_filtered['semantic_type'].isna().sum()
    if _n_unmapped > 0:
        print(f'  WARNING: {_n_unmapped} DDI edges have no semantic mapping — dropping')
        df_ddi_filtered = df_ddi_filtered.dropna(
            subset=['semantic_type']).reset_index(drop=True)

    # Build contiguous integer mapping for semantic types
    _sorted_sem = sorted(df_ddi_filtered['semantic_type'].unique())
    SEMANTIC_LABEL_MAP = {name: i for i, name in enumerate(_sorted_sem)}
    SEMANTIC_WEIGHT_MAP = {name: _sem_weights.get(name, 1.0) for name in _sorted_sem}

    d1_raw = df_ddi_filtered['d1'].astype(int).values
    d2_raw = df_ddi_filtered['d2'].astype(int).values
    types_raw = (
        df_ddi_filtered['semantic_type'].map(SEMANTIC_LABEL_MAP).values.astype(int))

    # Keep EVERY raw row as a supervision/evaluation edge (no dedup)
    data['drug', 'interacts_with', 'drug'].edge_index = torch.stack([
        torch.tensor(d1_raw, dtype=torch.long),
        torch.tensor(d2_raw, dtype=torch.long),
    ], dim=0)
    data['drug', 'interacts_with', 'drug'].edge_attr = torch.tensor(
        types_raw, dtype=torch.long)

    # ── Deduplicated MP graph (canonical, bidirectional, untyped) ──
    d_min = np.minimum(d1_raw, d2_raw)
    d_max = np.maximum(d1_raw, d2_raw)

    seen = set()
    keep_idx = []
    for i in range(len(d_min)):
        pair = (d_min[i], d_max[i])
        if pair not in seen:
            seen.add(pair)
            keep_idx.append(i)
    keep_idx = np.array(keep_idx)

    d1_canon = torch.tensor(d_min[keep_idx], dtype=torch.long)
    d2_canon = torch.tensor(d_max[keep_idx], dtype=torch.long)

    bidir_src = torch.cat([d1_canon, d2_canon])
    bidir_dst = torch.cat([d2_canon, d1_canon])
    data.mp_ddi_edge_index = torch.stack([bidir_src, bidir_dst], dim=0)

    # Store semantic label metadata on the data object
    data.semantic_label_map = SEMANTIC_LABEL_MAP
    data.semantic_weight_map = SEMANTIC_WEIGHT_MAP
    data.semantic_class_names = {v: k for k, v in SEMANTIC_LABEL_MAP.items()}

    # L1 (coarse category) mapping: new_v3_type -> major_category
    _sem_to_cat = df_relabel.groupby('new_v3_type')['major_category'].first().to_dict()
    data.sem_to_category = _sem_to_cat

    return data
