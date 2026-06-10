"""
splits.py — data splitting and negative sampling utilities.

Extracted verbatim from CELL 4 and CELL 5 of info-ddi.ipynb.

Public API
----------
canonicalize_pair(a, b) -> tuple
sample_negatives_for_split(...) -> list
sample_negatives_with_tanimoto(...) -> list
sample_constrained_negatives(...) -> list
build_stage1_split(...) -> tuple
build_cluster_split(data_full) -> dict
build_edge_splits(data_full, train_drugs_set, val_drugs_set, test_drugs_set) -> dict
"""

import copy

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from info_ddi.utils.helpers import canonicalize_pair


# ══════════════════════════════════════════════════════════════
# Negative Sampling
# ══════════════════════════════════════════════════════════════

def sample_negatives_for_split(drug_set_a, drug_set_b, positive_set,
                                num_neg, rng, same_set=False):
    """Sample negative canonical pairs for a specific split.

    Args:
        drug_set_a: list of drug IDs for source side.
        drug_set_b: list of drug IDs for destination side.
        positive_set: set of canonical (min,max) tuples of ALL known positives.
        num_neg: number of negatives to sample.
        rng: numpy random state.
        same_set: if True, a and b are same set (e.g. train×train), avoid self-loops.

    Returns:
        list of (src, dst) canonical negative pairs.
    """
    drug_list_a = list(drug_set_a)
    drug_list_b = list(drug_set_b)
    negatives = set()
    max_attempts = num_neg * 20  # Safety limit
    attempts = 0
    while len(negatives) < num_neg and attempts < max_attempts:
        batch_size = min(num_neg * 3, max_attempts - attempts)
        src_batch = rng.choice(drug_list_a, size=batch_size)
        dst_batch = rng.choice(drug_list_b, size=batch_size)
        for s, d in zip(src_batch, dst_batch):
            if s == d:
                continue  # No self-loops
            pair = canonicalize_pair(int(s), int(d))
            if pair not in positive_set and pair not in negatives:
                negatives.add(pair)
                if len(negatives) >= num_neg:
                    break
        attempts += batch_size
    neg_list = list(negatives)
    if len(neg_list) < num_neg:
        print(f'  WARNING: Only sampled {len(neg_list)}/{num_neg} negatives '
              f'(pool too small or too many collisions)')
    return neg_list


def sample_negatives_with_tanimoto(drug_set_a, drug_set_b, positive_set,
                                    num_neg, rng, sim_matrix,
                                    max_sim=0.65, same_set=False):
    """Sample negatives filtered by maximum Tanimoto similarity.

    Pairs with Tanimoto similarity >= max_sim are excluded to ensure
    negatives are structurally distinct from positives.

    Args:
        drug_set_a, drug_set_b: source and destination drug ID sets.
        positive_set: set of canonical positive pair tuples.
        num_neg: target number of negatives.
        rng: numpy random state.
        sim_matrix (np.ndarray): precomputed [N, N] Tanimoto similarity matrix.
        max_sim (float): maximum allowed similarity (exclusive).
        same_set (bool): whether a and b are the same set.

    Returns:
        list of (src, dst) canonical negative pairs.
    """
    drug_list_a = list(drug_set_a)
    drug_list_b = list(drug_set_b)
    negatives = set()
    max_attempts = num_neg * 50
    attempts = 0

    while len(negatives) < num_neg and attempts < max_attempts:
        batch_size = min(num_neg * 3, max_attempts - attempts)
        src_batch = rng.choice(drug_list_a, size=batch_size)
        dst_batch = rng.choice(drug_list_b, size=batch_size)

        for s, d in zip(src_batch, dst_batch):
            if s == d:
                continue
            # --- TANIMOTO FILTER CHECK ---
            if sim_matrix[s, d] >= max_sim:
                continue
            pair = canonicalize_pair(int(s), int(d))
            if pair not in positive_set and pair not in negatives:
                negatives.add(pair)
                if len(negatives) >= num_neg:
                    break
        attempts += batch_size

    if len(negatives) < num_neg:
        print(f'    ⚠ Could only sample {len(negatives)}/{num_neg} negatives '
              f'at threshold {max_sim}')
    return list(negatives)


def sample_constrained_negatives(drug_set_a, drug_set_b, positive_set,
                                  pos_edges_list, num_neg, rng, same_set=False):
    """Degree-weighted hard negative sampling (ablation variant).

    Samples drug pairs proportional to their degree in the positive graph,
    producing structurally harder negatives.

    Args:
        drug_set_a, drug_set_b: source and destination drug ID sets.
        positive_set: set of canonical positive pair tuples.
        pos_edges_list: list of [src, dst] positive edges (for degree counting).
        num_neg: target number of negatives.
        rng: numpy random state.
        same_set (bool): whether a and b are the same set.

    Returns:
        list of (src, dst) canonical negative pairs.
    """
    degrees = {}
    for s, d in pos_edges_list:
        degrees[s] = degrees.get(s, 0) + 1
        degrees[d] = degrees.get(d, 0) + 1

    a_list = list(drug_set_a)
    b_list = list(drug_set_b)

    # Add +1 smoothing to avoid 0 probability
    a_probs = np.array([degrees.get(d, 0) + 1 for d in a_list], dtype=np.float64)
    b_probs = np.array([degrees.get(d, 0) + 1 for d in b_list], dtype=np.float64)
    a_probs /= a_probs.sum()
    b_probs /= b_probs.sum()

    negatives = set()
    max_attempts = num_neg * 30
    attempts = 0

    while len(negatives) < num_neg and attempts < max_attempts:
        batch_size = min(num_neg, max_attempts - attempts)
        src_batch = rng.choice(a_list, size=batch_size, p=a_probs)
        dst_batch = rng.choice(b_list, size=batch_size, p=b_probs)
        for s, d in zip(src_batch, dst_batch):
            if s == d:
                continue
            pair = canonicalize_pair(int(s), int(d))
            if pair not in positive_set and pair not in negatives:
                negatives.add(pair)
                if len(negatives) >= num_neg:
                    break
        attempts += batch_size

    return list(negatives)


# ══════════════════════════════════════════════════════════════
# Stage-1 split builder
# ══════════════════════════════════════════════════════════════

def build_stage1_split(pos_edges, pos_attrs, neg_pairs, device):
    """Build Stage 1 evaluation tensors with both positives and negatives.

    Args:
        pos_edges: list of [src, dst] positive edges.
        pos_attrs: list of integer DDI type labels for positives.
        neg_pairs: list of (src, dst) canonical negative pairs.
        device: torch device.

    Returns:
        edge_index (LongTensor): [2, N]
        binary_labels (FloatTensor): [N]  — 1 for pos, 0 for neg
        type_attrs (LongTensor): [N]  — DDI type for pos, -1 for neg
    """
    pos_src = [e[0] for e in pos_edges]
    pos_dst = [e[1] for e in pos_edges]
    neg_src = [p[0] for p in neg_pairs]
    neg_dst = [p[1] for p in neg_pairs]

    all_src = pos_src + neg_src
    all_dst = pos_dst + neg_dst

    edge_index = torch.tensor([all_src, all_dst], dtype=torch.long, device=device)
    binary_labels = torch.cat([
        torch.ones(len(pos_edges), dtype=torch.float32, device=device),
        torch.zeros(len(neg_pairs), dtype=torch.float32, device=device),
    ])

    # Type attrs: real type for positives, -1 for negatives
    type_attrs = torch.cat([
        torch.tensor(pos_attrs, dtype=torch.long, device=device),
        torch.full((len(neg_pairs),), -1, dtype=torch.long, device=device),
    ])

    return edge_index, binary_labels, type_attrs


# ══════════════════════════════════════════════════════════════
# Cluster-based drug split
# ══════════════════════════════════════════════════════════════

def build_cluster_split(data_full, train_frac=0.8, val_frac=0.1, seed=42):
    """Fingerprint-based structural clustering split.

    Clusters drugs by Tanimoto distance (Jaccard metric on PubChem
    fingerprints) using average-linkage hierarchical clustering with a
    distance threshold of 0.7, then greedily assigns clusters to
    train / val / test to honour the requested fractions.

    Args:
        data_full (HeteroData): Full graph (all drugs, no train filter).
        train_frac (float): Target fraction of drugs in train.
        val_frac (float): Target fraction of drugs in val.
        seed (int): Random seed for reproducibility.

    Returns:
        dict with keys:
            'train_drugs', 'val_drugs', 'test_drugs' — list of drug IDs
            'train_drugs_set', 'val_drugs_set', 'test_drugs_set' — sets
            'cluster_to_drugs' — dict mapping cluster ID -> list of drug IDs
            'sorted_clusters' — cluster IDs sorted by size (desc)
            'num_drugs' — total drug count
    """
    num_drugs = data_full['drug'].num_nodes
    pubchem_np = data_full['drug'].xpubchem.cpu().numpy()

    print(f'Computing pairwise Tanimoto distances for {num_drugs} drugs...')
    tanimoto_dist = pdist(pubchem_np, metric='jaccard')
    Z = linkage(tanimoto_dist, method='average')
    clusters = fcluster(Z, t=0.7, criterion='distance')

    cluster_to_drugs = {}
    for drug_id, cid in enumerate(clusters):
        cluster_to_drugs.setdefault(cid, []).append(drug_id)

    sorted_clusters = sorted(
        cluster_to_drugs.keys(),
        key=lambda c: len(cluster_to_drugs[c]),
        reverse=True,
    )

    np.random.seed(seed)
    train_drugs, val_drugs, test_drugs = [], [], []
    target_train = int(num_drugs * train_frac)
    target_val = int(num_drugs * val_frac)

    for cid in sorted_clusters:
        drugs = cluster_to_drugs[cid]
        if len(train_drugs) + len(drugs) <= target_train:
            train_drugs.extend(drugs)
        elif len(val_drugs) + len(drugs) <= target_val:
            val_drugs.extend(drugs)
        else:
            test_drugs.extend(drugs)

    print(
        f'Fingerprint cluster split — Train: {len(train_drugs)}, '
        f'Val: {len(val_drugs)}, Test: {len(test_drugs)}, '
        f'Clusters: {len(cluster_to_drugs)}'
    )

    train_drugs_set = set(train_drugs)
    val_drugs_set = set(val_drugs)
    test_drugs_set = set(test_drugs)

    assert train_drugs_set.isdisjoint(val_drugs_set), 'Train/Val drug overlap!'
    assert train_drugs_set.isdisjoint(test_drugs_set), 'Train/Test drug overlap!'
    assert val_drugs_set.isdisjoint(test_drugs_set), 'Val/Test drug overlap!'
    assert len(train_drugs_set) + len(val_drugs_set) + len(test_drugs_set) == num_drugs
    print('✓ Drug split assertion passed (no cross-split contamination)')

    return {
        'train_drugs': train_drugs,
        'val_drugs': val_drugs,
        'test_drugs': test_drugs,
        'train_drugs_set': train_drugs_set,
        'val_drugs_set': val_drugs_set,
        'test_drugs_set': test_drugs_set,
        'cluster_to_drugs': cluster_to_drugs,
        'sorted_clusters': sorted_clusters,
        'num_drugs': num_drugs,
    }


def build_edge_splits(data_full, train_drugs_set, val_drugs_set, test_drugs_set):
    """Assign each DDI edge to the appropriate inductive split bucket.

    Edge type assignment matrix (rows = src drug set, cols = dst drug set):
        train × train  -> train
        train × val    -> s1_val   (semi-inductive: one seen drug)
        train × test   -> s1_test
        val × val      -> s2_val   (strict inductive: both unseen)
        test × test    -> s2_test
        val × test     -> DROPPED  (no mixing)

    Args:
        data_full (HeteroData): Full graph with all edges.
        train_drugs_set, val_drugs_set, test_drugs_set (set): drug ID sets.

    Returns:
        dict with lists for each split:
            'train_edges', 'train_attrs',
            's1_val_edges', 's1_val_attrs',
            's2_val_edges', 's2_val_attrs',
            's1_test_edges', 's1_test_attrs',
            's2_test_edges', 's2_test_attrs',
            'all_positive_pairs' (set of canonical tuples)
    """
    ddi_key = ('drug', 'interacts_with', 'drug')
    edge_index_full = data_full[ddi_key].edge_index
    edge_attr_full = data_full[ddi_key].edge_attr

    train_edges, train_attrs = [], []
    s1_val_edges, s1_val_attrs = [], []
    s2_val_edges, s2_val_attrs = [], []
    s1_test_edges, s1_test_attrs = [], []
    s2_test_edges, s2_test_attrs = [], []
    all_positive_pairs = set()

    for i in range(edge_index_full.size(1)):
        s = edge_index_full[0, i].item()
        d = edge_index_full[1, i].item()
        a = edge_attr_full[i].item()
        pair = canonicalize_pair(s, d)
        all_positive_pairs.add(pair)

        s_train = s in train_drugs_set
        d_train = d in train_drugs_set
        s_val = s in val_drugs_set
        d_val = d in val_drugs_set
        s_test = s in test_drugs_set
        d_test = d in test_drugs_set

        if s_train and d_train:
            train_edges.append([s, d]); train_attrs.append(a)
        elif (s_train and d_val) or (s_val and d_train):
            s1_val_edges.append([s, d]); s1_val_attrs.append(a)
        elif (s_train and d_test) or (s_test and d_train):
            s1_test_edges.append([s, d]); s1_test_attrs.append(a)
        elif s_val and d_val:
            s2_val_edges.append([s, d]); s2_val_attrs.append(a)
        elif s_test and d_test:
            s2_test_edges.append([s, d]); s2_test_attrs.append(a)
        # val×test edges intentionally dropped

    return {
        'train_edges': train_edges, 'train_attrs': train_attrs,
        's1_val_edges': s1_val_edges, 's1_val_attrs': s1_val_attrs,
        's2_val_edges': s2_val_edges, 's2_val_attrs': s2_val_attrs,
        's1_test_edges': s1_test_edges, 's1_test_attrs': s1_test_attrs,
        's2_test_edges': s2_test_edges, 's2_test_attrs': s2_test_attrs,
        'all_positive_pairs': all_positive_pairs,
    }
