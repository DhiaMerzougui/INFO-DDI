"""
train.py — training loops for info-ddi.

Extracted verbatim from CELL 6 and CELL 8 of info-ddi.ipynb.

Public API
----------
eval_binary(model, eval_d, edge_index, labels, threshold=0.5) -> dict
run_training(...)                  — single run training loop
run_seed_experiment(seed, ...)     — full experiment including split + training
"""

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from torch_geometric.utils import dropout_edge

from info_ddi.data.graph_builder import build_heterodata
from info_ddi.models.gnn import SharedDrugEncoder
from info_ddi.models.heads import BinaryBouncer
from info_ddi.training.losses import EarlyStopping
from info_ddi.training.splits import (
    build_cluster_split,
    build_edge_splits,
    build_stage1_split,
    sample_negatives_for_split,
)
from info_ddi.utils.helpers import canonicalize_pair, prepare_x_dict, set_global_seed

DDI_KEY = ('drug', 'interacts_with', 'drug')


# ══════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════

def eval_binary(model, eval_d, edge_index, labels, threshold=0.5):
    """Evaluate binary classification metrics.

    Uses eval_d[DDI_KEY].edge_index as the eval MP graph.

    Args:
        model (BinaryBouncer): Model to evaluate.
        eval_d (HeteroData): Evaluation graph.
        edge_index (LongTensor): [2, E] edge indices to score.
        labels (FloatTensor): [E] binary ground-truth labels.
        threshold (float): Probability threshold for positive prediction.

    Returns:
        dict with keys: roc_auc, pr_auc, f1, precision, recall,
                        tp, fp, tn, fn, probs.
    """
    x_d = prepare_x_dict(eval_d)
    eval_mp = eval_d[DDI_KEY].edge_index
    logits, _, _, _ = model(x_d, eval_d.edge_index_dict, eval_mp, edge_index)
    probs = torch.sigmoid(logits).cpu().numpy()
    labels_np = labels.cpu().numpy()
    preds = (probs >= threshold).astype(int)

    results = {}
    try:
        results['roc_auc'] = roc_auc_score(labels_np, probs)
    except Exception:
        results['roc_auc'] = 0.0
    try:
        results['pr_auc'] = average_precision_score(labels_np, probs)
    except Exception:
        results['pr_auc'] = 0.0
    results['f1'] = f1_score(labels_np, preds)
    results['precision'] = precision_score(labels_np, preds, zero_division=0)
    results['recall'] = recall_score(labels_np, preds, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels_np, preds, labels=[0, 1]).ravel()
    results['tp'], results['fp'] = tp, fp
    results['tn'], results['fn'] = tn, fn
    results['probs'] = probs
    return results


# ══════════════════════════════════════════════════════════════
# Core training loop
# ══════════════════════════════════════════════════════════════

def run_training(bouncer, data, train_data, eval_data, device,
                 mp_bidir_edge_index, s1_train_edge_index, s1_train_binary_labels,
                 val_s1_ei, val_s1_labels, val_all_ei, val_all_labels,
                 num_drugs, epochs=200, patience=20, sup_fraction=0.8):
    """Train the BinaryBouncer model.

    Args:
        bouncer (BinaryBouncer): Model to train (modified in-place).
        data (HeteroData): Training metadata graph (metadata edges only).
        train_data (HeteroData): Training graph with MP DDI topology.
        eval_data (HeteroData): Evaluation graph (full metadata + train MP).
        device: torch device.
        mp_bidir_edge_index (LongTensor): Bidirectional MP DDI edge index.
        s1_train_edge_index (LongTensor): Supervision edge index.
        s1_train_binary_labels (FloatTensor): Supervision binary labels.
        val_s1_ei, val_s1_labels: S1 validation edges and labels.
        val_all_ei, val_all_labels: Combined val edges and labels (for threshold).
        num_drugs (int): Total number of drug nodes.
        epochs (int): Maximum training epochs.
        patience (int): Early stopping patience.
        sup_fraction (float): Fraction of train edges used as supervision.

    Returns:
        best_thresh (float): Optimal classification threshold.
        best_score (float): Best validation ROC-AUC.
    """
    s1_optimizer = torch.optim.AdamW(
        bouncer.parameters(), lr=1e-3, weight_decay=1e-4)
    s1_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        s1_optimizer, T_max=epochs, eta_min=1e-6)
    s1_early_stopping = EarlyStopping(patience=patience)
    s1_criterion = nn.BCEWithLogitsLoss()

    print(f"\n{'='*70}")
    print('  STAGE 1 TRAINING — THE BOUNCER')
    print(f"{'='*70}")

    for epoch in range(1, epochs + 1):
        bouncer.train()
        s1_optimizer.zero_grad()

        # Edge dropout on MP graph
        dropped_edge_index, _ = dropout_edge(
            mp_bidir_edge_index, p=0.2, training=True)

        # Node blinding
        blind_mask = torch.rand(num_drugs, device=device) < 0.05
        mp_keep_mask = ~(blind_mask[dropped_edge_index[0]] | blind_mask[dropped_edge_index[1]])
        blinded_edge_index = dropped_edge_index[:, mp_keep_mask]

        if epoch == 1:
            n_before = dropped_edge_index.size(1)
            n_after = blinded_edge_index.size(1)
            n_blinded = blind_mask.sum().item()
            print(f'  Node blinding: {n_blinded} nodes blinded, '
                  f'MP edges: {n_before} → {n_after} ({n_before - n_after} removed)')

        x_dict_train = prepare_x_dict(train_data)
        logits, _, _, _ = bouncer(
            x_dict_train, data.edge_index_dict,
            blinded_edge_index, s1_train_edge_index)

        loss = s1_criterion(logits, s1_train_binary_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bouncer.parameters(), 1.0)
        s1_optimizer.step()

        # Validation
        bouncer.eval()
        with torch.no_grad():
            val_results = eval_binary(bouncer, eval_data, val_s1_ei, val_s1_labels)
            primary_metric = val_results['roc_auc']

        s1_scheduler.step()
        s1_early_stopping(primary_metric, bouncer)

        if epoch % 5 == 0 or epoch == 1:
            print(f'  Ep {epoch:03d} | LR: {s1_optimizer.param_groups[0]["lr"]:.5f} | '
                  f'Loss: {loss.item():.4f} | '
                  f'ROC: {val_results["roc_auc"]:.4f} | PR: {val_results["pr_auc"]:.4f} | '
                  f'F1: {val_results["f1"]:.4f}')

        if s1_early_stopping.early_stop:
            print(f'\n  Early stopping at Epoch {epoch}. '
                  f'Best ROC-AUC: {s1_early_stopping.best_score:.4f}')
            bouncer.load_state_dict(s1_early_stopping.best_state)
            break

    if s1_early_stopping.best_state is not None:
        bouncer.load_state_dict(s1_early_stopping.best_state)
        print(f'  Loaded best Stage 1 model '
              f'(ROC-AUC: {s1_early_stopping.best_score:.4f})')

    # ── Threshold tuning on validation ──────────────────────────
    bouncer.eval()
    with torch.no_grad():
        val_full = eval_binary(bouncer, eval_data, val_all_ei, val_all_labels)
        val_probs = val_full['probs']
        val_labels_np = val_all_labels.cpu().numpy()

    RECALL_FLOOR = 0.75
    best_thresh = 0.5
    best_f1 = 0.0
    for t in np.arange(0.05, 0.9, 0.01):
        preds = (val_probs >= t).astype(int)
        rec = recall_score(val_labels_np, preds, zero_division=0)
        if rec < RECALL_FLOOR:
            continue
        f1 = f1_score(val_labels_np, preds)
        if f1 > best_f1:
            best_f1 = f1
            best_thresh = t
    if best_f1 == 0.0:
        best_thresh = 0.05
        preds = (val_probs >= best_thresh).astype(int)
        best_f1 = f1_score(val_labels_np, preds)
        print(f'  ⚠ No threshold met recall floor {RECALL_FLOOR:.0%}; '
              f'using fallback {best_thresh:.2f}')
    final_preds = (val_probs >= best_thresh).astype(int)
    final_recall = recall_score(val_labels_np, final_preds, zero_division=0)
    print(f'\n  Optimal threshold (recall≥{RECALL_FLOOR:.0%}): {best_thresh:.2f} '
          f'→ F1={best_f1:.4f}, Recall={final_recall:.4f}')

    return best_thresh, s1_early_stopping.best_score


# ══════════════════════════════════════════════════════════════
# Full experiment: split + build + train + evaluate
# ══════════════════════════════════════════════════════════════

def run_seed_experiment(seed, data_full, num_drugs, sorted_clusters,
                        cluster_to_drugs, base_path=None):
    """Run a complete reproducibility experiment for a single random seed.

    Performs drug splitting, graph construction, negative sampling,
    model initialisation, training, and test evaluation.

    Args:
        seed (int): Random seed.
        data_full (HeteroData): Pre-built full graph (all drugs).
        num_drugs (int): Total number of drug nodes.
        sorted_clusters (list): Cluster IDs sorted by size (from build_cluster_split).
        cluster_to_drugs (dict): cluster_id -> list of drug IDs.
        base_path (str | None): Data path forwarded to build_heterodata.

    Returns:
        dict with keys 'Test S1' and 'Test S2', each containing metric dicts.
    """
    print(f"\n{'='*70}\n  STARTING EXPERIMENT WITH SEED {seed}\n{'='*70}")
    set_global_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Re-split drugs
    train_drugs, val_drugs, test_drugs = [], [], []
    target_train = int(num_drugs * 0.8)
    target_val = int(num_drugs * 0.1)

    for cid in sorted_clusters:
        drugs = cluster_to_drugs[cid]
        if len(train_drugs) + len(drugs) <= target_train:
            train_drugs.extend(drugs)
        elif len(val_drugs) + len(drugs) <= target_val:
            val_drugs.extend(drugs)
        else:
            test_drugs.extend(drugs)

    train_drugs_set = set(train_drugs)
    val_drugs_set = set(val_drugs)
    test_drugs_set = set(test_drugs)
    train_drug_ids = torch.tensor(train_drugs, dtype=torch.long)

    # 2. Build training graph topology (zero leakage)
    data = build_heterodata(
        train_drug_ids=train_drug_ids, base_path=base_path).to(device)

    num_atc_nodes = data['atc'].num_nodes if 'atc' in data.node_types else 0
    num_dme_nodes = data['dme'].num_nodes if 'dme' in data.node_types else 0
    num_dtt_nodes = data['dtt'].num_nodes if 'dtt' in data.node_types else 0
    atc_feat_dim = (
        data['atc'].x.size(1)
        if ('atc' in data.node_types
            and hasattr(data['atc'], 'x')
            and data['atc'].x is not None)
        else 16
    )
    atc_vocab_sizes = data_full.atc_vocab_sizes

    # 3. Create true edge splits
    edge_splits = build_edge_splits(
        data_full, train_drugs_set, val_drugs_set, test_drugs_set)
    train_edges = edge_splits['train_edges']
    train_attrs = edge_splits['train_attrs']
    s1_val_edges = edge_splits['s1_val_edges']
    s1_val_attrs = edge_splits['s1_val_attrs']
    s2_val_edges = edge_splits['s2_val_edges']
    s2_val_attrs = edge_splits['s2_val_attrs']
    s1_test_edges = edge_splits['s1_test_edges']
    s1_test_attrs = edge_splits['s1_test_attrs']
    s2_test_edges = edge_splits['s2_test_edges']
    s2_test_attrs = edge_splits['s2_test_attrs']
    all_positive_pairs = edge_splits['all_positive_pairs']

    # 4. Negative sampling (seed-dependent)
    rng = np.random.RandomState(seed)
    train_neg = sample_negatives_for_split(
        train_drugs_set, train_drugs_set, all_positive_pairs,
        len(train_edges), rng, True)
    s1_val_neg = sample_negatives_for_split(
        train_drugs_set, val_drugs_set, all_positive_pairs,
        len(s1_val_edges), rng)
    s2_val_neg = sample_negatives_for_split(
        val_drugs_set, val_drugs_set, all_positive_pairs,
        len(s2_val_edges), rng, True)
    s1_test_neg = sample_negatives_for_split(
        train_drugs_set, test_drugs_set, all_positive_pairs,
        len(s1_test_edges), rng)
    s2_test_neg = sample_negatives_for_split(
        test_drugs_set, test_drugs_set, all_positive_pairs,
        len(s2_test_edges), rng, True)

    # 5. Message passing vs supervision split
    train_edge_index = torch.tensor(
        train_edges, dtype=torch.long).t().contiguous().to(device)
    SUP_FRACTION = 0.8
    n_train = train_edge_index.size(1)

    perm = torch.randperm(n_train, device=device)
    n_mp = int(n_train * (1.0 - SUP_FRACTION))
    mp_idx, sup_idx = perm[:n_mp], perm[n_mp:]

    mp_edge_index = train_edge_index[:, mp_idx]
    sup_edge_index = train_edge_index[:, sup_idx]

    mp_bidir_src = torch.cat([mp_edge_index[0], mp_edge_index[1]])
    mp_bidir_dst = torch.cat([mp_edge_index[1], mp_edge_index[0]])
    mp_bidir_edge_index = torch.stack(
        [mp_bidir_src, mp_bidir_dst], dim=0).to(device)

    eval_mp_bidir_src = torch.cat([train_edge_index[0], train_edge_index[1]])
    eval_mp_bidir_dst = torch.cat([train_edge_index[1], train_edge_index[0]])
    eval_mp_bidir_edge_index = torch.stack(
        [eval_mp_bidir_src, eval_mp_bidir_dst], dim=0).to(device)

    train_data = copy.copy(data)
    train_data[DDI_KEY].edge_index = mp_bidir_edge_index
    eval_data = copy.copy(data_full).to(device)
    eval_data[DDI_KEY].edge_index = eval_mp_bidir_edge_index

    # Prepare supervision tensors
    s1_train_pos_edges = [
        [sup_edge_index[0, i].item(), sup_edge_index[1, i].item()]
        for i in range(sup_edge_index.size(1))
    ]
    s1_train_neg_edges = [[p[0], p[1]] for p in train_neg[:len(s1_train_pos_edges)]]
    s1_train_all_edges = s1_train_pos_edges + s1_train_neg_edges
    s1_train_all_labels = [1.0] * len(s1_train_pos_edges) + [0.0] * len(s1_train_neg_edges)

    s1_train_edge_index = torch.tensor(
        s1_train_all_edges, dtype=torch.long).t().contiguous().to(device)
    s1_train_binary_labels = torch.tensor(
        s1_train_all_labels, dtype=torch.float32).to(device)

    val_s1_ei, val_s1_labels, _ = build_stage1_split(
        s1_val_edges, s1_val_attrs, s1_val_neg, device)
    val_all_ei, val_all_labels, _ = build_stage1_split(
        s1_val_edges + s2_val_edges,
        s1_val_attrs + s2_val_attrs,
        s1_val_neg + s2_val_neg,
        device)
    test_s1_ei, test_s1_labels, _ = build_stage1_split(
        s1_test_edges, s1_test_attrs, s1_test_neg, device)
    test_s2_ei, test_s2_labels, _ = build_stage1_split(
        s2_test_edges, s2_test_attrs, s2_test_neg, device)

    # 6. Initialise fresh models (seed-dependent init)
    encoder = SharedDrugEncoder(
        num_atc_nodes, num_dme_nodes, num_dtt_nodes,
        atc_feat_dim=atc_feat_dim, atc_vocab_sizes=atc_vocab_sizes,
        hidden_dim=256).to(device)
    bouncer = BinaryBouncer(encoder).to(device)

    # 7. Train
    best_thresh, _ = run_training(
        bouncer=bouncer,
        data=data,
        train_data=train_data,
        eval_data=eval_data,
        device=device,
        mp_bidir_edge_index=mp_bidir_edge_index,
        s1_train_edge_index=s1_train_edge_index,
        s1_train_binary_labels=s1_train_binary_labels,
        val_s1_ei=val_s1_ei,
        val_s1_labels=val_s1_labels,
        val_all_ei=val_all_ei,
        val_all_labels=val_all_labels,
        num_drugs=num_drugs,
    )

    # 8. Test evaluation
    bouncer.eval()
    with torch.no_grad():
        r_s1 = eval_binary(bouncer, eval_data, test_s1_ei, test_s1_labels,
                            threshold=best_thresh)
        r_s2 = eval_binary(bouncer, eval_data, test_s2_ei, test_s2_labels,
                            threshold=best_thresh)

    return {'Test S1': r_s1, 'Test S2': r_s2}


# ══════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════

def main(base_path=None, seeds=(42, 123, 456)):
    """Run multi-seed reproducibility experiment and print a report.

    Args:
        base_path (str | None): Path to the data CSV directory.
        seeds (tuple[int]): Random seeds to evaluate.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Build full graph (no train filter) for clustering + edge splitting
    data_full = build_heterodata(train_drug_ids=None, base_path=base_path)

    split_info = build_cluster_split(data_full)
    num_drugs = split_info['num_drugs']
    sorted_clusters = split_info['sorted_clusters']
    cluster_to_drugs = split_info['cluster_to_drugs']

    data_full = data_full.to(device)

    all_metrics_list = []
    for s in seeds:
        seed_results = run_seed_experiment(
            seed=s,
            data_full=data_full,
            num_drugs=num_drugs,
            sorted_clusters=sorted_clusters,
            cluster_to_drugs=cluster_to_drugs,
            base_path=base_path,
        )
        for split_name, metrics in seed_results.items():
            all_metrics_list.append({
                'Seed': s,
                'Split': split_name,
                'ROC-AUC': metrics['roc_auc'],
                'PR-AUC': metrics['pr_auc'],
                'F1': metrics['f1'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
            })

    df_results = pd.DataFrame(all_metrics_list)
    agg_df = df_results.groupby('Split').agg(['mean', 'std'])

    print('\n\n' + '='*60)
    print('  MULTI-SEED REPRODUCIBILITY REPORT')
    print('='*60)
    for split in ['Test S1', 'Test S2']:
        print(f'\n[{split}]')
        for metric in ['ROC-AUC', 'PR-AUC', 'F1', 'Precision', 'Recall']:
            mean_val = agg_df.loc[split, (metric, 'mean')]
            std_val = agg_df.loc[split, (metric, 'std')]
            print(f'  {metric:10s}: {mean_val:.4f} ± {std_val:.4f}')
    print('='*60)


if __name__ == '__main__':
    main()
