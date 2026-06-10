# Draft Notebooks — Design Journey

This directory contains three experimental notebooks representing the evolution of the
`info-ddi` architecture from its first working prototype through to the pre-final pivot
that preceded the version committed to `src/`. They are preserved here for reference —
to understand what was tried, what the reasoning was, and what was ultimately abandoned
and why.

---

## Table of Contents

- [v7.0.4-fixed — Full Two-Branch Architecture (Apr 27, 2026)](#v704-fixed)
- [v8.1-info-ddi — Hyperbolic ATC Activated, Minor Fixes (Apr 28, 2026)](#v81-info-ddi)
- [v8.9 results — Unified Encoder Pivot (May 03, 2026)](#v89-results)
- [Cross-version Comparison](#cross-version-comparison)

---

## v7.0.4-fixed

**File:** `v7.0.4-fixed.ipynb` · **Date:** Apr 27, 2026

### What was tried

This is the earliest surviving draft and the most architecturally complex version. It
introduced every major experimental component that was later systematically removed.

**Graph construction:**
- `build_bio_similarity_edges()` — computes a dense pairwise drug–drug similarity score
  from three biological channels: ATC code prefix overlap (weighted 0.5), DME Jaccard
  similarity (0.25), and DTT Jaccard similarity (0.25). Top-`k` edges per drug (default
  `k=10`) with a minimum score threshold (default 0.25) are retained as a
  `('drug', 'bio_similar_to', 'drug')` relation stored in the `HeteroData` graph. Each
  edge carries a 5-dimensional attribute vector: `[overall_score, atc_sim, dme_sim, dtt_sim, evidence_count]`.
- **Canonical-pair DDI deduplication** — before storing DDI edges in the graph,
  duplicate undirected pairs were collapsed via `(min(d1,d2), max(d1,d2))` and
  `seen = set()`. Only the first occurrence of each canonical pair survived. The
  retained edges used raw integer type labels that were then globally remapped to a
  contiguous range in the split construction cell.

**Model — `LateFusionEncoder` (two explicit branches):**

The encoder was split into two parallel, independent branches before any fusion:

- **`StructuralEncoder` (Branch 1):** Accepts PubChem fingerprints (881-bit) and
  MoLFormer embeddings (768-dim). The fingerprints pass through a self-gating mechanism
  — a small MLP produces a per-feature sigmoid mask applied to the raw fingerprints
  before projection, acting as learned feature selection. MoLFormer embeddings go
  through a separate 3-layer MLP. The two outputs are fused via a learned sigmoid gate.
  This branch also exposed a `contrastive_loss()` method that pushed the PubChem and
  MoLFormer projections of the same drug to align in embedding space (in-batch NT-Xent
  loss, temperature 0.1), used as an auxiliary training signal (`lambda_c = 0.1`).

- **`BiologicalEncoder` (Branch 2):** The metadata GNN. Used `RGCNConv` (Relational
  Graph Convolutional Network) for DDI message-passing, with the DDI edge type integer
  as the relation type. This was applied in two GNN layers. Alongside the RGCN, the
  branch ran SAGEConv over the ATC graph and a custom `BioSimilarityMP` over the
  `bio_similar_to` graph. DME and DTT reverse edges were handled by dedicated SAGEConv
  operators. Missing-data masks gated each bio stream (DME, DTT, ATC) to prevent
  spurious signal from drugs lacking that annotation.

- **`SubstructureInteraction` (optional, off by default):** A cross-attention mechanism
  applied to pairs of drugs at prediction time. The 881-bit PubChem fingerprint for a
  source drug was linearly projected into 16 group tokens of 64 dimensions each; the
  destination drug's tokens were used as keys and values in a 4-head multi-head
  attention, and vice versa. This was designed to model asymmetric pharmacophore
  complementarity — the intuition being that certain substructure patterns in drug A
  react specifically to patterns in drug B. It was gated via `use_substruct=False` in
  all training runs; the flag was never set to `True` in any saved execution.

- **`HyperbolicATCEncoder`** — Also present but turned off via `use_hyperbolic_atc=False`
  in v7 (flipped to `True` in v8.1, see below). When active, each of the four ATC
  hierarchy levels (L1–L4) was embedded in Euclidean space and then mapped to the
  Poincaré ball via the exponential map at the origin (`expmap0`). The four hyperbolic
  representations were then combined via sequential Möbius addition, and the result
  was projected back to Euclidean space via the logarithmic map (`logmap0`) before the
  final linear projection. The design intent was that the Poincaré ball's hyperbolic
  geometry naturally encodes hierarchical depth — items deeper in the ATC tree would
  cluster closer to the boundary, while the origin region represents the root.

**Decoder — `CrossMatrixFusionDecoder` (Stage 2 only):**

Stage 2 (DDI type classification, called `TypeSpecialist`) used a convolutional
cross-product decoder instead of a simple MLP. The fused embeddings for the source and
destination drugs were first routed through a `MultiStreamAttention` module that
attended over four streams (structural, DME, DTT, ATC prior) for each drug. Each drug's
attended representation was then projected to a lower-dimensional "cross-projection"
space (default 64-dim). The outer product of the source and destination cross-projections
formed a `[B, 1, 64, 64]` image, which was passed through two `Conv2d(1→8, kernel=(5,5))`
+ `MaxPool2d(2,2)` layers. The decoder read both the forward matrix (`src_c ⊗ dst_c`)
and its transpose (`dst_c ⊗ src_c`) to capture asymmetric interaction patterns, then
concatenated both flattened results. A global pair feature `[h_src || h_dst]` was
concatenated with the convolutional output before the final classifier MLP. Gradient
checkpointing was used to reduce memory during backward passes on large batches.

**Training setup:**
- Two-stage pipeline: Stage 1 (`BinaryBouncer`) for binary interaction detection,
  Stage 2 (`TypeSpecialist`) for DDI type classification on the pairs that passed Stage 1.
- Stage 2 encoder was initialized from Stage 1 weights (transfer learning).
- End-to-end evaluation used a unified `(num_ddi_types + 1)`-class space: class 0 =
  "no interaction", classes 1…N = DDI types shifted by +1.
- A `nearest_neighbors` lookup (cosine similarity over concatenated PubChem + MoLFormer)
  was pre-computed and passed to every forward call; this was intended to be used by the
  hyperbolic encoder as a neighborhood prior but was never consumed by any active code path
  in v7.
- The MP/supervision split was 70% message-passing / 30% supervision-only.
- `ReduceLROnPlateau` scheduler (factor 0.5, patience 5).
- Node blinding rate: 10% (`blind_mask` probability).

### Why it was interesting

The two-branch design had a strong conceptual foundation: structural features (what a
drug looks like chemically) and biological metadata (what a drug does at the cellular
level) are genuinely different kinds of knowledge, and keeping them as separate
representational streams throughout the network preserves their independence for
analysis. The `CrossMatrixFusionDecoder` took this further — the 2D cross-product
captures pairwise feature interactions between two drug embeddings in a way a
concatenation-then-MLP cannot represent directly. The contrastive alignment of PubChem
and MoLFormer embeddings was also principled: it encouraged the fingerprint projection
and the language-model projection to agree on a shared "chemical identity" space.
`HyperbolicATCEncoder` had solid geometric motivation: phylogenies, ontologies, and
hierarchical systems are more faithfully embedded in hyperbolic space than Euclidean
space, as hyperbolic volume grows exponentially with radius in a way that mirrors
tree-like branching.

### Why it was dropped or changed

The complexity had practical costs that outweighed the theoretical benefits:

- **`CrossMatrixFusionDecoder`** was memory-intensive: computing a `[B, 1, 64, 64]`
  image per pair scaled quadratically in `cross_dim`, and gradient checkpointing was
  required to fit it in GPU memory. In ablation flags in the cell (`USE_CROSS_FUSION`),
  the design was kept but never shown to conclusively outperform a simpler MLP head.
  It also required the separate DME, DTT, and ATC "stream" tensors to be passed all
  the way through to the decoder, creating tight coupling between encoder internals
  and the decoder input signature.

- **`BioSimilarityMP`** depended on the O(N²) `build_bio_similarity_edges()` pairwise
  similarity computation, which was a significant preprocessing bottleneck (~1163²
  drug pairs). The resulting edge graph was also dense and could not be cleanly filtered
  to train-only drugs without discarding large portions of edges, creating inductive
  leakage risk if the filter was applied incorrectly (the v7 code includes `FIX 1`
  comment documenting exactly this: an earlier version filtered only the source node,
  not both endpoints). The 5-dimensional edge attribute posed extra complexity in the
  training loop where `edge_type_dict` had to carry both `drug_drug` and `bio_similar_to`
  attributes to every forward call.

- **`RGCNConv`** for DDI message-passing required the DDI edge type integers to be
  consistent, contiguous, and synchronized between the MP graph and the encoder. The
  `FINAL_LABEL_MAP` remapping logic (to drop zero-shot classes) was applied after the
  drug split, meaning the encoder's `num_relations` parameter had to be determined at
  runtime and passed in — creating a fragile dependency chain. When canonical deduplication
  removed a duplicate edge, it potentially dropped the only occurrence of a rare type,
  contributing to zero-shot class proliferation.

- **`SubstructureInteraction`** was never enabled in any training run, suggesting it was
  implemented speculatively and then not pursued when the binary detection task was the
  primary bottleneck.

- **`HyperbolicATCEncoder`** was flagged off (`use_hyperbolic_atc=False`) in v7. When
  it was used, training required very small embedding initializations (`uniform(-0.001, 0.001)`)
  to keep points near the origin of the Poincaré ball during early training, but this
  made the initial gradients tiny and slowed convergence. The `lambda_imp` auxiliary
  loss (an ATC type prediction task) that was supposed to drive the hyperbolic encoder
  was set to `0.0` when HyperbolicATC was off, creating dead code in the training loop
  — see the `else: loss_imp = torch.tensor(0.0)` pattern.

- **Canonical-pair deduplication** meant that bidirectional DDI records in the CSV (where
  the same interaction appears as both `(A, B)` and `(B, A)`) were collapsed to one
  canonical direction. This reduced the supervision edge count and broke the per-split
  positive/negative balance when rare types had only one direction present in the data.
  It also required a multi-step remapping pipeline: global LABEL_MAP → post-split
  FINAL_LABEL_MAP → zero-shot class audit.

- The **end-to-end two-stage pipeline** added evaluation complexity: the `+1` class shift
  to accommodate "class 0 = no interaction" was only used in the `_e2e_eval()` function
  and had to be carefully not applied during Stage 2 training itself.

---

## v8.1-info-ddi

**File:** `v8.1-info-ddi.ipynb` · **Date:** Apr 28, 2026

### What was tried

v8.1 is structurally near-identical to v7. The code diff between the two is small:
the graph builder and all model classes are copied verbatim, with one key configuration
change and a handful of comment/fix annotations.

**What changed from v7:**

- **`use_hyperbolic_atc: True`** in the `CONFIG` dict. The `HyperbolicATCEncoder` was
  activated for the first time in a full training run. The `lambda_imp` auxiliary loss
  term was therefore live (`= 0.5`), and the ATC prediction auxiliary task was meant
  to supervise the Poincaré embeddings.
- **CSV filename fix** — v7 loaded `ddiinteractions.csv`, `drugatccodes.csv`, and
  `drugdmedttcounters.csv` (no underscores). v8.1 corrected these to `ddi_interactions.csv`,
  `drug_atc_codes.csv`, `drug_dme_dtt_counters.csv`, matching the actual Kaggle dataset
  filenames. This was a practical bug that prevented v7 from loading the data at all
  on the target dataset version.
- Minor comment annotations on the `missing_mask` sign convention (`True = absent` vs
  `True = present`) clarified the inversion done in `BiologicalEncoder.forward()`.

Everything else — `LateFusionEncoder`, `BioSimilarityMP`, `CrossMatrixFusionDecoder`,
`RGCNConv`, `SubstructureInteraction`, canonical-pair deduplication, the two-stage
pipeline — was retained unchanged.

### Why it was interesting

Activating `HyperbolicATCEncoder` was the primary experimental motivation for this
version. The ATC system is explicitly a 4-level anatomical-therapeutic-chemical
classification tree, and the test of whether Poincaré geometry gave a measurable
benefit over the flat Euclidean gated attention used in the final version was a
legitimate research question. Having `lambda_imp = 0.5` active meant the model was
now supervised at two levels simultaneously: binary interaction detection and ATC
hierarchy reconstruction, providing a richer gradient signal for the biological branch.

### Why it was dropped or changed

Activating the hyperbolic encoder revealed two practical problems that the v7 ablation
had obscured. First, the Poincaré-space operations (`expmap0`, `logmap0`, `mobius_add`)
are numerically unstable for embeddings that drift toward the boundary of the ball during
training — the `MIN_NORM = 1e-15` and `MAX_TANH = 1.0 - 1e-5` guards mitigated but did
not eliminate gradient instability on larger batches. Second, the `lambda_imp` auxiliary
loss required an ATC type prediction target that did not naturally exist in the data —
the code stub in the training loop has `else: loss_imp = torch.tensor(0.0)` with no
`if` branch filling it, indicating the auxiliary loss was never actually computed even
with `lambda_imp = 0.5` (the dead code was a silent bug). The hyperbolic encoder was
therefore training blind with respect to its intended supervision signal.

The remaining issues from v7 were unchanged and still present: the O(N²) bio-similarity
computation, the RGCN fragility, and the remapping pipeline complexity. At this point
the architecture had accumulated enough moving parts that identifying which component
was causing any specific failure required isolating each piece — leading directly to the
v8.9 refactor.

---

## v8.9 results

**File:** `v8.9 results.ipynb` · **Date:** May 03, 2026

### What was tried

v8.9 is a clean-break pivot. The version comment in `build_heterodata()` reads
_"v8.8: raw DDI supervision + deduplicated MP"_, documenting the two core structural
decisions that define this version.

**Graph construction:**

- **`_parse_list_field()` extracted as a proper utility** — the earlier versions had
  inline parsing logic in `_create_edge_index_and_mapping()` that handled three string
  formats (bracket-delimited, pipe-delimited, comma-delimited). v8.9 extracted this into
  a standalone function with explicit fallback handling for each case, including
  stripping quote characters from string elements. This is the function that became
  `parse_list_field()` in `src/info_ddi/data/preprocessing.py`.
- **`build_bio_similarity_edges()` removed entirely.** No `bio_similar_to` edge type
  is constructed. `build_heterodata()` accepts `**kwargs` and silently ignores
  `use_bio_similarity` and related flags for backward compatibility.
- **DDI edges are now RAW rows.** The canonical-pair deduplication block is gone.
  Every row in the CSV is kept as a supervision/evaluation edge. The bidirectional
  message-passing graph is still deduplicated, but it is stored separately as
  `data.mp_ddi_edge_index` and is type-unaware (no edge attributes carried).
- **Semantic relabeling from `ddi_relabeling_audit_v3.csv`.** Instead of using the
  raw numeric DDI type integers and remapping them post-split, `build_heterodata()`
  now maps all raw types to a coarser semantic vocabulary (`new_v3_type` column)
  with pre-computed class weights (`class_weight`). This merges pharmacologically
  similar interaction types before any split logic, eliminating zero-shot classes
  caused by rare raw types disappearing from supervision.

**Model:**

- **`LateFusionEncoder` replaced by `SharedDrugEncoder`.** The two explicit branches
  are dissolved. `StructuralDrugEncoder` (renamed from `StructuralEncoder`) now
  directly fuses PubChem and MoLFormer via a gate without the self-gating fingerprint
  mask. `MetadataGNN` (renamed from `BiologicalEncoder`) handles all graph-based
  processing. `SharedDrugEncoder` runs both in parallel and fuses their outputs with a
  single two-layer MLP. The encoder returns nine tensors covering per-node and per-pair
  views of each stream, providing flexibility to downstream heads without tightly
  coupling the decoder to internal stream names.
- **`HierarchicalATCEncoder` replaces `HyperbolicATCEncoder`.** Euclidean gated
  attention across four ATC level embeddings, combined via a learned 4-weight softmax
  gate. No Poincaré operations. All four level embeddings are the same dimensionality
  (`emb_dim=32`), making the gate computation straightforward.
- **`RGCNConv` replaced by `SAGEConv` for DDI message-passing.** The DDI topology is
  now type-agnostic at the message-passing level: the `ddi_conv1`/`ddi_conv2` operators
  are plain `SAGEConv(hidden_dim, hidden_dim)` taking only the deduplicated MP edge
  index. Edge type information is used only as a supervision label, not as a GNN
  relation type.
- **`BioSimilarityMP` removed** (no `bio_similar_to` edges to operate on).
- **`SubstructureInteraction` removed** (never activated in practice).
- **`CrossMatrixFusionDecoder` replaced by MLPs.** Both `BinaryBouncer` and the
  revived `TypeSpecialist` use simple MLP scoring heads. `BinaryBouncer` uses a
  `[h_i || h_j || h_i⊙h_j || |h_i−h_j|]` pair feature (4×hidden_dim). `TypeSpecialist`
  uses a 12×hidden_dim pair feature that concatenates the same four interaction terms
  across all three streams: fused, structural, and metadata.
- **`HierarchicalTypeSpecialist`** — a new experimental head introduced in v8.9 only.
  Uses a shared trunk MLP followed by two separate linear output heads: one for coarse
  L1 categories (`l1_head`) and one for fine semantic subtypes (`l2_head`). This
  explored whether joint supervision on both hierarchy levels could improve type
  classification. It did not make it into the final version.
- **`contrastive_loss()` removed** from `StructuralDrugEncoder`. The NT-Xent alignment
  loss between PubChem and MoLFormer projections is gone; the two modalities are now
  fused directly by the gate without any auxiliary alignment objective.

**Training setup:**

- The two-stage pipeline (BinaryBouncer → TypeSpecialist) is still present but the
  E2E `(num_classes+1)` evaluation scaffold is dropped.
- The MP/supervision split moved from 70/30 to 80/20.
- `CosineAnnealingLR` replaces `ReduceLROnPlateau`.
- Node blinding rate reduced from 10% to 5%.
- `CONFIG` dict is empty: `CONFIG = {}`. No ablation flags remain.
- The post-split label remapping pipeline (LABEL_MAP → FINAL_LABEL_MAP → zero-shot
  audit) is gone entirely, replaced by semantic labels that are stable from the moment
  the graph is built.

### Why it was interesting

v8.9 is where the architecture became empirically tractable. Removing the O(N²)
bio-similarity computation reduced graph build time significantly. The semantic
relabeling was a substantial data quality improvement: it replaced ~80+ raw DDI types
with a smaller set of pharmacologically coherent categories, each with meaningful
support in the training set. `SAGEConv` for DDI message-passing is simpler to reason
about and faster than `RGCNConv` because it treats the DDI topology as a homogeneous
neighborhood graph rather than needing to look up per-edge relation embeddings.
`HierarchicalTypeSpecialist` explored an appealing idea — that a two-level prediction
task (coarse category then fine subtype) would benefit from structured supervision.

### Why it was dropped or changed

`HierarchicalTypeSpecialist` was not carried into the final version because the two-head
design requires a stable L1→L2 mapping to be meaningful, and the semantic categories in
`ddi_relabeling_audit_v3.csv` already compressed the raw types; further splitting into
two loss terms added hyperparameters (relative weighting of L1 vs L2 loss) without a
clear validation improvement. `TypeSpecialist` (flat MLP) also did not survive: the
final version focuses exclusively on Stage 1 binary detection (`BinaryBouncer`), dropping
Stage 2 type classification entirely. The reason is inductive: Stage 2 evaluation on S2
(unseen×unseen drug pairs) produced near-random type classification performance in v8.9
runs, suggesting that the type classifier could not generalize inductively at the chosen
scale. Binary detection was measurable and improvable; multiclass type prediction on
novel scaffolds was not, at least with the available data. The `TypeSpecialist` machinery
was preserved in v8.9 for documentation but did not run in the results reported from
that notebook.

---

## Cross-version Comparison

| Component | v7.0.4 | v8.1 | v8.9 | Final (`src/`) |
|---|---|---|---|---|
| **ATC encoder** | `HyperbolicATCEncoder` (off) | `HyperbolicATCEncoder` (on) | `HierarchicalATCEncoder` (Euclidean gate) | `HierarchicalATCEncoder` |
| **Bio-similarity edges** | ✓ `build_bio_similarity_edges()` | ✓ (identical) | ✗ removed | ✗ |
| **Bio-sim MP** | ✓ `BioSimilarityMP` | ✓ (identical) | ✗ removed | ✗ |
| **DDI MP conv** | `RGCNConv` (typed) | `RGCNConv` (typed) | `SAGEConv` (untyped) | `SAGEConv` |
| **DDI edges** | Canonical (min,max) dedup | Canonical (min,max) dedup | Raw rows | Raw rows |
| **Encoder design** | `LateFusionEncoder` (2 branches) | `LateFusionEncoder` (2 branches) | `SharedDrugEncoder` (1 branch) | `SharedDrugEncoder` |
| **Fingerprint gating** | Self-gate MLP on PubChem | Self-gate MLP on PubChem | Simple projection | Simple projection |
| **Cross-attention** | `SubstructureInteraction` (off) | `SubstructureInteraction` (off) | ✗ removed | ✗ |
| **Stage 2 decoder** | `CrossMatrixFusionDecoder` (Conv2D) | `CrossMatrixFusionDecoder` (Conv2D) | MLP | ✗ (Stage 2 dropped) |
| **Contrastive loss** | ✓ (PubChem ↔ MoLFormer NT-Xent) | ✓ | ✗ removed | ✗ |
| **DDI label space** | Raw int → LABEL_MAP → FINAL_LABEL_MAP | same | Semantic (from CSV) | Semantic |
| **LR scheduler** | `ReduceLROnPlateau` | `ReduceLROnPlateau` | `CosineAnnealingLR` | `CosineAnnealingLR` |
| **MP/sup split** | 70 / 30 | 70 / 30 | 80 / 20 | 80 / 20 |
| **Node blinding** | 10% | 10% | 5% | 5% |
| **Two-stage eval** | ✓ E2E `(N+1)` class space | ✓ | ✗ | ✗ (binary only) |

### Key design lessons embedded in the evolution

1. **Complexity did not track performance.** v7 had the most components; v8.9 and the
   final version have the fewest. Each removal was motivated by a concrete failure mode,
   not arbitrary simplification.

2. **Preprocessing correctness matters more than model expressiveness.** The canonical-pair
   deduplication in v7/v8.1 silently reduced supervision coverage for rare DDI types,
   creating zero-shot classes that no amount of model capacity could fix. Switching to
   raw rows and upstream semantic merging in v8.9 was a data quality fix, not a model
   change, and it had larger practical impact.

3. **Geometric inductive biases (Poincaré geometry) require matching supervision.** The
   `HyperbolicATCEncoder` was architecturally sound but the auxiliary loss meant to
   supervise it was never active due to a dead code bug. The encoder was learning the
   wrong thing silently.

4. **The RGCNConv–canonical dedup coupling was fragile.** Relation-typed message-passing
   requires consistent edge type integers across the MP and supervision graphs, and the
   deduplication + remapping pipeline was the source of several bugs annotated as
   `FIX 1` through `FIX 6` across the draft notebooks. Replacing it with untyped
   `SAGEConv` over a deduplicated topology and moving type information to the label
   space removed the entire coupling.
