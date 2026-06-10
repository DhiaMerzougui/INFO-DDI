# info-ddi — Heterogeneous GNN for Drug-Drug Interaction Prediction

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0%2B-orange)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/torch--geometric-2.7-green)](https://pyg.org/)

A heterogeneous Graph Neural Network (HGNN) for Drug-Drug Interaction (DDI) prediction. The model fuses **structural fingerprints** (PubChem), **language-model embeddings** (MoLFormer), **hierarchical ATC pharmacological codes**, and **biological metadata** (drug-metabolizing enzymes and drug targets) into a unified drug representation learned under a strict inductive split.

---

## Model Architecture

```
Drug Node Features
  ├─ PubChem fingerprints (881-bit)        ┐
  └─ MoLFormer embeddings (768-dim)        ├─► StructuralDrugEncoder ──► h_struct (256-dim)
                                            ┘
Drug Metadata
  ├─ ATC hierarchy (L1–L4 codes)           ┐
  ├─ Drug-Metabolizing Enzymes (DME edges) ├─► MetadataGNN (SAGEConv ×2) ──► h_meta (256-dim)
  └─ Drug Targets (DTT edges)              ┘

h_struct + h_meta ──► Fusion MLP ──► h_fused (256-dim)

Pair scoring (BinaryBouncer):
  [h_i, h_j, h_i⊙h_j, |h_i−h_j|] ──► 3-layer MLP ──► binary logit
```

### Key design choices

| Choice | Detail |
|---|---|
| **Inductive split** | Drug clusters by Tanimoto distance (Jaccard); 80/10/10 train/val/test |
| **S1 / S2 evaluation** | S1 = seen-drug × unseen-drug pairs; S2 = unseen × unseen (strict inductive) |
| **Topological leakage prevention** | Message-passing graph restricted to train-only drugs; a separate deduplicated bidirectional MP graph (`mp_ddi_edge_index`) is used at inference |
| **Semantic relabeling** | Raw DDI types merged to coarse semantic classes via `ddi_relabeling_audit_v3.csv` |
| **Regularisation** | Edge dropout (p=0.2) + node blinding (p=0.05) during training |
| **ATC encoder** | Gated attention over four ATC hierarchy levels (L1–L4 embeddings) |

---

## Dataset Setup (Kaggle)

The dataset is hosted on Kaggle. Download it using the [Kaggle API](https://www.kaggle.com/docs/api):

```bash
# 1. Place your kaggle.json in ~/.kaggle/
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# 2. Download the dataset
kaggle datasets download -d dhiaeddinemerzougui/ddi-model -p data/raw --unzip
```

The following files are expected under `data/raw/`:

| File | Description |
|---|---|
| `ddi_interactions.csv` | Drug-drug interaction pairs with type labels |
| `drug_atc_codes.csv` | ATC pharmacological codes per drug |
| `drug_dme_dtt_counters.csv` | Drug-metabolizing enzyme and target identifiers |
| `drug_molformer_pubchem.csv` | MoLFormer embeddings + PubChem fingerprints |
| `ddi_relabeling_audit_v3.csv` | Raw-type → semantic-type mapping with class weights |

Update the `base_path` variable in [`src/info_ddi/data/graph_builder.py`](src/info_ddi/data/graph_builder.py) to point to your data directory before running.

---

## Installation

```bash
# Clone the repo
git clone https://github.com/<your-username>/info-ddi.git
cd info-ddi

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate

# Install PyG dependencies (match your CUDA version)
TORCH=$(python -c "import torch; print(torch.__version__.split('+')[0])")
CUDA=$(python -c "import torch; print(torch.version.cuda.replace('.',''))")
pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-${TORCH}+cu${CUDA}.html
pip install torch-geometric

# Install remaining dependencies
pip install -r requirements.txt
```

---

## Running Training

```bash
# From the project root
python -m info_ddi.training.train
```

Or import the components directly:

```python
from info_ddi.data.graph_builder import build_heterodata
from info_ddi.models.gnn import SharedDrugEncoder
from info_ddi.models.heads import BinaryBouncer
from info_ddi.training.train import run_seed_experiment
```

---

## Project Structure

```
info-ddi/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── info-ddi.ipynb          # Original Kaggle notebook
├── data/
│   └── README.md               # Kaggle download instructions
└── src/
    └── info_ddi/
        ├── __init__.py
        ├── data/
        │   ├── __init__.py
        │   ├── graph_builder.py    # build_heterodata(), parse_atc_hierarchy()
        │   └── preprocessing.py   # parse_list_field(), create_edge_index_and_mapping()
        ├── models/
        │   ├── __init__.py
        │   ├── encoders.py         # HierarchicalATCEncoder, StructuralDrugEncoder
        │   ├── gnn.py              # MetadataGNN, SharedDrugEncoder
        │   └── heads.py            # BinaryBouncer
        ├── training/
        │   ├── __init__.py
        │   ├── splits.py           # Split construction, negative sampling
        │   ├── train.py            # Training loop, seed experiments
        │   └── losses.py           # EarlyStopping, FocalLoss
        └── utils/
            ├── __init__.py
            └── helpers.py          # canonicalize_pair(), prepare_xdict(), set_global_seed()
```

---

## Citation

If you use this code, please cite the original Kaggle notebook:

```bibtex
@misc{merzougui2026infoddi,
  author = {Dhia Eddine Merzougui},
  title  = {info-ddi: Heterogeneous GNN for Drug-Drug Interaction Prediction},
  year   = {2026},
  url    = {https://www.kaggle.com/code/dhiaeddinemerzougui/info-ddi}
}
```
