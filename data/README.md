# Data Directory

This directory is intentionally kept empty in version control. All CSV data files
are excluded by `.gitignore`.

## Downloading the Dataset

The dataset is hosted on Kaggle under the dataset ID **dhiaeddinemerzougui/ddi-model**.

### Prerequisites

1. Install the Kaggle CLI:
   ```bash
   pip install kaggle
   ```

2. Obtain your API token from [kaggle.com/settings](https://www.kaggle.com/settings) → **API** → **Create New Token**.  
   This downloads a `kaggle.json` file. Place it at:
   ```bash
   mkdir -p ~/.kaggle
   mv kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

### Download

```bash
# From the project root
kaggle datasets download -d dhiaeddinemerzougui/ddi-model -p data/raw --unzip
```

After the download completes, `data/raw/` should contain:

| File | Description |
|---|---|
| `ddi_interactions.csv` | Drug-drug interaction pairs (`d1`, `d2`, `type`) |
| `drug_atc_codes.csv` | ATC pharmacological codes per drug counter |
| `drug_dme_dtt_counters.csv` | Drug-metabolizing enzyme & drug-target counter IDs |
| `drug_molformer_pubchem.csv` | MoLFormer (768-dim) + PubChem fingerprints (881-bit) |
| `ddi_relabeling_audit_v3.csv` | Semantic type mapping & class weights |

### Updating the Data Path

Once downloaded, update the `base_path` variable in  
`src/info_ddi/data/graph_builder.py`:

```python
base_path = 'data/raw/'   # relative to project root
```
