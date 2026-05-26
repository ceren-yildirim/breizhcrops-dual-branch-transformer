# Deep Learning Assignment 2

Multivariate time-series crop classification on the [BreizhCrops](https://breizhcrops.org/) dataset using a dual-branch Transformer (timestep-wise + feature-wise attention with a learned gate).

---

## Project Structure

```
├── module/
│   ├── embedding.py          # Timestep/feature embeddings with positional encoding
│   ├── feedforward.py        # Position-wise feed-forward layer
│   ├── multiHeadAttention.py # Multi-head self-attention
│   ├── encoder.py            # Single encoder block (MHA + FFN + LayerNorm)
│   └── transformer.py        # Transformer and DomainTransformer models
├── utils.py                  # Shared train/evaluate/metrics helpers
├── cross_val.py              # Experiment 1: leave-one-region-out cross-validation
├── lower_baseline.py         # Experiment 2: train on 3 regions, test on 80% of 4th
├── upper_baseline.py         # Experiment 3: train/test split within a single region
└── domain_generalization.py  # Experiment 4: cross-val + discrepancy loss
```

---

## Setup

**Requirements**

```
torch
breizhcrops
scikit-learn
pandas
tqdm
```

Install with:

```bash
pip install torch breizhcrops scikit-learn pandas tqdm
```

Data is downloaded automatically by `breizhcrops` on first run.

---

## Usage

All scripts accept `-n` / `--cv_num` (0–3), selecting which of the four BreizhCrops regions (frh01–frh04) is held out or used.

### Experiment 1 — Cross-validation (`cross_val.py`)

Train on 3 regions, test on the full held-out region. Run once per fold:

```bash
python cross_val.py -n 0   # held-out: frh01
python cross_val.py -n 1   # held-out: frh02
python cross_val.py -n 2   # held-out: frh03
python cross_val.py -n 3   # held-out: frh04
```

Output: `outputs/test-{n+1}_scores.csv`

### Experiment 2 — Lower baseline (`lower_baseline.py`)

Same train/test split as Experiment 1, but only 80% of the held-out region is used for testing. Saved indices allow reproducibility.

```bash
python lower_baseline.py -n 0
```

Output: `outputs/test-{n+1}_scores_lowerbaseline.csv`, `outputs/test_indices{n+1}.npy`

### Experiment 3 — Upper baseline (`upper_baseline.py`)

Train on 80% of a single region, test on the remaining 20% of the same region. This gives an upper-bound estimate because train and test come from the same distribution.

```bash
python upper_baseline.py -n 0
```

Output: `outputs/test-{n+1}_scores_upper_baseline.csv`, `outputs/train_indices_upper_{n}.npy`, `outputs/test_indices_upper_{n}.npy`

### Experiment 4 — Domain generalization (`domain_generalization.py`)

Same cross-validation setup as Experiment 1, but adds a discrepancy loss (mean squared difference between source/target timestep features) to encourage domain-invariant representations.

```bash
python domain_generalization.py -n 0
```

Output: `outputs/test-{n+1}_scores_domainGeneralization.csv`

---

## Model Architecture

The `Transformer` in `module/transformer.py` processes each input sequence through two parallel branches:

- **Timestep-wise branch** — embeds features across time steps, applies positional encoding
- **Feature-wise branch** — embeds time steps across feature channels

Each branch passes through `N` encoder blocks (multi-head attention + residual + layer norm + feed-forward). The two branch outputs are concatenated and weighted by a learned soft gate before the final classification head.

`DomainTransformer` extends `Transformer` by returning the intermediate branch features alongside the classification logits, enabling the discrepancy loss used in Experiment 4.

---

## Output Metrics

Each CSV contains per-epoch rows with:

| Column | Description |
|---|---|
| `accuracy` | Overall accuracy |
| `kappa` | Cohen's kappa |
| `f1_macro` / `f1_micro` / `f1_weighted` | F1 scores |
| `recall_*` / `precision_*` | Recall and precision (macro/micro/weighted) |
| `train_loss` / `test_loss` | Mean loss over epoch |
| `discrepancy_loss` | Domain discrepancy loss (Experiment 4 only) |
