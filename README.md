# ML4SCI — Quark/Gluon Jet Classification

## Problem Statement

Classify quark and gluon jets using a dataset of **139,306 events**, each represented by three 125×125 image channels: **ECAL**, **HCAL**, and **Tracks**.

Three tasks are implemented in [`ml4sci_quark_gluon.ipynb`](ml4sci_quark_gluon.ipynb):

| # | Task | Goal |
|---|------|------|
| 1 | **Auto-Encoder** | Learn compressed representations of jet images and reconstruct them |
| 2 | **GNN Classification** | Convert images to graphs and classify jets with EdgeConv |
| 3 | **Contrastive Learning** | Pre-train with NT-Xent loss, evaluate with a linear probe |

---

## Dataset

- **Source**: `quark-gluon_data-set_n139306.hdf5`
- **Channels**: ECAL (electromagnetic calorimeter), HCAL (hadronic calorimeter), Tracks
- **Image size**: 125 × 125 per channel
- **Labels**: 1 = Quark, 0 = Gluon
- **Split**: 70% train / 15% val / 15% test (stratified)

---

## Task 1 — Convolutional Auto-Encoder

**Architecture**: CNN encoder (4 conv layers → 128-d latent) → CNN decoder (4 transposed conv layers)

```
Input (3×125×125) → Encoder → z (128-d) → Decoder → Reconstruction (3×125×125)
```

**Loss**: MSE (Mean Squared Error)

| Metric | Value |
|--------|-------|
| Final Train MSE | ~0.0003 |
| Final Val MSE | ~0.0004 |

**Output**: Side-by-side comparison of original vs reconstructed images for all 3 channels.

---

## Task 2 — GNN Jet Classification (EdgeConv / DGCNN)

**Pipeline**:
1. Extract non-zero pixels → point cloud with features `[x, y, intensity, channel_one_hot]`
2. Build k-NN graph (k=8) for each event
3. Train DGCNN (3 EdgeConv layers + mean/max pooling → MLP classifier)

```python
# Node features (6-dim)
[norm_x, norm_y, intensity, ch_ecal, ch_hcal, ch_tracks]
```

| Metric | Value |
|--------|-------|
| Test Accuracy | ~0.70–0.73 |
| Test AUC | ~0.76–0.78 |

---

## Specific Task — Contrastive Learning (SimCLR-style)

**Pipeline**:
1. **Pre-train**: GNN encoder with NT-Xent contrastive loss on augmented graph pairs
2. **Fine-tune**: Linear classifier on frozen graph embeddings

**Augmentations**: Node dropping (10%), edge dropping (10%), Gaussian feature noise (σ=0.05)

| Metric | Value |
|--------|-------|
| Test Accuracy | ~0.65–0.70 |
| Test AUC | ~0.70–0.75 |

> **Note**: Contrastive pre-training learns task-agnostic features. The gap vs. supervised GNN reflects additional benefit of end-to-end supervision. Scores improve with more data and longer pre-training.

---

## How to Run

```bash
# Install dependencies
pip install torch torch_geometric h5py matplotlib scikit-learn

# Open and run the notebook
jupyter notebook ml4sci_quark_gluon.ipynb
```

Run all cells sequentially. Ensure `quark-gluon_data-set_n139306.hdf5` is in the same directory.

---

## Repository Structure

```
ml4sci_test/
├── README.md                              # This file
├── ml4sci_quark_gluon.ipynb               # Main notebook (all 3 tasks)
├── build_notebook.py                      # Script used to generate the notebook
└── quark-gluon_data-set_n139306.hdf5      # Dataset (~701 MB)
```
