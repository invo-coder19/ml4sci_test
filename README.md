# ML4SCI — Quark/Gluon Jet Classification

Classify quark and gluon jets from a dataset of **139,306 collision events**,
each represented as three 125×125 calorimeter image channels:
**ECAL**, **HCAL**, and **Tracks**.

Three complementary deep-learning approaches are implemented in
[`ml4sci_quark_gluon.ipynb`](ml4sci_quark_gluon.ipynb):

| # | Task | Method | Goal |
|---|------|--------|------|
| 1 | **Auto-Encoder** | CNN encoder-decoder | Learn compact representations; reconstruct jet images |
| 2 | **GNN Classification** | EdgeConv / DGCNN | Convert images to graphs; classify jets end-to-end |
| 3 | **Contrastive Learning** | SimCLR-style NT-Xent | Self-supervised pre-training; linear-probe evaluation |

---

## Dataset

| Property | Value |
|----------|-------|
| Source file | `quark-gluon_data-set_n139306.hdf5` |
| Channels | ECAL (electromagnetic), HCAL (hadronic), Tracks |
| Image size | 125 × 125 per channel |
| Labels | 1 = Quark, 0 = Gluon |
| Split | 70 % train / 15 % val / 15 % test (stratified) |

---

## Task 1 — Convolutional Auto-Encoder

**Architecture:**
```
Input (3×125×125)
  Encoder: Conv2d ×4 (stride-2) → Flatten → FC(128)
  Decoder: FC → Reshape → ConvTranspose2d ×4 → bilinear 125×125 → Sigmoid
```

Spatial flow through the encoder:

| Layer | Output |
|-------|--------|
| Conv2d(3→32, k=4, s=2, p=1) | 62×62 |
| Conv2d(32→64, k=4, s=2, p=1) | 31×31 |
| Conv2d(64→128, k=4, s=2, p=1) | 15×15 |
| Conv2d(128→256, k=4, s=2, p=1) | 7×7 |
| Flatten → FC | 128-d latent |

**Training:** Adam + ReduceLROnPlateau, gradient clipping (max-norm 1.0),
early stopping (patience 6), best-checkpoint recovery.  
**Loss:** MSE (Mean Squared Error).

**Expected metrics:**

| Metric | Typical value |
|--------|---------------|
| Best val MSE | ~0.0003–0.0005 |

**Output:** Side-by-side comparison of original vs. reconstructed images
(shared colour scale with colourbar per panel) for all 3 channels.

---

## Task 2 — GNN Jet Classification (EdgeConv / DGCNN)

**Pipeline:**
1. Extract non-zero pixels → point cloud, node features:
   `[norm_x, norm_y, norm_intensity, ch_ecal, ch_hcal, ch_tracks]`
   (intensities normalised by per-channel training-set maximum).
2. Build k-NN graph (k=8) per event; k clamped to `num_nodes - 1` for
   very sparse jets.
3. Train DGCNN (3 EdgeConv layers + mean/max global pooling → MLP).

**Training:** Adam + ReduceLROnPlateau, early stopping (patience 6),
best-checkpoint recovery. Val AUC tracked alongside accuracy.

**Expected metrics:**

| Metric | Typical value |
|--------|---------------|
| Test Accuracy | ~0.70–0.73 |
| Test AUC | ~0.76–0.79 |

**Output:** Training curves (loss + AUC), confusion matrix, ROC curve,
precision-recall curve.

---

## Task 3 — Contrastive Learning (SimCLR-style)

**Pipeline:**
1. **Pre-train**: GNN encoder with NT-Xent contrastive loss on augmented
   graph pairs (drawn from pre-built graph list — no redundant edge
   construction during training).
2. **Linear probe**: single linear layer on *frozen* embeddings.
3. **Evaluate** and compare against the supervised GNN.

**Augmentations:**
- Node dropping (10 %)
- Edge dropping (10 %)
- Gaussian feature noise (σ = 0.05)

**Training:** Adam + cosine-annealing LR (encoder), Adam + StepLR
(linear probe), best-checkpoint recovery.

**Expected metrics:**

| Metric | Typical value |
|--------|---------------|
| Test Accuracy | ~0.65–0.70 |
| Test AUC | ~0.70–0.75 |

> **Note:** The gap between contrastive + linear-probe and supervised GNN
> reflects the additional benefit of end-to-end supervision.
> Results improve with more pre-training epochs and larger batch sizes.

---

## Refinements vs. Original Version

| Area | Change |
|------|--------|
| **Bug fix** | Encoder comment dimensions corrected (62, not 63) |
| **Bug fix** | `knn_graph` k-guard prevents crash on sparse jets |
| **Bug fix** | NT-Xent positive-pair labels use standard masking formulation |
| **Bug fix** | `torch.load(..., weights_only=True)` suppresses FutureWarning |
| **Architecture** | Decoder ends with `Sigmoid` to bound reconstructions to [0, 1] |
| **Performance** | `torch.from_numpy` (zero-copy) in `JetImageDataset` |
| **Performance** | `pin_memory=True` on CUDA dataloaders |
| **Performance** | `ThreadPoolExecutor` + `tqdm` for parallel graph construction |
| **Performance** | Contrastive augmentation draws from pre-built graph list |
| **Training** | Early stopping + best-checkpoint for AE, GNN, and linear probe |
| **Training** | Gradient clipping (max-norm 1.0) for AE |
| **Training** | Val AUC tracked alongside accuracy during GNN training |
| **Training** | Cosine-annealing LR for contrastive pre-training |
| **Training** | StepLR for linear-probe training |
| **Visualization** | Log-scale y-axis and best-epoch marker on loss curves |
| **Visualization** | Colourbar on each reconstruction subplot |
| **Visualization** | Precision-recall curves added for both classifiers |
| **Visualization** | Combined ROC overlay and printed metrics table in summary |

---

## How to Run

```bash
# 1. Install dependencies
pip install torch torch_geometric h5py matplotlib scikit-learn tqdm nbformat

# 2. (Optional) regenerate the notebook from source
python build_notebook.py

# 3. Open and run the notebook
jupyter notebook ml4sci_quark_gluon.ipynb
```

Run all cells sequentially. The HDF5 dataset file
(`quark-gluon_data-set_n139306.hdf5`, ~701 MB) must be in the same
directory as the notebook.

---

## Repository Structure

```
ml4sci_test/
├── README.md                          # This file
├── ml4sci_quark_gluon.ipynb           # Main notebook (all 3 tasks)
├── build_notebook.py                  # Script that generates the notebook
└── quark-gluon_data-set_n139306.hdf5  # Dataset (~701 MB, not tracked in git)
```
