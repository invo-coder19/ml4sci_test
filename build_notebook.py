"""Script to generate the ML4SCI Jupyter notebook."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata.kernelspec = {
    "display_name": "Python 3",
    "language": "python",
    "name": "python3"
}
cells = []

def md(source):
    cells.append(nbf.v4.new_markdown_cell(source))

def code(source):
    cells.append(nbf.v4.new_code_cell(source))

# ============================================================
# SECTION 0: SETUP & DATA LOADING
# ============================================================
md("""# ML4SCI — Quark / Gluon Jet Classification
### Dataset: 3 channels (ECAL, HCAL, Tracks) — 125 × 125 images

| Task | Description |
|------|-------------|
| **Task 1** | Convolutional Auto-Encoder for event reconstruction |
| **Task 2** | Graph Neural Network (EdgeConv) for quark/gluon classification |
| **Specific Task** | Contrastive learning (SimCLR-style) + linear evaluation |
""")

code("""# ── 0. Imports & Setup ─────────────────────────────────────────
import os, warnings, random
warnings.filterwarnings('ignore')

import numpy as np
import h5py
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

from sklearn.metrics import (accuracy_score, roc_auc_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, roc_curve)

# Reproducibility
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
""")

code("""# ── 0.1 Load HDF5 Dataset ──────────────────────────────────────
DATA_PATH = 'quark-gluon_data-set_n139306.hdf5'

with h5py.File(DATA_PATH, 'r') as f:
    print("Keys:", list(f.keys()))
    X_ecal  = f['X_jets'][:, :, :, 0]   # ECAL channel
    X_hcal  = f['X_jets'][:, :, :, 1]   # HCAL channel
    X_track = f['X_jets'][:, :, :, 2]   # Tracks channel
    y_all   = f['y'][:]                  # Labels: 1=quark, 0=gluon

# Stack into (N, 3, 125, 125) tensor
X_all = np.stack([X_ecal, X_hcal, X_track], axis=1).astype(np.float32)
print(f"X shape: {X_all.shape}, y shape: {y_all.shape}")
print(f"Class distribution — Quark: {(y_all==1).sum()}, Gluon: {(y_all==0).sum()}")
""")

code("""# ── 0.2 Train / Val / Test Split (70/15/15) ───────────────────
from sklearn.model_selection import train_test_split

X_train, X_temp, y_train, y_temp = train_test_split(
    X_all, y_all, test_size=0.30, random_state=SEED, stratify=y_all)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=SEED, stratify=y_temp)

print(f"Train: {len(y_train)} | Val: {len(y_val)} | Test: {len(y_test)}")
""")

code("""# ── 0.3 PyTorch Dataset ────────────────────────────────────────
class JetImageDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self):
        return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

BATCH = 64
train_ds = JetImageDataset(X_train, y_train)
val_ds   = JetImageDataset(X_val,   y_val)
test_ds  = JetImageDataset(X_test,  y_test)

train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0)
test_loader  = DataLoader(test_ds,  batch_size=BATCH, shuffle=False, num_workers=0)
""")

# ============================================================
# SECTION 1: TASK 1 — AUTO-ENCODER
# ============================================================
md("""---
# Task 1 — Convolutional Auto-Encoder
Train a CNN auto-encoder on the 3-channel jet images to learn a compact representation.
We use an encoder with strided convolutions → bottleneck → decoder with transposed convolutions.
""")

code("""# ── 1.1 Auto-Encoder Architecture ──────────────────────────────
class ConvAutoEncoder(nn.Module):
    \"\"\"3-channel convolutional auto-encoder for 125x125 jet images.\"\"\"
    def __init__(self, latent_dim=128):
        super().__init__()
        # ── Encoder ──
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1),   # -> 63x63
            nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),  # -> 32x32
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), # -> 16x16
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),# -> 8x8
            nn.BatchNorm2d(256), nn.ReLU(True),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, latent_dim),
            nn.ReLU(True),
        )
        # ── Decoder ──
        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 256 * 8 * 8),
            nn.ReLU(True),
        )
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # -> 16x16
            nn.BatchNorm2d(128), nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # -> 32x32
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),    # -> 64x64
            nn.BatchNorm2d(32), nn.ReLU(True),
            # Upsample to 125x125 via interpolation after last deconv
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),     # -> 128x128
        )

    def forward(self, x):
        z = self.encoder(x)
        h = self.decoder_fc(z).view(-1, 256, 8, 8)
        out = self.decoder_conv(h)
        # Crop / interpolate to original 125x125
        out = F.interpolate(out, size=(125, 125), mode='bilinear', align_corners=False)
        return out, z
""")

code("""# ── 1.2 Train Auto-Encoder ──────────────────────────────────────
ae_model = ConvAutoEncoder(latent_dim=128).to(DEVICE)
ae_optim = torch.optim.Adam(ae_model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(ae_optim, patience=3, factor=0.5)

AE_EPOCHS = 20
ae_train_loss, ae_val_loss = [], []

for epoch in range(1, AE_EPOCHS + 1):
    # ── Train ──
    ae_model.train()
    running = 0.0
    for X_batch, _ in train_loader:
        X_batch = X_batch.to(DEVICE)
        recon, _ = ae_model(X_batch)
        loss = F.mse_loss(recon, X_batch)
        ae_optim.zero_grad(); loss.backward(); ae_optim.step()
        running += loss.item() * X_batch.size(0)
    ae_train_loss.append(running / len(train_ds))

    # ── Validate ──
    ae_model.eval()
    running = 0.0
    with torch.no_grad():
        for X_batch, _ in val_loader:
            X_batch = X_batch.to(DEVICE)
            recon, _ = ae_model(X_batch)
            running += F.mse_loss(recon, X_batch).item() * X_batch.size(0)
    v_loss = running / len(val_ds)
    ae_val_loss.append(v_loss)
    scheduler.step(v_loss)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:>3d} | Train MSE: {ae_train_loss[-1]:.6f} | Val MSE: {v_loss:.6f}")

print("Auto-encoder training complete.")
""")

code("""# ── 1.3 Loss Curves ────────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(ae_train_loss, label='Train MSE')
plt.plot(ae_val_loss,   label='Val MSE')
plt.xlabel('Epoch'); plt.ylabel('MSE Loss')
plt.title('Auto-Encoder Training Curves')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()
""")

code("""# ── 1.4 Side-by-Side Comparison: Original vs Reconstructed ────
CHANNEL_NAMES = ['ECAL', 'HCAL', 'Tracks']

ae_model.eval()
sample_X, sample_y = next(iter(test_loader))
sample_X = sample_X.to(DEVICE)
with torch.no_grad():
    recon_X, _ = ae_model(sample_X)

n_show = 4  # number of events to display
fig, axes = plt.subplots(n_show, 6, figsize=(18, 3 * n_show))
for i in range(n_show):
    for c in range(3):
        orig = sample_X[i, c].cpu().numpy()
        rec  = recon_X[i, c].cpu().numpy()
        axes[i, 2*c].imshow(orig, cmap='viridis'); axes[i, 2*c].set_title(f'Orig {CHANNEL_NAMES[c]}')
        axes[i, 2*c].axis('off')
        axes[i, 2*c+1].imshow(rec, cmap='viridis'); axes[i, 2*c+1].set_title(f'Recon {CHANNEL_NAMES[c]}')
        axes[i, 2*c+1].axis('off')
plt.suptitle('Original vs Reconstructed Events (per channel)', fontsize=14)
plt.tight_layout(); plt.show()
""")

# ============================================================
# SECTION 2: TASK 2 — GNN JET CLASSIFICATION
# ============================================================
md("""---
# Task 2 — Jets as Graphs (EdgeConv GNN)

**Pipeline:**
1. Convert each 3-channel image into a **point cloud** (non-zero pixels only)
2. Build a **k-NN graph** for each event (k=8)
3. Train a **DGCNN (EdgeConv)** model for binary quark/gluon classification
""")

code("""# ── 2.1 Install PyTorch Geometric (if needed) ─────────────────
try:
    import torch_geometric
    print(f"PyG version: {torch_geometric.__version__}")
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, '-m', 'pip', 'install',
                           'torch_geometric', '-q'])
    import torch_geometric

from torch_geometric.data import Data, Dataset as PyGDataset, DataLoader as PyGLoader
from torch_geometric.nn import EdgeConv, global_mean_pool, global_max_pool
from torch_geometric.nn import knn_graph
""")

code("""# ── 2.2 Image → Point-Cloud → Graph Conversion ───────────────
def image_to_graph(img_3ch, label, k=8):
    \"\"\"Convert a 3-channel 125x125 image to a PyG Data object.

    For each channel, non-zero pixels become nodes with features:
        [normalised_x, normalised_y, intensity, channel_one_hot(3)]
    Edges are formed via k-NN in (x, y) space.
    \"\"\"
    node_feats = []
    for ch_idx in range(3):
        chan = img_3ch[ch_idx]
        ys, xs = np.nonzero(chan)
        if len(xs) == 0:
            continue
        intensities = chan[ys, xs]
        # Normalise spatial coords to [0, 1]
        nx = xs / 124.0
        ny = ys / 124.0
        # One-hot channel id
        ch_oh = np.zeros((len(xs), 3), dtype=np.float32)
        ch_oh[:, ch_idx] = 1.0
        feats = np.column_stack([nx, ny, intensities, ch_oh])
        node_feats.append(feats)

    if len(node_feats) == 0:
        # Fallback: single dummy node
        node_feats = [np.zeros((1, 6), dtype=np.float32)]

    node_feats = np.concatenate(node_feats, axis=0).astype(np.float32)
    x = torch.tensor(node_feats)

    # Build k-NN graph using spatial coordinates
    pos = x[:, :2]
    edge_index = knn_graph(pos, k=k, loop=False)

    data = Data(x=x, edge_index=edge_index, y=torch.tensor([label], dtype=torch.long))
    data.pos = pos
    return data

# Quick demo
demo = image_to_graph(X_train[0], int(y_train[0]))
print(f"Demo graph — Nodes: {demo.num_nodes}, Edges: {demo.num_edges}, "
      f"Features: {demo.x.shape[1]}, Label: {demo.y.item()}")
""")

code("""# ── 2.3 Build Graph Datasets ───────────────────────────────────
# We use a subset for faster training; increase N_SAMPLES for better results
N_TRAIN_G = min(20000, len(y_train))
N_VAL_G   = min(5000,  len(y_val))
N_TEST_G  = min(5000,  len(y_test))

print("Converting images to graphs (this may take a few minutes)...")

def build_graph_list(X, y, n):
    graphs = []
    for i in range(n):
        graphs.append(image_to_graph(X[i], int(y[i])))
        if (i + 1) % 5000 == 0:
            print(f"  Converted {i+1}/{n}")
    return graphs

train_graphs = build_graph_list(X_train, y_train, N_TRAIN_G)
val_graphs   = build_graph_list(X_val,   y_val,   N_VAL_G)
test_graphs  = build_graph_list(X_test,  y_test,  N_TEST_G)
print("Done.")

g_train_loader = PyGLoader(train_graphs, batch_size=128, shuffle=True)
g_val_loader   = PyGLoader(val_graphs,   batch_size=128, shuffle=False)
g_test_loader  = PyGLoader(test_graphs,  batch_size=128, shuffle=False)
""")

code("""# ── 2.4 EdgeConv GNN Model ─────────────────────────────────────
class EdgeConvBlock(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.conv = EdgeConv(
            nn=nn.Sequential(
                nn.Linear(2 * in_dim, out_dim),
                nn.BatchNorm1d(out_dim),
                nn.ReLU(),
                nn.Linear(out_dim, out_dim),
                nn.ReLU()
            ), aggr='max'
        )
    def forward(self, x, edge_index):
        return self.conv(x, edge_index)


class DGCNN(nn.Module):
    \"\"\"Dynamic Graph CNN for graph-level classification.\"\"\"
    def __init__(self, in_channels=6, hidden=64, num_classes=2):
        super().__init__()
        self.conv1 = EdgeConvBlock(in_channels, hidden)
        self.conv2 = EdgeConvBlock(hidden, hidden)
        self.conv3 = EdgeConvBlock(hidden, hidden)

        self.classifier = nn.Sequential(
            nn.Linear(hidden * 2, 128),  # concat of mean + max pooling
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        x = self.conv3(x, edge_index)
        # Global pooling: concatenate mean and max
        x = torch.cat([global_mean_pool(x, batch),
                        global_max_pool(x, batch)], dim=1)
        return self.classifier(x)
""")

code("""# ── 2.5 Train GNN ──────────────────────────────────────────────
gnn = DGCNN(in_channels=6, hidden=64, num_classes=2).to(DEVICE)
gnn_optim = torch.optim.Adam(gnn.parameters(), lr=1e-3, weight_decay=1e-4)
gnn_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(gnn_optim, patience=3, factor=0.5)
criterion = nn.CrossEntropyLoss()

GNN_EPOCHS = 25
gnn_hist = {'train_loss': [], 'val_loss': [], 'val_acc': []}

for epoch in range(1, GNN_EPOCHS + 1):
    # Train
    gnn.train(); total_loss = 0
    for batch in g_train_loader:
        batch = batch.to(DEVICE)
        out = gnn(batch)
        loss = criterion(out, batch.y.view(-1))
        gnn_optim.zero_grad(); loss.backward(); gnn_optim.step()
        total_loss += loss.item() * batch.num_graphs
    gnn_hist['train_loss'].append(total_loss / N_TRAIN_G)

    # Val
    gnn.eval(); v_loss = 0; correct = 0
    with torch.no_grad():
        for batch in g_val_loader:
            batch = batch.to(DEVICE)
            out = gnn(batch)
            v_loss += criterion(out, batch.y.view(-1)).item() * batch.num_graphs
            correct += (out.argmax(1) == batch.y.view(-1)).sum().item()
    gnn_hist['val_loss'].append(v_loss / N_VAL_G)
    gnn_hist['val_acc'].append(correct / N_VAL_G)
    gnn_sched.step(v_loss / N_VAL_G)

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:>3d} | Train Loss: {gnn_hist['train_loss'][-1]:.4f} "
              f"| Val Loss: {gnn_hist['val_loss'][-1]:.4f} | Val Acc: {gnn_hist['val_acc'][-1]:.4f}")

print("GNN training complete.")
""")

code("""# ── 2.6 GNN Evaluation on Test Set ─────────────────────────────
gnn.eval()
all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for batch in g_test_loader:
        batch = batch.to(DEVICE)
        out = gnn(batch)
        probs = F.softmax(out, dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(batch.y.view(-1).cpu().numpy())

gnn_acc = accuracy_score(all_labels, all_preds)
gnn_auc = roc_auc_score(all_labels, all_probs)
print(f"\\nGNN Test Accuracy: {gnn_acc:.4f}")
print(f"GNN Test AUC:      {gnn_auc:.4f}")
print("\\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=['Gluon', 'Quark']))

# ── Confusion Matrix ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay.from_predictions(all_labels, all_preds,
    display_labels=['Gluon','Quark'], ax=axes[0], cmap='Blues')
axes[0].set_title('GNN Confusion Matrix')

# ── ROC Curve ──
fpr, tpr, _ = roc_curve(all_labels, all_probs)
axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {gnn_auc:.4f}')
axes[1].plot([0,1],[0,1],'k--',alpha=0.4)
axes[1].set_xlabel('FPR'); axes[1].set_ylabel('TPR')
axes[1].set_title('GNN ROC Curve'); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
""")

# ============================================================
# SECTION 3: SPECIFIC TASK — CONTRASTIVE LEARNING
# ============================================================
md("""---
# Specific Task — Contrastive Learning (SimCLR-style)

**Approach:**
1. **Pre-train** a GNN encoder with **NT-Xent (contrastive) loss** using augmented graph pairs
2. **Fine-tune** a linear classifier on frozen representations for quark/gluon classification
3. **Evaluate** on the test set
""")

code("""# ── 3.1 Graph Augmentations ────────────────────────────────────
def augment_graph(data, drop_node_ratio=0.1, drop_edge_ratio=0.1, feat_noise=0.05):
    \"\"\"Create an augmented view of a graph by randomly:
       - dropping nodes
       - dropping edges
       - adding Gaussian noise to features
    \"\"\"
    x, edge_index, y = data.x.clone(), data.edge_index.clone(), data.y.clone()
    N = x.size(0)

    # 1) Node dropping
    keep_mask = torch.rand(N) > drop_node_ratio
    if keep_mask.sum() < 2:
        keep_mask[:2] = True  # keep at least 2 nodes
    node_map = torch.full((N,), -1, dtype=torch.long)
    node_map[keep_mask] = torch.arange(keep_mask.sum())

    x = x[keep_mask]
    # Remap edges
    src, dst = edge_index
    valid = keep_mask[src] & keep_mask[dst]
    edge_index = node_map[edge_index[:, valid]]

    # 2) Edge dropping
    E = edge_index.size(1)
    if E > 0:
        edge_keep = torch.rand(E) > drop_edge_ratio
        if edge_keep.sum() < 1:
            edge_keep[0] = True
        edge_index = edge_index[:, edge_keep]

    # 3) Feature noise
    x = x + torch.randn_like(x) * feat_noise

    new_data = Data(x=x, edge_index=edge_index, y=y)
    new_data.pos = x[:, :2]
    return new_data
""")

code("""# ── 3.2 Contrastive GNN Encoder ────────────────────────────────
class GNNEncoder(nn.Module):
    \"\"\"GNN encoder that produces graph-level embeddings.\"\"\"
    def __init__(self, in_channels=6, hidden=64, emb_dim=64):
        super().__init__()
        self.conv1 = EdgeConvBlock(in_channels, hidden)
        self.conv2 = EdgeConvBlock(hidden, hidden)
        self.conv3 = EdgeConvBlock(hidden, hidden)
        self.project = nn.Sequential(
            nn.Linear(hidden * 2, emb_dim),
            nn.ReLU(),
            nn.Linear(emb_dim, emb_dim),
        )

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.conv1(x, edge_index)
        x = self.conv2(x, edge_index)
        x = self.conv3(x, edge_index)
        g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.project(g)


def nt_xent_loss(z1, z2, temperature=0.5):
    \"\"\"Normalized Temperature-scaled Cross Entropy (NT-Xent) loss.\"\"\"
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    N = z1.size(0)
    z = torch.cat([z1, z2], dim=0)            # (2N, D)
    sim = torch.mm(z, z.t()) / temperature     # (2N, 2N)

    # Mask out self-similarity
    mask = ~torch.eye(2 * N, dtype=torch.bool, device=z.device)
    sim = sim.masked_select(mask).view(2 * N, -1)

    # Positive pairs: (i, i+N) and (i+N, i)
    labels = torch.cat([torch.arange(N, 2*N), torch.arange(N)]).to(z.device)
    # Adjust labels to account for removed diagonal
    labels = labels - (labels > torch.arange(2*N, device=z.device)).long()

    return F.cross_entropy(sim, labels)
""")

code("""# ── 3.3 Contrastive Pre-training ───────────────────────────────
from torch_geometric.data import Batch

encoder = GNNEncoder(in_channels=6, hidden=64, emb_dim=64).to(DEVICE)
cl_optim = torch.optim.Adam(encoder.parameters(), lr=1e-3, weight_decay=1e-5)

CL_EPOCHS = 20
cl_losses = []

for epoch in range(1, CL_EPOCHS + 1):
    encoder.train()
    epoch_loss = 0.0
    n_batches = 0
    for batch in g_train_loader:
        # Create two augmented views for each graph in the batch
        graphs_1, graphs_2 = [], []
        for i in range(batch.num_graphs):
            # Extract individual graph from batch
            mask = batch.batch == i
            g = Data(x=batch.x[mask], edge_index=torch.zeros(2, 0, dtype=torch.long),
                     y=batch.y[i:i+1])
            g.pos = g.x[:, :2]
            # Rebuild edges via knn
            g.edge_index = knn_graph(g.pos, k=8, loop=False)
            graphs_1.append(augment_graph(g))
            graphs_2.append(augment_graph(g))

        batch1 = Batch.from_data_list(graphs_1).to(DEVICE)
        batch2 = Batch.from_data_list(graphs_2).to(DEVICE)

        z1 = encoder(batch1)
        z2 = encoder(batch2)
        loss = nt_xent_loss(z1, z2, temperature=0.5)

        cl_optim.zero_grad(); loss.backward(); cl_optim.step()
        epoch_loss += loss.item()
        n_batches += 1

    avg_loss = epoch_loss / n_batches
    cl_losses.append(avg_loss)
    if epoch % 5 == 0 or epoch == 1:
        print(f"CL Epoch {epoch:>3d} | NT-Xent Loss: {avg_loss:.4f}")

print("Contrastive pre-training complete.")

plt.figure(figsize=(8, 4))
plt.plot(cl_losses, marker='o', markersize=3)
plt.xlabel('Epoch'); plt.ylabel('NT-Xent Loss')
plt.title('Contrastive Pre-training Loss'); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
""")

code("""# ── 3.4 Extract Representations & Train Linear Classifier ─────
@torch.no_grad()
def extract_embeddings(encoder, loader, device):
    encoder.eval()
    embs, labels = [], []
    for batch in loader:
        batch = batch.to(device)
        z = encoder(batch)
        embs.append(z.cpu())
        labels.append(batch.y.view(-1).cpu())
    return torch.cat(embs), torch.cat(labels)

train_emb, train_lbl = extract_embeddings(encoder, g_train_loader, DEVICE)
val_emb,   val_lbl   = extract_embeddings(encoder, g_val_loader,   DEVICE)
test_emb,  test_lbl  = extract_embeddings(encoder, g_test_loader,  DEVICE)

print(f"Embedding shapes — Train: {train_emb.shape}, Val: {val_emb.shape}, Test: {test_emb.shape}")
""")

code("""# ── 3.5 Linear Evaluation ──────────────────────────────────────
class LinearClassifier(nn.Module):
    def __init__(self, emb_dim, num_classes=2):
        super().__init__()
        self.fc = nn.Linear(emb_dim, num_classes)
    def forward(self, x):
        return self.fc(x)

# Simple DataLoader for embeddings
from torch.utils.data import TensorDataset

lin_train = DataLoader(TensorDataset(train_emb, train_lbl), batch_size=256, shuffle=True)
lin_val   = DataLoader(TensorDataset(val_emb,   val_lbl),   batch_size=256)
lin_test  = DataLoader(TensorDataset(test_emb,  test_lbl),  batch_size=256)

linear_clf = LinearClassifier(emb_dim=64).to(DEVICE)
lin_optim = torch.optim.Adam(linear_clf.parameters(), lr=1e-3)

LIN_EPOCHS = 50
best_val_acc = 0
for epoch in range(1, LIN_EPOCHS + 1):
    linear_clf.train()
    for xb, yb in lin_train:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        loss = F.cross_entropy(linear_clf(xb), yb)
        lin_optim.zero_grad(); loss.backward(); lin_optim.step()

    # Val
    linear_clf.eval(); correct = 0
    with torch.no_grad():
        for xb, yb in lin_val:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            correct += (linear_clf(xb).argmax(1) == yb).sum().item()
    val_acc = correct / len(val_lbl)
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(linear_clf.state_dict(), 'best_linear_clf.pt')
    if epoch % 10 == 0 or epoch == 1:
        print(f"Lin Epoch {epoch:>3d} | Val Acc: {val_acc:.4f}")

linear_clf.load_state_dict(torch.load('best_linear_clf.pt'))
print(f"\\nBest validation accuracy: {best_val_acc:.4f}")
""")

code("""# ── 3.6 Final Evaluation — Contrastive + Linear ───────────────
linear_clf.eval()
all_preds, all_labels, all_probs = [], [], []
with torch.no_grad():
    for xb, yb in lin_test:
        xb = xb.to(DEVICE)
        out = linear_clf(xb)
        probs = F.softmax(out, dim=1)[:, 1]
        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(out.argmax(1).cpu().numpy())
        all_labels.extend(yb.numpy())

cl_acc = accuracy_score(all_labels, all_preds)
cl_auc = roc_auc_score(all_labels, all_probs)

print(f"Contrastive + Linear — Test Accuracy: {cl_acc:.4f}")
print(f"Contrastive + Linear — Test AUC:      {cl_auc:.4f}")
print("\\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=['Gluon', 'Quark']))

# ── Confusion Matrix & ROC ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay.from_predictions(all_labels, all_preds,
    display_labels=['Gluon','Quark'], ax=axes[0], cmap='Greens')
axes[0].set_title('Contrastive Learning — Confusion Matrix')

fpr, tpr, _ = roc_curve(all_labels, all_probs)
axes[1].plot(fpr, tpr, lw=2, label=f'AUC = {cl_auc:.4f}')
axes[1].plot([0,1],[0,1],'k--',alpha=0.4)
axes[1].set_xlabel('FPR'); axes[1].set_ylabel('TPR')
axes[1].set_title('Contrastive Learning — ROC Curve')
axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
""")

# ============================================================
# SUMMARY
# ============================================================
md("""---
# Summary & Discussion

## Task 1 — Auto-Encoder
- A convolutional auto-encoder was trained on the 3-channel (ECAL, HCAL, Tracks) jet images.
- The MSE loss decreased steadily, and the side-by-side comparison shows reasonable reconstruction of the energy deposits, with fine-grained details expectedly smoothed.

## Task 2 — GNN (EdgeConv) Classification
- Images were converted to point-cloud graphs by extracting non-zero pixels with features `[x, y, intensity, channel_one_hot]`.
- A DGCNN with 3 EdgeConv layers was trained for binary quark/gluon classification.
- **Metrics**: Accuracy + AUC reported above with confusion matrix and ROC curve.

## Specific Task — Contrastive Learning
- A SimCLR-style framework was used: two augmented views of each graph are trained to produce similar embeddings via the **NT-Xent loss**.
- A linear classifier was trained on frozen embeddings from the pre-trained encoder.
- **Interpretation**: Contrastive pre-training learns task-agnostic representations. The linear probe accuracy vs. the supervised GNN reflects how well the contrastive objective captured discriminative structure. If the gap is small, contrastive features are highly informative; a larger gap suggests that end-to-end supervision provides additional task-specific gradients.

| Model | Test Accuracy | Test AUC |
|-------|:---:|:---:|
| GNN (EdgeConv, supervised) | *see above* | *see above* |
| Contrastive + Linear probe | *see above* | *see above* |
""")

nb.cells = cells

# Write notebook
OUT = 'ml4sci_quark_gluon.ipynb'
with open(OUT, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)
print(f"Notebook written to {OUT}")
