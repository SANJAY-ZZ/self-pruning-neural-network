# Self-Pruning Neural Network

A PyTorch implementation of a feedforward network that **prunes its own weights during training** using learnable gate parameters and L1 sparsity regularization.

---

## How Pruning Works

Every weight in the network has a paired **gate score** `g`. During the forward pass:

```
gate  = sigmoid(g)          ∈ (0, 1)
effective_weight = weight * gate
```

The training loss combines cross-entropy (task performance) and an L1 penalty on gate values (sparsity):

```
Total Loss = CrossEntropyLoss + λ · Σ gate_i
```

- The **task loss** gradient keeps useful connections open.
- The **sparsity loss** gradient constantly pushes all gates toward zero.
- Connections that genuinely reduce classification error "win" this competition; redundant ones are gated out.

Unlike post-hoc pruning (train → prune → fine-tune), this approach produces a sparse, task-adapted network in a **single training run**.

---

## Project Structure

```
self_pruning_nn/
├── model.py          # PrunableLinear layer + SelfPruningNet architecture
├── train.py          # Training pipeline (3 lambda experiments)
├── utils.py          # Sparsity loss, metrics, visualization, seed
├── report.md         # Technical report with results table and analysis
├── requirements.txt  # Python dependencies
├── README.md         # This file
├── data/             # CIFAR-10 (auto-downloaded on first run)
└── outputs/
    ├── results.json                    # Accuracy + sparsity for each λ
    ├── model_lam1e-05.pt               # Saved model checkpoints
    ├── model_lam1e-04.pt
    ├── model_lam1e-03.pt
    ├── gate_distribution_lam1e-05.png  # Gate histogram plots
    ├── gate_distribution_lam1e-04.png
    └── gate_distribution_lam1e-03.png
```

---

## Installation

**Requirements:** Python 3.8+, pip

```bash
# Clone / download the project, then:
pip install -r requirements.txt
```

CUDA is optional — the code automatically uses GPU if available.

---

## Running Training

```bash
python train.py
```

This will:

1. Download CIFAR-10 to `./data/` (first run only, ~170 MB)
2. Train three models — one for each λ ∈ {1e-5, 1e-4, 1e-3} — for 20 epochs each
3. Print per-epoch loss, final test accuracy, and sparsity for each experiment
4. Save gate distribution plots and model checkpoints to `./outputs/`
5. Print a summary table and save `outputs/results.json`

**Expected wall-clock time:**

| Hardware | Time (approx.) |
|----------|---------------|
| GPU (RTX 3080) | ~15–20 min |
| CPU (8-core)   | ~60–90 min |

---

## Expected Output

Console:

```
Device: cuda

Loading CIFAR-10 dataset...
  Train batches : 391
  Test  batches : 79

============================================================
  Training with λ = 1e-05
============================================================
  Epoch [ 1/20]  avg_loss = 1.9312
  Epoch [ 5/20]  avg_loss = 1.6847
  ...
  Epoch [20/20]  avg_loss = 1.4103

  → Test Accuracy : 50.32%
  → Sparsity      :  8.14%
  → Gate distribution saved to: outputs/gate_distribution_lam1e-05.png
  → Model saved to : outputs/model_lam1e-05.pt

... (repeated for λ = 1e-4, 1e-3)

=======================================================
  Lambda          Test Acc (%)    Sparsity (%)
  ------------    --------------  --------------
  1e-05                  50.32            8.14
  1e-04                  48.61           31.47
  1e-03                  43.18           72.09
=======================================================
```

Gate distribution plots show a large spike near 0 (pruned connections) and a tail of active connections above the 0.01 threshold.

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| Sigmoid on gate scores | Bounds gates to (0,1); differentiable soft switch |
| L1 (not L2) on gates | Constant gradient pushes gates to exactly zero |
| Adam optimizer | Handles non-smooth L1 landscape via adaptive LR |
| Fresh model per λ | Ensures fair comparison across experiments |
| Kaiming weight init | Standard for ReLU networks; stable gradients from epoch 1 |
