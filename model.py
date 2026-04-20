"""
model.py — Self-Pruning Neural Network

Implements:
  - PrunableLinear: a linear layer with learnable gate parameters
  - SelfPruningNet: feedforward CIFAR-10 classifier using PrunableLinear layers
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    """
    A linear layer augmented with learnable gate scores.

    Each weight has a corresponding gate_score. During the forward pass:
        gates = sigmoid(gate_scores)           # Squash to (0, 1)
        pruned_weights = weight * gates        # Element-wise gating
        output = F.linear(input, pruned_weights, bias)

    When a gate approaches 0, its corresponding weight is effectively removed
    from the network. L1 regularization on gate values encourages this sparsity.
    Gradients flow through both `weight` and `gate_scores` via autograd.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Learnable weight matrix (standard linear layer weight)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))

        # Learnable bias
        self.bias = nn.Parameter(torch.zeros(out_features))

        # Learnable gate scores — same shape as weight.
        # sigmoid(gate_scores) gives the gate values in (0, 1).
        # Initialized near zero so sigmoid(0) = 0.5 (no initial bias toward pruning).
        self.gate_scores = nn.Parameter(torch.zeros(out_features, in_features))

        # Initialize weights with Kaiming uniform (standard for ReLU networks)
        nn.init.kaiming_uniform_(self.weight, nonlinearity='relu')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Compute gate values in (0, 1) via sigmoid
        gates = torch.sigmoid(self.gate_scores)

        # Apply gates to weights element-wise — this is the pruning mechanism
        pruned_weights = self.weight * gates

        # Standard linear transformation using gated weights
        return F.linear(x, pruned_weights, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return the current gate values (detached from the computation graph)."""
        return torch.sigmoid(self.gate_scores).detach()

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}"


class SelfPruningNet(nn.Module):
    """
    Feedforward network for CIFAR-10 classification using PrunableLinear layers.

    Architecture:
        Flatten  →  PrunableLinear(3072, 512)  →  ReLU
                 →  PrunableLinear(512,  256)  →  ReLU
                 →  PrunableLinear(256,   10)

    Input: CIFAR-10 images of shape (B, 3, 32, 32)
    Output: logits of shape (B, 10)
    """

    def __init__(self):
        super().__init__()

        # CIFAR-10 images are 3×32×32 = 3072 input features when flattened
        self.flatten = nn.Flatten()

        self.fc1 = PrunableLinear(3072, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)          # (B, 3072)
        x = self.relu(self.fc1(x))   # (B, 512)
        x = self.relu(self.fc2(x))   # (B, 256)
        x = self.fc3(x)              # (B, 10)  — logits, no activation
        return x

    def prunable_layers(self):
        """Yield all PrunableLinear layers in the network."""
        for module in self.modules():
            if isinstance(module, PrunableLinear):
                yield module
