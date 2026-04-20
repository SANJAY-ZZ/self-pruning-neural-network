import torch
import numpy as np
import matplotlib.pyplot as plt


# ---------------- SEED ---------------- #

def set_seed(seed=42):

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------- SPARSITY LOSS ---------------- #

def compute_sparsity_loss(model):

    total = 0

    for module in model.modules():

        if hasattr(module, "gate_scores"):

            gates = torch.sigmoid(module.gate_scores)

            total += torch.mean(gates)   # normalized L1

    return total


# ---------------- SPARSITY METRIC ---------------- #

def calculate_sparsity(model, threshold=0.05):

    total = 0
    zero = 0

    with torch.no_grad():

        for module in model.modules():

            if hasattr(module, "gate_scores"):

                gates = torch.sigmoid(module.gate_scores)

                total += gates.numel()

                zero += (gates < threshold).sum().item()

    return 100 * zero / total


# ---------------- PLOT ---------------- #

def plot_gate_distribution(model, save_path, lambda_val=None):

    all_gates = []

    with torch.no_grad():

        for module in model.modules():

            if hasattr(module, "gate_scores"):

                gates = torch.sigmoid(module.gate_scores)

                all_gates.extend(gates.cpu().numpy().flatten())

    plt.figure()

    plt.hist(all_gates, bins=60)

    plt.title(f"Gate Distribution (lambda={lambda_val})")

    plt.xlabel("gate value")

    plt.ylabel("count")

    plt.savefig(save_path)

    plt.close()

    print("saved plot:", save_path)


# ---------------- EVALUATE ---------------- #

def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            preds = outputs.argmax(dim=1)

            correct += (preds == labels).sum().item()

            total += labels.size(0)

    model.train()

    return 100 * correct / total