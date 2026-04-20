import os
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from model import SelfPruningNet
from utils import (
    set_seed,
    compute_sparsity_loss,
    calculate_sparsity,
    plot_gate_distribution,
    evaluate,
)

CONFIG = {

    "seed": 42,

    "epochs": 30,

    "batch_size": 128,

    "lr": 5e-4,

    "lambdas": [1e-3, 1e-2, 1e-1],   # stronger sparsity pressure

    "data_dir": "./data",

    "output_dir": "./outputs",

}


# ---------------- DATA ---------------- #

def get_data():

    transform_train = transforms.Compose([

        transforms.RandomHorizontalFlip(),

        transforms.RandomCrop(32, padding=4),

        transforms.ToTensor(),

        transforms.Normalize(

            (0.4914, 0.4822, 0.4465),

            (0.2470, 0.2435, 0.2616),

        ),
    ])

    transform_test = transforms.Compose([

        transforms.ToTensor(),

        transforms.Normalize(

            (0.4914, 0.4822, 0.4465),

            (0.2470, 0.2435, 0.2616),

        ),
    ])

    train_dataset = torchvision.datasets.CIFAR10(

        root=CONFIG["data_dir"],

        train=True,

        download=True,

        transform=transform_train,

    )

    test_dataset = torchvision.datasets.CIFAR10(

        root=CONFIG["data_dir"],

        train=False,

        download=True,

        transform=transform_test,

    )

    train_loader = DataLoader(

        train_dataset,

        batch_size=CONFIG["batch_size"],

        shuffle=True,

    )

    test_loader = DataLoader(

        test_dataset,

        batch_size=CONFIG["batch_size"],

        shuffle=False,

    )

    return train_loader, test_loader


# ---------------- TRAIN ---------------- #

def train_model(lam, train_loader, test_loader, device):

    print("\nTraining with lambda =", lam)

    set_seed(CONFIG["seed"])

    model = SelfPruningNet().to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])

    criterion = nn.CrossEntropyLoss()

    for epoch in range(CONFIG["epochs"]):

        total_loss = 0

        for images, labels in train_loader:

            images = images.to(device)

            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            ce_loss = criterion(outputs, labels)

            sp_loss = compute_sparsity_loss(model)

            loss = ce_loss + lam * sp_loss

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        if epoch % 5 == 0:

            print("epoch", epoch, "loss", total_loss)

    acc = evaluate(model, test_loader, device)

    sparsity = calculate_sparsity(model)

    print("accuracy:", acc)

    print("sparsity:", sparsity)

    os.makedirs(CONFIG["output_dir"], exist_ok=True)

    plot_gate_distribution(

        model,

        os.path.join(CONFIG["output_dir"], f"gates_{lam}.png"),

        lam

    )

    torch.save(

        model.state_dict(),

        os.path.join(CONFIG["output_dir"], f"model_{lam}.pt")

    )

    return {

        "lambda": lam,

        "accuracy": acc,

        "sparsity": sparsity,

    }


# ---------------- MAIN ---------------- #

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, test_loader = get_data()

    results = []

    for lam in CONFIG["lambdas"]:

        results.append(

            train_model(lam, train_loader, test_loader, device)

        )

    with open(

        os.path.join(CONFIG["output_dir"], "results.json"),

        "w"

    ) as f:

        json.dump(results, f, indent=2)

    print("\nFINAL RESULTS")

    for r in results:

        print(r)


if __name__ == "__main__":

    main()