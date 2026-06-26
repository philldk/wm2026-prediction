import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from pathlib import Path
from tqdm import tqdm
import matplotlib.pyplot as plt

from .model import ScorePredictorNet, poisson_nll_loss, FEATURE_DIM

MODEL_DIR = Path(__file__).parent.parent / "outputs"
MODEL_PATH = MODEL_DIR / "model.pt"


def _split_features(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """X enthält [home_features (11), away_features (11)] pro Zeile."""
    mid = FEATURE_DIM
    home_feat = X[:, :mid]
    away_feat = X[:, mid:mid * 2]
    neutral   = X[:, mid + 9]   # neutral-Flag ist Index 9 im home-Vektor
    return home_feat, away_feat, neutral


def train(
    X: np.ndarray,
    y: np.ndarray,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_split: float = 0.15,
    patience: int = 15,
    device: str | None = None,
) -> ScorePredictorNet:

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training auf: {device}  |  Samples: {len(X)}")

    home_feat, away_feat, neutral = _split_features(X)

    t_home    = torch.tensor(home_feat, dtype=torch.float32)
    t_away    = torch.tensor(away_feat, dtype=torch.float32)
    t_neutral = torch.tensor(neutral,   dtype=torch.float32)
    t_y       = torch.tensor(y,         dtype=torch.float32)

    dataset = TensorDataset(t_home, t_away, t_neutral, t_y)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size)

    model = ScorePredictorNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for h, a, n, labels in train_loader:
            h, a, n, labels = h.to(device), a.to(device), n.to(device), labels.to(device)
            optimizer.zero_grad()
            lam_h, lam_a = model(h, a, n)
            loss = poisson_nll_loss(lam_h, lam_a, labels[:, 0], labels[:, 1])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(h)

        epoch_loss /= train_size

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for h, a, n, labels in val_loader:
                h, a, n, labels = h.to(device), a.to(device), n.to(device), labels.to(device)
                lam_h, lam_a = model(h, a, n)
                val_loss += poisson_nll_loss(lam_h, lam_a, labels[:, 0], labels[:, 1]).item() * len(h)
        val_loss /= val_size

        train_losses.append(epoch_loss)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), MODEL_PATH)
        else:
            no_improve += 1

        if epoch % 10 == 0:
            print(f"Epoch {epoch:3d}/{epochs}  train={epoch_loss:.4f}  val={val_loss:.4f}")

        if no_improve >= patience:
            print(f"Early stopping nach Epoch {epoch}")
            break

    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    _plot_loss(train_losses, val_losses)
    print(f"Bestes Modell gespeichert: {MODEL_PATH}  (val_loss={best_val_loss:.4f})")
    return model


def _plot_loss(train_losses: list, val_losses: list) -> None:
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train")
    plt.plot(val_losses,   label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Poisson NLL Loss")
    plt.title("Training Verlauf")
    plt.legend()
    plt.tight_layout()
    path = MODEL_DIR / "loss_curve.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"Loss-Kurve gespeichert: {path}")


def load_model(device: str | None = None) -> ScorePredictorNet:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ScorePredictorNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.to(device)
    model.eval()
    return model


