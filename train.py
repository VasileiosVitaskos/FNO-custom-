import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from fno import FNO1d

MODES = 16
WIDTH = 64
EPOCHS = 100
LR = 1e-3
BATCH = 32
N_TEST = 100


def main():
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = np.load("data/heat1d.npz")
    X = torch.tensor(data["X"])  # [N, nx]
    Y = torch.tensor(data["Y"])  # [N, nx, nt]
    nt = Y.shape[2]

    X_train, Y_train = X[:-N_TEST], Y[:-N_TEST]
    X_test, Y_test = X[-N_TEST:], Y[-N_TEST:]

    stats = {
        "x_mean": X_train.mean().item(),
        "x_std": X_train.std().item(),
        "y_mean": Y_train.mean().item(),
        "y_std": Y_train.std().item(),
    }
    Xn_train = ((X_train - stats["x_mean"]) / stats["x_std"]).unsqueeze(-1)  # [N, nx, 1]
    Yn_train = (Y_train - stats["y_mean"]) / stats["y_std"]
    Xn_test = ((X_test - stats["x_mean"]) / stats["x_std"]).unsqueeze(-1)

    loader = DataLoader(TensorDataset(Xn_train, Yn_train), batch_size=BATCH, shuffle=True)
    model = FNO1d(MODES, WIDTH, nt).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    print(f"device {device}  train {len(Xn_train)}  test {N_TEST}  modes {MODES}  width {WIDTH}")
    for epoch in range(EPOCHS):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        if epoch == 0 or (epoch + 1) % 10 == 0:
            print(f"epoch {epoch + 1:3d}/{EPOCHS}  train mse {total / len(Xn_train):.6f}")

    model.eval()
    with torch.no_grad():
        pred = model(Xn_test.to(device)).cpu() * stats["y_std"] + stats["y_mean"]
    rel = (torch.linalg.norm(pred - Y_test) / torch.linalg.norm(Y_test)).item()
    print(f"test relative L2 error {rel:.4f}  ({N_TEST} samples the model never saw)")

    torch.save(
        {"model": model.state_dict(), "stats": stats, "config": {"modes": MODES, "width": WIDTH, "nt": nt}},
        "fno1d_model.pth",
    )
    print("saved fno1d_model.pth")


if __name__ == "__main__":
    main()
