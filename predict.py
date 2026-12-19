import os
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")  # no window, just write the png
import matplotlib.pyplot as plt

from fno import FNO1d
from make_data import heat_solution


def main():
    ckpt = torch.load("fno1d_model.pth", map_location="cpu", weights_only=True)
    cfg = ckpt["config"]
    stats = ckpt["stats"]
    model = FNO1d(cfg["modes"], cfg["width"], cfg["nt"])
    model.load_state_dict(ckpt["model"])
    model.eval()

    data = np.load("data/heat1d.npz")
    x = data["x"]
    t = data["t"]
    alpha = float(data["alpha"])

    coeffs = np.zeros(8)
    coeffs[1] = 1.0  # u0 = sin(2 pi x), one clean mode
    exact = heat_solution(coeffs, x, t, alpha)  # [nx, nt]

    u0 = torch.tensor(exact[:, 0], dtype=torch.float32)
    inp = ((u0 - stats["x_mean"]) / stats["x_std"]).reshape(1, -1, 1)
    with torch.no_grad():
        pred = model(inp)[0].numpy() * stats["y_std"] + stats["y_mean"]

    rel = np.linalg.norm(pred - exact) / np.linalg.norm(exact)
    print(f"u0 = sin(2 pi x)  relative L2 error over all x and t: {rel:.4f}")

    plt.figure(figsize=(10, 4))
    for j, color in ((0, "tab:blue"), (len(t) // 2, "tab:green"), (len(t) - 1, "tab:red")):
        plt.plot(x, exact[:, j], "--", color=color, label=f"exact  t={t[j]:.2f}")
        plt.plot(x, pred[:, j], color=color, label=f"FNO    t={t[j]:.2f}")
    plt.title(f"heat equation, alpha={alpha}, u0 = sin(2 pi x)   rel. error {rel:.3f}")
    plt.xlabel("x")
    plt.ylabel("u(x, t)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.4)
    plt.tight_layout()

    os.makedirs("figures", exist_ok=True)
    plt.savefig("figures/prediction.png", dpi=120)
    print("saved figures/prediction.png")


if __name__ == "__main__":
    main()
