import os
import numpy as np

NX = 64
NT = 100
N_SAMPLES = 1000
K_MODES = 8
ALPHA = 0.01
T_END = 1.0


def heat_solution(coeffs, x, t, alpha):
    u = np.zeros((len(x), len(t)))
    for k in range(1, len(coeffs) + 1):
        decay = np.exp(-alpha * (k * np.pi) ** 2 * t)
        u += coeffs[k - 1] * np.outer(np.sin(k * np.pi * x), decay)
    return u


def main():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 1, NX)
    t = np.linspace(0, T_END, NT)

    X = np.zeros((N_SAMPLES, NX), dtype=np.float32)
    Y = np.zeros((N_SAMPLES, NX, NT), dtype=np.float32)
    for n in range(N_SAMPLES):
        coeffs = rng.normal(size=K_MODES) / np.arange(1, K_MODES + 1)
        Y[n] = heat_solution(coeffs, x, t, ALPHA)
        X[n] = Y[n][:, 0]

    os.makedirs("data", exist_ok=True)
    np.savez("data/heat1d.npz", X=X, Y=Y, x=x, t=t, alpha=ALPHA)
    print(f"data/heat1d.npz  X {X.shape}  Y {Y.shape}  alpha={ALPHA}  t in [0, {T_END}]")


if __name__ == "__main__":
    main()
