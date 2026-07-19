import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from helpers import iter_images, flatten_grid

def compute_token_covariance(X_mm, batch_size=32, drop_cls=True, aya=False):
    """
    X_mm: (N, T, D)
    returns: (D, D) covariance matrix over all tokens
    """
    D = X_mm.shape[-1]
    C = np.zeros((D, D), dtype=np.float64)
    total_tokens = 0

    # first pass mean (important for correctness)
    mean = np.zeros(D, dtype=np.float64)

    for (_, batch) in tqdm(iter_images(X_mm, batch_size, drop_cls)):
        if aya:
            batch = flatten_grid(batch)
        X = batch.reshape(-1, D).astype(np.float64)
        mean += X.sum(axis=0)
        total_tokens += X.shape[0]

    mean /= total_tokens

    # second pass covariance
    for (_, batch) in tqdm(iter_images(X_mm, batch_size, drop_cls)):
        X = batch.reshape(-1, D).astype(np.float64)
        X -= mean
        C += X.T @ X

    C /= (total_tokens - 1)
    return C

def eigen_and_pr(C):
    eigvals = np.linalg.eigvalsh(C)[::-1] 

    pr = (eigvals.sum() ** 2) / (np.sum(eigvals ** 2) + 1e-12)

    return eigvals, pr

def plot_spectrum(eigvals, title="Eigenvalue spectrum"):
    plt.figure()
    plt.plot(eigvals / eigvals[0])
    plt.yscale("log")
    plt.xlabel("Component index")
    plt.ylabel("Normalized eigenvalue (log scale)")
    plt.title(title)
    plt.show()

def plot_evr(eigvals, title=""):
    eigvals = np.maximum(eigvals, 0)
    plt.figure()
    plt.plot(eigvals / (np.sum(eigvals) + 1e-12))
    plt.yscale("log")
    plt.xlabel("Component index")
    plt.ylabel("Normalized eigenvalue (log scale)")
    plt.title(title)
    plt.show()

def anisotropy_metrics(eigvals, eps=1e-12):
    eigvals = np.maximum(eigvals, 0)

    # 1. dominance
    A_max = eigvals[0] / (eigvals.sum() + eps)

    # 2. condition number
    A_cond = eigvals[0] / (eigvals[-1] + eps)

    # 3. entropy-based anisotropy
    p = eigvals / (eigvals.sum() + eps)
    H = -np.sum(p * np.log(p + eps))
    A_entropy = H / np.log(len(eigvals))

    return {
        "dominance": float(A_max),
        "condition": float(A_cond),
        "entropy": float(A_entropy)
    }

def run_token_level_analysis(X_mm, batch_size=32, model="model", ds="ds", drop_cls=True, aya=False):
    C = compute_token_covariance(X_mm, batch_size=batch_size, drop_cls=drop_cls, aya=aya)
    eigvals, pr = eigen_and_pr(C)

    print(f"Participation Ratio (effective rank): {pr:.2f}")
    plot_spectrum(eigvals, title=f"{model} spectrum per-image for {ds} dataset")
    plot_evr(eigvals, title=f"{model} EVR per-image for {ds} dataset")
    
    print(anisotropy_metrics(eigvals))

    return eigvals, pr

def center(X):
    return X - X.mean(axis=0, keepdims=True)

def linear_cka(X, Y):
    """
    X: (N, d1)
    Y: (N, d2)
    """
    X = center(X)
    Y = center(Y)

    XT_Y = X.T @ Y
    numerator = np.linalg.norm(XT_Y, ord='fro') ** 2

    denom = (
        np.linalg.norm(X.T @ X, ord='fro') *
        np.linalg.norm(Y.T @ Y, ord='fro')
    )

    return numerator / denom