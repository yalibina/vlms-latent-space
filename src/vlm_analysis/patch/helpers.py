import numpy as np
import pandas as pd

def iter_images(arr, batch_size=32, drop_cls=True):
    N = arr.shape[0]
    for i in range(0, N, batch_size):
        x = arr[i:i+batch_size]                       # (B, T, D)
        if drop_cls:
            x = x[:, 1:, :]                           # (B, T, D)
        yield i, x

def l2_normalize(x, eps=1e-8):
    # x: (..., D)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (n + eps)

def mean_pool(X, drop_cls=True):
    # X : [N, T, D]
    if drop_cls:
        X = X[:, 1:, :]
    return X.mean(axis=1)

def construct_df(overlaps_mean, overlaps_var, T, k=10):
    df = pd.DataFrame({
    "overlap_mean": overlaps_mean,
    "overlap_var": overlaps_var,
    })

    # baseline correction
    k = 10
    baseline = k / (T - 1)

    df["signal"] = df["overlap_mean"] - baseline
    df["ratio"] = df["overlap_mean"] / baseline

    q10 = df["overlap_mean"].quantile(0.1)
    q50 = df["overlap_mean"].quantile(0.5)
    q90 = df["overlap_mean"].quantile(0.9)

    def label(x):
        if x <= q10:
            return "low_stability"
        elif x <= q90:
            return "medium_stability"
        else:
            return "high_stability"

    df["regime"] = df["overlap_mean"].apply(label)
    print("baseline mean overlap:", baseline)

    return df

def pixel_shuffle_space_to_depth(enc):
    """
    enc: (H, W, D)  e.g. (26, 26, 1152)
    returns: (H/2, W/2, 4D)  e.g. (13, 13, 4608)
    """
    B, H, W, D = enc.shape
    assert H % 2 == 0 and W % 2 == 0

    x = enc.reshape(B, H//2, 2, W//2, 2, D)
    x = x.transpose(0, 1, 3, 2, 4, 5)   # (B, H/2, W/2, 2, 2, D)
    return x.reshape(B, H//2, W//2, 4 * D)

def flatten_grid(x):
    """
    (H, W, D) -> (T, D)
    """
    B, H, W, D = x.shape
    return x.reshape(B, H * W, D)