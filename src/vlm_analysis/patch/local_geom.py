import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance

from helpers import iter_images, l2_normalize, pixel_shuffle_space_to_depth, flatten_grid   

def knn_indices(X, k=10):
    # X: (T, D) float32, assumed normalized for cosine
    # cosine sim = dot if normalized
    S = X @ X.T                                      # (T, T)
    np.fill_diagonal(S, -np.inf)
    idx = np.argpartition(-S, kth=k, axis=1)[:, :k]   # (T, k)
    return idx

def knn_overlap(enc_mm, proj_mm, k=10, batch_size=32, drop_cls=True):
    overlaps = []
    variance = []

    enc_iter = iter(iter_images(enc_mm, batch_size, drop_cls))
    proj_iter = iter(iter_images(proj_mm, batch_size, drop_cls))

    for (_, enc_b), (_, proj_b) in tqdm(zip(enc_iter, proj_iter)):

        enc_b = enc_b.astype(np.float32)
        proj_b = proj_b.astype(np.float32)

        enc_b = l2_normalize(enc_b)
        proj_b = l2_normalize(proj_b)

        B, T, _ = enc_b.shape

        for b in range(B):
            e_idx = knn_indices(enc_b[b], k=k)
            p_idx = knn_indices(proj_b[b], k=k)

            ov = [
                len(set(e_idx[t]).intersection(p_idx[t])) / k
                for t in range(T)
            ]

            overlaps.append(np.mean(ov))
            variance.append(np.var(ov))

    return np.array(overlaps), np.array(variance)

def plot_knn(df, k=10, ds='COCO', model='LLaVA', bins=50, xlim=None):
    overlaps_mean = np.array(df['overlap_mean'])
    print("Mean overlap:", overlaps_mean.mean())
    print("Std:", overlaps_mean.std())
    print("Min:", overlaps_mean.min())
    print("Max:", overlaps_mean.max())

    plt.hist(overlaps_mean, bins=bins)
    if xlim is not None:
        plt.xlim(*xlim)
    plt.title(f"Per-image kNN neighborhood stability for {model} on {ds} dataset")
    plt.xlabel(f"mean intersection@{k} over patches")
    plt.ylabel("count")
    plt.show()

def knn_overlap_aya(enc_mm, proj_mm, k=10, batch_size=32):
    overlaps = []
    variance = []

    enc_iter = iter(iter_images(enc_mm, batch_size, drop_cls=False))
    proj_iter = iter(iter_images(proj_mm, batch_size, drop_cls=False))

    for (_, enc_b), (_, proj_b) in tqdm(zip(enc_iter, proj_iter)):

        enc_b = enc_b.astype(np.float32)
        proj_b = proj_b.astype(np.float32)

        enc_shuffle = pixel_shuffle_space_to_depth(enc_b)

        enc_flat = flatten_grid(enc_shuffle)
        proj_flat = flatten_grid(proj_b)

        enc_flat = l2_normalize(enc_flat)
        proj_flat = l2_normalize(proj_flat)

        B, T, _ = enc_flat.shape

        for b in range(B):
            e_idx = knn_indices(enc_flat[b], k=k)
            p_idx = knn_indices(proj_flat[b], k=k)

            ov = [
                len(set(e_idx[t]).intersection(p_idx[t])) / k
                for t in range(T)
            ]

            overlaps.append(np.mean(ov))
            variance.append(np.var(ov))

    return np.array(overlaps), np.array(variance)

def plot_imgs(ds, ids):
    imgs = ds[ids]['image']
    for img in imgs:
        plt.imshow(img)
        plt.show()

def show_low_stability(ds, df):
    lows = df[df['regime'] == 'low_stability'].sort_values("overlap_mean").iloc[:10]
    ids = lows.index
    overlaps = lows.overlap_mean.values
    imgs = ds[ids]['image']
    for i in range(len(imgs)):
        plt.imshow(imgs[i])
        plt.show()
        print("mean overlap:", overlaps[i])

def show_high_stability(ds, df):
    highs = df[df['regime'] == 'high_stability'].sort_values("overlap_mean", ascending=False).iloc[:10]
    ids = highs.index
    overlaps = highs.overlap_mean.values
    imgs = ds[ids]['image']
    for i in range(len(imgs)):
        plt.imshow(imgs[i])
        plt.show()
        print("mean overlap:", overlaps[i])


def js_divergence(x, y, bins=50):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()

    vmin = min(x.min(), y.min())
    vmax = max(x.max(), y.max())

    px, _ = np.histogram(x, bins=bins, range=(vmin, vmax), density=True)
    py, _ = np.histogram(y, bins=bins, range=(vmin, vmax), density=True)

    px = px + 1e-12
    py = py + 1e-12

    px /= px.sum()
    py /= py.sum()

    # SciPy returns sqrt(JS divergence)
    return jensenshannon(px, py) ** 2

def wasserstein_1d(x, y):
    x = np.asarray(x).ravel()
    y = np.asarray(y).ravel()
    return wasserstein_distance(x, y)