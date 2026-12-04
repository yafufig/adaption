"""Between-image validation demo on SYNTHETIC people (no respondent data).

Do people of different psychotypes get measurably different pictures?
  1. synthetic people drawn around 4 type centroids (illustrative, shaped like the
     four-type solution of Gerlach et al. 2018; not their numbers)
  2. each person -> holistic image (congruent / arbitrary / anti) via psychotype_render
  3. cheap image features (no VLM): HSV statistics, edge density, foreground share,
     downsampled colour layout
  4. between-image metrics:
     - RSA: Spearman(profile distances, image-feature distances)
     - type separability: silhouette of true types in image space, kNN type accuracy
     - unsupervised: ARI(k-means on images, true types)
     - re-render check: same person, other nuisance seed, closer than another person?
"""
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import rgb_to_hsv
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from psychotype_render import DIMS, holistic

TYPES = {  # illustrative centroids on E, A, ES, O, extremity, acquiescence
    "average": [0, 0, 0, 0, 0, 0],
    "reserved": [-0.6, 0.1, 0.5, -0.5, -0.3, 0],
    "self-centred": [0.6, -0.7, -0.2, -0.3, 0.4, 0.2],
    "role model": [0.6, 0.6, 0.6, 0.5, 0, 0.1],
}


def render(z, mapping, seed, px=96):
    fig = plt.figure(figsize=(1.5, 1.5), dpi=px / 1.5)
    ax = fig.add_axes([0, 0, 1, 1])
    holistic(ax, z, mapping, seed)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3] / 255.0
    plt.close(fig)
    return img


def features(img):
    hsv = rgb_to_hsv(img)
    bg = img[2, 2]
    fg = np.abs(img - bg).sum(-1) > 0.05
    gy, gx = np.gradient(hsv[..., 2])
    edge = np.hypot(gx, gy)
    f = [fg.mean(), edge.mean(), (edge > 0.1).mean(), bg.mean()]
    for ch in range(3):
        v = hsv[..., ch][fg] if fg.any() else np.zeros(1)
        f += [v.mean(), v.std()]
    hue_hist = np.histogram(hsv[..., 0][fg], bins=8, range=(0, 1))[0] / max(fg.sum(), 1)
    small = img.reshape(8, 12, 8, 12, 3).mean((1, 3)).ravel()
    return np.concatenate([f, hue_hist, 0.2 * small])


def main(out):
    rng = np.random.default_rng(1)
    names = list(TYPES)
    labels = rng.integers(len(names), size=240)
    Z = np.clip(np.array([TYPES[names[l]] for l in labels]) + rng.normal(0, 0.25, (240, 6)), -1, 1)
    prof_d = pdist(Z)
    result = {}
    for mapping in ("congruent", "arbitrary", "anti"):
        F = np.array([features(render(dict(zip(DIMS, z)), mapping, seed=i)) for i, z in enumerate(Z)])
        F2 = np.array([features(render(dict(zip(DIMS, z)), mapping, seed=10_000 + i)) for i, z in enumerate(Z[:60])])
        X = StandardScaler().fit_transform(np.vstack([F, F2]))
        Xa, Xb = X[:240], X[240:]
        D = squareform(pdist(Xa))
        cross = np.linalg.norm(Xb[:, None] - Xa[None, :60], axis=-1)  # rerender vs originals
        rerender_hit = float((cross.argmin(1) == np.arange(60)).mean())
        result[mapping] = {
            "rsa_spearman": float(spearmanr(prof_d, pdist(Xa))[0]),
            "silhouette_true_types": float(silhouette_score(Xa, labels)),
            "knn_type_accuracy_cv": float(cross_val_score(KNeighborsClassifier(7), Xa, labels, cv=5).mean()),
            "ari_kmeans4": float(adjusted_rand_score(labels, KMeans(4, n_init=10, random_state=0).fit_predict(Xa))),
            "rerender_identification_top1": rerender_hit,
        }
        print(mapping, result[mapping], flush=True)
    result["reference_profiles_themselves"] = {
        "silhouette_true_types": float(silhouette_score(Z, labels)),
        "knn_type_accuracy_cv": float(cross_val_score(KNeighborsClassifier(7), Z, labels, cv=5).mean()),
        "ari_kmeans4": float(adjusted_rand_score(labels, KMeans(4, n_init=10, random_state=0).fit_predict(Z))),
    }
    result["chance_type_accuracy"] = 0.25
    result["note"] = "synthetic people, cheap pixel features, no VLM; illustrates the metrics only"
    with open(out, "w") as s:
        json.dump(result, s, indent=1)
    # figure: 4 types x 5 people, congruent
    fig, axes = plt.subplots(4, 6, figsize=(12, 8))
    for t, name in enumerate(names):
        idx = np.where(labels == t)[0][:6]
        for j, i in enumerate(idx):
            axes[t, j].imshow(render(dict(zip(DIMS, Z[i])), "congruent", seed=i, px=160)); axes[t, j].axis("off")
        axes[t, 0].set_title(name, loc="left", fontsize=10)
    fig.suptitle("Synthetic people of 4 illustrative types, congruent mapping (6 people per row)")
    fig.tight_layout(); fig.savefig(out.replace(".json", ".png"), dpi=100)


if __name__ == "__main__":
    main(sys.argv[1])
