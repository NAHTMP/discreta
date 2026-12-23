import math
import warnings

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D


def _color(index):
    return plt.get_cmap("tab20").colors[index % 20]


def plot_clusters(clustering):
    """Project the observations and fitted modes, leaving Hamming assignments intact."""
    points = clustering.data_points_all
    modes = clustering.centroids
    if len(points) < 2 or len(points[0].coordinates) < 2:
        warnings.warn("PCA skipped: at least two observations and two features are required.")
        return None
    rows = [p.coordinates for p in points]
    if all(row == rows[0] for row in rows):
        warnings.warn("PCA skipped: all observations are identical.")
        return None

    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, svd_solver="full").fit(rows)
    observations = pca.transform(rows)
    representatives = pca.transform([c.coordinates for c in modes])
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    indices = {c: j for j, c in enumerate(modes)}
    labels = [indices[p.assigned_centroid] for p in points]
    ax.scatter(*observations.T, c=[_color(j) for j in labels], s=46, marker="o")
    active = set(labels)
    for j, (x, y) in enumerate(representatives):
        ax.scatter(x, y, color=_color(j), s=220, marker="*", edgecolors="black", zorder=3)
        if len(modes) <= 15:
            label = f"C{j}" if j in active else f"C{j} (empty)"
            ax.annotate(label, (x, y), xytext=(7, 7), textcoords="offset points", fontsize=9)

    def axis_label(i):
        ratio = pca.explained_variance_ratio_[i]
        suffix = f" ({ratio:.1%} variance)" if math.isfinite(ratio) else ""
        return f"Principal component {i + 1}{suffix}"

    ax.set(xlabel=axis_label(0), ylabel=axis_label(1),
           title="Hamming clusters projected with PCA")
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    ax.margins(0.15)
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color="0.4", label="Observation"),
        Line2D([], [], marker="*", linestyle="", color="0.4", markersize=13,
               label="Representative"),
    ])
    return fig


def plot_representatives(result, feature_names=None):
    """Show every binary mode in original cluster and feature order."""
    modes = result.representatives
    k, d = len(modes), len(modes[0])
    if feature_names is not None and len(feature_names) != d:
        raise ValueError("Feature names must match the representative width.")
    width = min(16, max(6, 2 + 0.65 * d))
    height = min(18, max(3, 2 + 0.48 * k))
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    image = ax.imshow(modes, cmap=ListedColormap(["#edf2f7", "#124a72"]),
                      vmin=0, vmax=1, interpolation="nearest", aspect="auto")
    fig.colorbar(image, ax=ax, ticks=[0, 1], label="Binary value", pad=0.02)
    ticks = range(0, d, max(1, math.ceil(d / 30)))
    names = [feature_names[i] if feature_names is not None else f"F{i}" for i in ticks]
    rotate = d > 10 or max(map(len, names)) > 8
    ax.set_xticks(ticks, names, rotation=55 if rotate else 0, ha="right" if rotate else "center")
    labels = [f"C{j}" if size else f"C{j} (empty)" for j, size in enumerate(result.cluster_sizes)]
    ax.set_yticks(range(k), labels, fontsize=max(5, min(10, 850 / k)))
    for j, label in enumerate(ax.get_yticklabels()):
        label.set_color(_color(j))
        label.set_fontweight("bold")
    if d <= 20 and k <= 24:
        for j, mode in enumerate(modes):
            for i, bit in enumerate(mode):
                ax.text(i, j, str(bit), ha="center", va="center",
                        color="white" if bit else "#124a72")
    ax.set(title="Binary cluster representatives", xlabel="Feature", ylabel="Cluster")
    return fig
