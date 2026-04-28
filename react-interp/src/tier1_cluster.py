"""
Tier 1: activation clustering.

For each layer of GPT-2 Small, reduce the residual stream to 2D with PCA and
with UMAP, then scatter-plot each token colored by its phase. If phases cluster
separately, that's visual evidence the model represents phase information.

Output: figures/tier1_pca_umap.png  (a 2 * n_layers grid of scatterplots)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA

import umap  # pip install umap-learn


# A colorblind-friendly palette, one color per phase.
PHASE_COLORS = {
    "QUESTION":    "#4C72B0",
    "THOUGHT":     "#DD8452",
    "ACTION":      "#55A467",
    "OBSERVATION": "#C44E52",
    "ANSWER":      "#8172B2",
    "OTHER":       "#BFBFBF",
}


def plot_layer(ax, points_2d, phase_names, phase_ids, title):
    """Scatter one (2D) view onto an Axes, coloring points by phase."""
    for phase_idx, phase_name in enumerate(phase_names):
        mask = phase_ids == phase_idx
        if not mask.any():
            continue
        ax.scatter(
            points_2d[mask, 0],
            points_2d[mask, 1],
            s=6,
            alpha=0.6,
            color=PHASE_COLORS.get(phase_name, "#333333"),
            label=phase_name,
        )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    project_root = Path(__file__).resolve().parents[1]
    acts_dir = project_root / "data" / "activations"
    fig_dir = project_root / "figures"
    fig_dir.mkdir(exist_ok=True)

    resid = np.load(acts_dir / "resid_post.npy")      # (n_layers, N, d_model)
    phase_ids = np.load(acts_dir / "phase_ids.npy")   # (N,)
    with (acts_dir / "meta.json").open() as f:
        meta = json.load(f)
    phase_names = meta["phases"]
    n_layers = resid.shape[0]

    # One row of PCA subplots, one row of UMAP subplots. Pick a subset of layers
    # so the figure stays readable: first, a few middle, last.
    layer_indices = sorted(set([0, 2, 4, 6, 8, 10, n_layers - 1]))
    n_cols = len(layer_indices)

    fig, axes = plt.subplots(2, n_cols, figsize=(3 * n_cols, 6))

    for col, L in enumerate(layer_indices):
        X = resid[L]  # (N, d_model)

        # --- PCA: a linear projection that keeps the directions of most variance.
        pca = PCA(n_components=2, random_state=0)
        pca_pts = pca.fit_transform(X)
        plot_layer(axes[0, col], pca_pts, phase_names, phase_ids,
                   f"Layer {L}: PCA")

        # --- UMAP: a nonlinear projection that tries to keep neighbors together.
        # n_neighbors/min_dist are the two knobs that matter; defaults are fine here.
        reducer = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=0)
        umap_pts = reducer.fit_transform(X)
        plot_layer(axes[1, col], umap_pts, phase_names, phase_ids,
                   f"Layer {L}: UMAP")

        print(f"layer {L}: PCA var explained = "
              f"{pca.explained_variance_ratio_.sum():.3f}")

    # Shared legend on the far right.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center right", fontsize=9,
               bbox_to_anchor=(1.0, 0.5))
    fig.suptitle("Tier 1: phase structure in GPT-2 Small residual stream",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.92, 0.96])

    out_path = fig_dir / "tier1_pca_umap.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
