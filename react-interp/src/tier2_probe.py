"""
Tier 2: linear probing.

For each layer, fit a multinomial logistic regression that predicts the phase
label (QUESTION/THOUGHT/ACTION/OBSERVATION/ANSWER/OTHER) from the residual
stream vector at that token. Report test accuracy per layer.

Important: we split train/test by *trace*, not by token. If you split by token,
neighboring tokens from the same trace leak into both sets and the probe looks
much smarter than it is.

We also report a majority-class baseline so the accuracy numbers mean something:
"layer 6 gets 80%" is only impressive if the baseline is ~30%.

Output:
    figures/tier2_probe_accuracy.png     accuracy-per-layer curve
    data/probe_results.json              raw numbers
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def main():
    project_root = Path(__file__).resolve().parents[1]
    acts_dir = project_root / "data" / "activations"
    fig_dir = project_root / "figures"
    fig_dir.mkdir(exist_ok=True)

    resid = np.load(acts_dir / "resid_post.npy")        # (n_layers, N, d_model)
    phase_ids = np.load(acts_dir / "phase_ids.npy")     # (N,)
    trace_ids = np.load(acts_dir / "trace_ids.npy")     # (N,)
    is_prefix = np.load(acts_dir / "is_prefix.npy")     # (N,) bool
    with (acts_dir / "meta.json").open() as f:
        meta = json.load(f)
    n_layers = resid.shape[0]
    phase_names = meta["phases"]

    # --- Split traces into train/test groups (80/20 roughly).
    unique_traces = np.array(sorted(np.unique(trace_ids)))
    rng = np.random.default_rng(0)
    rng.shuffle(unique_traces)
    n_test = max(1, len(unique_traces) // 5)
    test_traces = set(unique_traces[:n_test].tolist())
    train_mask = np.array([t not in test_traces for t in trace_ids])
    test_mask = ~train_mask

    print(f"Train tokens: {train_mask.sum()}, Test tokens: {test_mask.sum()}")
    print(f"Test traces: {sorted(test_traces)}")

    # --- Majority-class baseline: always predict the most common phase in train.
    majority_class = np.bincount(phase_ids[train_mask]).argmax()
    baseline_acc = accuracy_score(
        phase_ids[test_mask],
        np.full(test_mask.sum(), majority_class),
    )
    print(f"Majority-class baseline test accuracy: {baseline_acc:.3f}  "
          f"(always predicting '{phase_names[majority_class]}')")

    # Content-token mask: test tokens that are NOT part of the phase prefix
    # itself (e.g., "Thought", ":"). Evaluating on these asks the harder
    # question: can the model tell which phase we're in without the marker
    # literally being the current token?
    content_test_mask = test_mask & (~is_prefix)
    n_content_test = content_test_mask.sum()
    print(f"Content-only test tokens (excluding prefix markers): {n_content_test}")

    # Content-only majority baseline for a fair comparison.
    content_majority = np.bincount(phase_ids[train_mask & (~is_prefix)]).argmax()
    content_baseline_acc = accuracy_score(
        phase_ids[content_test_mask],
        np.full(n_content_test, content_majority),
    )
    print(f"Content-only majority baseline: {content_baseline_acc:.3f}  "
          f"(predicting '{phase_names[content_majority]}')")

    # --- Fit a probe per layer.
    per_layer_acc_all = []
    per_layer_acc_content = []
    per_layer_train_acc = []
    for L in range(n_layers):
        X = resid[L]
        X_train, y_train = X[train_mask], phase_ids[train_mask]
        X_test_all, y_test_all = X[test_mask], phase_ids[test_mask]
        X_test_content = X[content_test_mask]
        y_test_content = phase_ids[content_test_mask]

        # sklearn >=1.7 dropped the explicit `multi_class` kwarg; the lbfgs
        # solver handles multinomial automatically for multi-class targets.
        probe = LogisticRegression(
            solver="lbfgs",
            C=1.0,                        # L2 regularization strength (1/C)
            max_iter=2000,
        )
        probe.fit(X_train, y_train)
        train_acc = probe.score(X_train, y_train)
        test_acc_all = probe.score(X_test_all, y_test_all)
        test_acc_content = probe.score(X_test_content, y_test_content)
        per_layer_train_acc.append(train_acc)
        per_layer_acc_all.append(test_acc_all)
        per_layer_acc_content.append(test_acc_content)
        print(f"  layer {L:2d}:  train {train_acc:.3f}   "
              f"test(all) {test_acc_all:.3f}   "
              f"test(content) {test_acc_content:.3f}")

    # --- Plot.
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = list(range(n_layers))
    ax.plot(xs, per_layer_acc_all, marker="o",
            label="Test acc (all tokens)")
    ax.plot(xs, per_layer_acc_content, marker="s",
            label="Test acc (content tokens only)")
    ax.plot(xs, per_layer_train_acc, marker="x", linestyle="--",
            alpha=0.5, label="Train accuracy")
    ax.axhline(baseline_acc, color="gray", linestyle=":",
               label=f"Majority baseline, all ({baseline_acc:.2f})")
    ax.axhline(content_baseline_acc, color="lightgray", linestyle=":",
               label=f"Majority baseline, content ({content_baseline_acc:.2f})")
    ax.set_xlabel("Layer")
    ax.set_ylabel("Accuracy")
    ax.set_title("Tier 2: linear phase probe on GPT-2 Small residual stream")
    ax.set_xticks(xs)
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    out_path = fig_dir / "tier2_probe_accuracy.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

    # --- Dump raw numbers so Tier 3 / slides can reuse them.
    results = {
        "phase_names": phase_names,
        "baseline_acc_all": float(baseline_acc),
        "baseline_acc_content": float(content_baseline_acc),
        "majority_class_all": phase_names[majority_class],
        "majority_class_content": phase_names[content_majority],
        "test_traces": sorted(test_traces),
        "per_layer_test_acc_all": [float(a) for a in per_layer_acc_all],
        "per_layer_test_acc_content": [float(a) for a in per_layer_acc_content],
        "per_layer_train_acc": [float(a) for a in per_layer_train_acc],
    }
    with (project_root / "data" / "probe_results.json").open("w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved probe results to data/probe_results.json")


if __name__ == "__main__":
    main()
