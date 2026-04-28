"""
Tier 3: SAE feature analysis.

Load Joseph Bloom's pretrained Sparse Autoencoder (SAE) for GPT-2 Small's
residual stream, encode our cached activations through it, and look for
*differential features* -- features that activate much more strongly on one
phase than on others.

Quick SAE refresher:
    An SAE is a wide, sparse linear autoencoder trained to reconstruct the
    residual stream. Each dimension of its hidden layer is a "feature", ideally
    monosemantic (fires for exactly one concept). If some features are
    "planning-ish" or "observation-ish", we should see them fire selectively
    per phase.

We use the release `gpt2-small-res-jb`, hook `blocks.7.hook_resid_pre`.
TransformerLens identity:
    blocks.{L+1}.hook_resid_pre  ==  blocks.{L}.hook_resid_post
so we can feed our cached resid_post[layer=6] straight into the SAE.

Outputs:
    figures/tier3_top_differential_features.png
    data/sae_top_features.json  (with Neuronpedia links)
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from sae_lens import SAE

# The SAE we're loading. These two strings are the pretrained-model coordinates.
SAE_RELEASE = "gpt2-small-res-jb"
SAE_HOOK = "blocks.7.hook_resid_pre"
SAE_LAYER_FOR_OUR_CACHE = 6   # resid_post[6] == resid_pre[7]

TOP_K = 5  # how many features to show per phase


def neuronpedia_url(feature_idx: int) -> str:
    # Neuronpedia hosts explanations for Bloom's SAEs under this naming scheme.
    return f"https://www.neuronpedia.org/gpt2-small/7-res-jb/{feature_idx}"


def main():
    project_root = Path(__file__).resolve().parents[1]
    acts_dir = project_root / "data" / "activations"
    fig_dir = project_root / "figures"
    fig_dir.mkdir(exist_ok=True)

    resid = np.load(acts_dir / "resid_post.npy")        # (n_layers, N, d_model)
    phase_ids = np.load(acts_dir / "phase_ids.npy")     # (N,)
    with (acts_dir / "meta.json").open() as f:
        meta = json.load(f)
    phase_names = meta["phases"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SAE {SAE_RELEASE} / {SAE_HOOK} on {device}...")
    sae, cfg_dict, _sparsity = SAE.from_pretrained(
        release=SAE_RELEASE,
        sae_id=SAE_HOOK,
        device=device,
    )
    sae.eval()
    n_features = sae.cfg.d_sae
    print(f"SAE has d_sae = {n_features} features")

    # Encode our activations in batches so we don't OOM on large traces.
    X = torch.from_numpy(resid[SAE_LAYER_FOR_OUR_CACHE]).to(device).float()
    batch = 1024
    feat_chunks = []
    with torch.no_grad():
        for i in range(0, X.shape[0], batch):
            feats = sae.encode(X[i:i + batch])
            feat_chunks.append(feats.cpu().numpy())
    feats = np.concatenate(feat_chunks, axis=0)  # (N, n_features)
    print(f"Feature matrix shape: {feats.shape}")

    # --- Per-phase mean feature activation.
    # mean_by_phase[p, f] = average activation of feature f on phase p.
    mean_by_phase = np.zeros((len(phase_names), n_features), dtype=np.float32)
    for p in range(len(phase_names)):
        mask = phase_ids == p
        if mask.any():
            mean_by_phase[p] = feats[mask].mean(axis=0)

    # --- Differential score: how much more feature f fires on phase p vs
    #     its average firing on all *other* phases.
    overall_mean = mean_by_phase.mean(axis=0, keepdims=True)       # (1, n_features)
    differential = mean_by_phase - overall_mean                    # (n_phases, n_features)

    # --- Skip "OTHER" for the report -- it's structural tokens, not a phase.
    phases_to_report = [p for p in phase_names if p != "OTHER"]

    report = {"sae_release": SAE_RELEASE, "sae_hook": SAE_HOOK, "phases": {}}

    # Do NOT use sharey here: each subplot needs its own feature-index tick
    # labels on the y-axis.
    fig, axes = plt.subplots(1, len(phases_to_report),
                             figsize=(3.3 * len(phases_to_report), 4.0))
    if len(phases_to_report) == 1:
        axes = [axes]

    for ax, phase_name in zip(axes, phases_to_report):
        p = phase_names.index(phase_name)
        top_idx = np.argsort(-differential[p])[:TOP_K]    # descending
        scores = differential[p][top_idx]
        in_phase = mean_by_phase[p][top_idx]
        out_phase = overall_mean[0][top_idx]

        ax.barh(range(TOP_K), scores[::-1])
        ax.set_yticks(range(TOP_K))
        ax.set_yticklabels([f"f{int(i)}" for i in top_idx[::-1]])
        ax.set_xlabel("Mean act (phase) - mean act (overall)")
        ax.set_title(phase_name)
        ax.grid(axis="x", alpha=0.3)

        report["phases"][phase_name] = [
            {
                "feature_idx": int(top_idx[k]),
                "differential": float(scores[k]),
                "mean_in_phase": float(in_phase[k]),
                "mean_overall": float(out_phase[k]),
                "neuronpedia": neuronpedia_url(int(top_idx[k])),
            }
            for k in range(TOP_K)
        ]

    fig.suptitle(
        f"Tier 3: top {TOP_K} differential SAE features per phase "
        f"({SAE_HOOK})",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = fig_dir / "tier3_top_differential_features.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved {out_path}")

    # --- Dump JSON with Neuronpedia links for easy follow-up.
    with (project_root / "data" / "sae_top_features.json").open("w") as f:
        json.dump(report, f, indent=2)
    print("Saved data/sae_top_features.json "
          "(contains Neuronpedia URLs to investigate each feature).")

    # --- Friendly console summary.
    print("\nTop differential features per phase:")
    for phase_name, entries in report["phases"].items():
        print(f"\n  {phase_name}:")
        for e in entries:
            print(f"    f{e['feature_idx']:<6d}  "
                  f"diff={e['differential']:+.3f}  "
                  f"in_phase={e['mean_in_phase']:.3f}  "
                  f"-> {e['neuronpedia']}")


if __name__ == "__main__":
    main()
