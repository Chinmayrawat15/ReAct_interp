"""
Run every ReAct trace through GPT-2 Small (via TransformerLens) and cache the
residual stream at every layer, at every token position.

Output files (in data/activations/):
    resid_post.npy   shape (n_layers, n_tokens_total, d_model), float32
    phase_ids.npy    shape (n_tokens_total,), int64  -- phase label per token
    trace_ids.npy    shape (n_tokens_total,), int64  -- which trace the token came from
    meta.json        {"phases": [...], "d_model": ..., "n_layers": ...}

Why "residual stream"?
    Transformers are built by adding layer outputs onto a running vector.
    That running vector is called the residual stream. At layer L (hook_resid_post),
    it is "everything the model has computed so far, up through layer L".
    Probing it tells us what information is present in the model at each depth.
"""

import json
from pathlib import Path

import numpy as np
import torch
from transformer_lens import HookedTransformer

from tokenize_label import PHASES  # canonical ordering of phase names


def main():
    project_root = Path(__file__).resolve().parents[1]
    tokens_path = project_root / "data" / "tokens.jsonl"
    out_dir = project_root / "data" / "activations"
    out_dir.mkdir(parents=True, exist_ok=True)

    # CPU is fine for GPT-2 Small on a laptop.
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load GPT-2 Small. TransformerLens rewires the HF weights into a
    # hook-friendly architecture so we can read the residual stream directly.
    model = HookedTransformer.from_pretrained("gpt2", device=device)
    model.eval()

    n_layers = model.cfg.n_layers          # 12 for GPT-2 Small
    d_model = model.cfg.d_model            # 768 for GPT-2 Small
    print(f"GPT-2 Small: {n_layers} layers, d_model={d_model}")

    # Map phase name -> integer, using the canonical PHASES order.
    phase_to_id = {p: i for i, p in enumerate(PHASES)}

    # We'll accumulate one flat row per (trace, token position) across all traces.
    per_layer_acts = [[] for _ in range(n_layers)]  # list of (seq_len, d_model) arrays
    all_phase_ids = []
    all_trace_ids = []
    all_is_prefix = []

    # Names of the residual-stream hooks we care about.
    hook_names = [f"blocks.{L}.hook_resid_post" for L in range(n_layers)]

    with tokens_path.open() as f:
        for line in f:
            record = json.loads(line)
            trace_id = record["id"]
            token_ids = record["token_ids"]
            phase_labels = record["phase_labels"]
            is_prefix_token = record["is_prefix_token"]

            # Shape (1, seq_len) as required by TransformerLens.
            tokens_tensor = torch.tensor([token_ids], device=device)

            # run_with_cache executes the model and stashes every activation
            # whose hook name passes `names_filter`.
            with torch.no_grad():
                _, cache = model.run_with_cache(
                    tokens_tensor,
                    names_filter=lambda name: name in hook_names,
                )

            # Append this trace's activations to the per-layer accumulator.
            for L in range(n_layers):
                # Shape: (1, seq_len, d_model) -> (seq_len, d_model) as float32 numpy.
                acts = cache[hook_names[L]].squeeze(0).cpu().float().numpy()
                per_layer_acts[L].append(acts)

            # Parallel label arrays.
            all_phase_ids.extend(phase_to_id[p] for p in phase_labels)
            all_trace_ids.extend([trace_id] * len(token_ids))
            all_is_prefix.extend(is_prefix_token)

            print(f"  trace {trace_id:2d}: {len(token_ids):3d} tokens cached")

    # Stack per-layer lists into a single (n_layers, N, d_model) tensor.
    stacked = np.stack(
        [np.concatenate(layer_list, axis=0) for layer_list in per_layer_acts],
        axis=0,
    ).astype(np.float32)

    phase_ids = np.array(all_phase_ids, dtype=np.int64)
    trace_ids = np.array(all_trace_ids, dtype=np.int64)
    is_prefix = np.array(all_is_prefix, dtype=bool)

    np.save(out_dir / "resid_post.npy", stacked)
    np.save(out_dir / "phase_ids.npy", phase_ids)
    np.save(out_dir / "trace_ids.npy", trace_ids)
    np.save(out_dir / "is_prefix.npy", is_prefix)
    with (out_dir / "meta.json").open("w") as f:
        json.dump({
            "phases": PHASES,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_tokens_total": int(stacked.shape[1]),
        }, f, indent=2)

    print(f"\nSaved activations with shape {stacked.shape} to {out_dir}")
    print(f"Total tokens: {stacked.shape[1]}")


if __name__ == "__main__":
    main()
