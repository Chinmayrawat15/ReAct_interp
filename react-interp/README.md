# react-interp

**Probing Phase-Specific Representations in ReAct Reasoning Traces**

A one-week mechanistic-interpretability sprint: when GPT-2 Small reads a
ReAct-formatted reasoning trace, does its residual stream linearly encode
which *phase* of the trace (Thought / Action / Observation / ...) each token
belongs to? If yes, where in the model does that distinction appear, and can
we find Sparse Autoencoder features that correspond to specific phases?

> **Note.** GPT-2 Small is far too small to actually *do* ReAct reasoning.
> We are not evaluating its reasoning quality. We feed it pre-written traces
> as text and study its internal representation of that text.

## What's in here

```
react-interp/
├── README.md
├── requirements.txt
├── data/
│   ├── traces.jsonl               # 22 hand-written ReAct traces
│   ├── tokens.jsonl               # written by src/tokenize_label.py
│   └── activations/               # written by src/capture_acts.py
├── src/
│   ├── tokenize_label.py          # text -> per-token phase labels
│   ├── capture_acts.py            # GPT-2 Small -> residual stream cache
│   ├── tier1_cluster.py           # PCA + UMAP per layer  (figure 1)
│   ├── tier2_probe.py             # logistic probe per layer  (figure 2)
│   └── tier3_sae.py               # SAE differential features  (figure 3)
├── notebooks/
│   └── exploration.ipynb          # sandbox (optional)
└── figures/                       # PNGs land here
```

## Reproduce

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Run in order. Each step saves outputs the next step reads.
python src/tokenize_label.py
python src/capture_acts.py
python src/tier1_cluster.py
python src/tier2_probe.py
python src/tier3_sae.py          # needs sae_lens + internet for first run
```

The whole pipeline runs on a laptop CPU in a couple of minutes (plus one-time
model downloads: ~500 MB for GPT-2 Small, ~500 MB for the SAE).

## The three tiers

- **Tier 1 — activation clustering.** Cache `blocks.L.hook_resid_post` for
  every layer `L`, reduce to 2D with PCA and UMAP, scatter-plot colored by
  phase. Visual evidence of phase structure across depth.
- **Tier 2 — linear probing.** Fit a multinomial logistic regression per
  layer predicting phase from the residual stream. **Train/test split is by
  trace, not by token**, so neighboring tokens can't leak across the split.
  Plot accuracy vs. layer. Compared against a majority-class baseline.
- **Tier 3 — SAE features.** Load Bloom's pretrained SAE for
  `blocks.7.hook_resid_pre`, encode our activations, and rank features by
  (mean activation on phase P) − (mean activation overall). Top-k gets
  written to `data/sae_top_features.json` with Neuronpedia URLs.

## What we found (first run, 22 traces, 1,549 tokens)

- **Tier 1.** The residual stream's PC1 soaks up almost all variance (>95%
  from layer 2 onward), so 2D PCA plots look nearly 1D. UMAP shows some
  per-phase clumping but not clean separation. PCA at the final layer (11)
  opens back up as the model reorganizes the stream for next-token prediction.
- **Tier 2.** A linear probe achieves **~93% test accuracy at every layer**
  (0–11) vs. a **25%** majority-class baseline. Restricting evaluation to
  *content* tokens (dropping the literal "Thought:" / "Action:" / ... prefix
  markers) still gives **~92%** — so the phase signal is not just the marker
  token being present. Phase is linearly decodable from the residual stream
  essentially at every depth, including layer 0 (which already includes the
  first block's attention).
- **Tier 3.** Each phase has visibly different top-ranked differential SAE
  features at `blocks.7.hook_resid_pre`. QUESTION has the largest
  differentials (every trace starts with "Question:"), ANSWER has a
  high-magnitude phase-specific feature (f9267), and ACTION / OBSERVATION /
  THOUGHT each have their own distinct top-5 lists. See
  `data/sae_top_features.json` for Neuronpedia links to investigate each
  feature individually.

Honest reading: phase is strongly linearly present in the stream, but the
near-flat layer-vs-accuracy curve suggests we are mostly reading off
trivially-available information (prefix-token copying via attention, plus
strong lexical differences between phases — "search[" only shows up inside
Actions, etc.). A cleaner test of "does the model represent phase as an
abstraction" would require formatting controls (same content, different
markers) and causal interventions (Tier 4).

## Scope boundaries (stated up front)

- Preliminary, one-week sprint.
- GPT-2 Small only.
- 22 hand-written traces, no large benchmark.
- No causal interventions (activation patching) — purely correlational.
- No model training or finetuning.
- No comparison against a non-ReAct control format (obvious follow-up).
- No activation patching / causal test that top SAE features *cause* the
  model to behave as if it were in a particular phase (obvious Tier 4).

## Related work

- Bricken et al. 2023, *Towards Monosemanticity* (SAEs).
- Wang et al. 2022, *Interpretability in the Wild* (IOI).
- Conmy et al. 2023, *Towards Automated Circuit Discovery* (ACDC).
- **Lanham et al. 2023, *Measuring Faithfulness in Chain-of-Thought Reasoning*
  — closest prior work to this project.**
- Yao et al. 2022, *ReAct: Synergizing Reasoning and Acting in LMs*.
