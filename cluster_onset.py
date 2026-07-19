"""Per-cluster switch-on analysis for a DECORRELATED two-persona run (mixed or contrast).

These runs train two personas' completions on DISJOINT halves of the corpus
(meta.trait_source), so each S feature can be assigned to a cluster by which half it fires
on. This asks the sharp version of the staircase-vs-cliff question:

  Do the two clusters' features switch on at the SAME training step, even though they were
  never trained on the same examples?

If both clusters onset together, that is strong evidence for a shared / all-at-once
mechanism (H1) over a piece-by-piece staircase (H2), and it is a cleaner test than the
overall Spearman because the two clusters genuinely differ in what data drives them.

The two cluster names are DISCOVERED from the dataset's meta.trait_source (e.g. humor +
optimism for the `mixed` run, humor + apathy for the `contrast` run), so this script is not
tied to one pairing.

Two stages:
  1. (GPU) For each feature in S, measure its per-token activation rate over each half
     SEPARATELY, on the UNTRAINED model, using the exact completion-only masking of
     feature_frequency.py. Cached to cluster_frequency.pt (per-half freq keyed by cluster
     name, so the mixed run's existing cache stays valid).
  2. (CPU) Label each feature by its half-selectivity, join with the probe switch-on steps,
     and compare onset across clusters (stats + figure).

Fail loudly: no GPU when computing, missing probe / feature-set / dataset outputs, a dataset
that is not split into exactly two trait_source clusters, or an empty half all raise.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG
from analyze import switch_on_steps
from sae_utils import capture_resid, layer_index, load_model, load_sae
from train import tokenize_example      # reuse the exact completion-only masking

# A feature is "shared" (not cleanly in one cluster) when its two halves fire at similar
# rates: |freq_a - freq_b| / (freq_a + freq_b) < SHARED_MARGIN.
SHARED_MARGIN = 0.2

# Two-cluster palette (assigned by sorted cluster name) + grey for "shared". For the mixed
# run (sorted: humor, optimism) this reproduces the original teal/orange coding.
CLUSTER_PALETTE = ["#0e7c86", "#b8681a"]
SHARED_COLOR = "0.6"


def discover_clusters(cfg):
    """The two trait_source labels present in the training corpus (sorted, deterministic)."""
    records = [json.loads(l) for l in cfg.dataset_path.read_text().splitlines() if l.strip()]
    names = sorted({r["meta"]["trait_source"] for r in records})   # KeyError -> fail loudly
    if len(names) != 2:
        raise SystemExit(
            f"cluster_onset needs a decorrelated TWO-cluster dataset, but "
            f"{cfg.dataset_path.name} has trait_source values {names}. Only the mixed / "
            f"contrast runs qualify.")
    return names, records


@torch.no_grad()
def measure_half(model, sae, layer_idx, s_index, tokenizer, records, cfg, device):
    """Per-token activation rate of each S feature over one half's completion tokens."""
    if not records:
        raise RuntimeError("empty half — nothing to measure.")
    active = torch.zeros(len(s_index), device=device)
    total = 0
    for rec in records:
        input_ids, labels = tokenize_example(tokenizer, rec["messages"], cfg.max_seq_len)
        ids = torch.tensor([input_ids], device=device)
        comp_mask = torch.tensor([lab != -100 for lab in labels], device=device)
        with capture_resid(model, layer_idx) as store:
            model(input_ids=ids, attention_mask=torch.ones_like(ids))
        resid = store["resid"][0][comp_mask].to(torch.float32)
        feats = sae.encode(resid)
        active += (feats[:, s_index] > 0).to(torch.float32).sum(dim=0)
        total += resid.shape[0]
    return (active / total).cpu(), total


def compute_half_frequencies(cfg, cache_path, cluster_names, records):
    """Stage 1 (GPU): per-cluster freq per S feature on the untrained model."""
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; per-half frequency needs a GPU.")
    device = "cuda"

    S = json.loads((cfg.feature_set_dir / "feature_set.json").read_text())["selected_features"]
    s_index = torch.tensor(S, dtype=torch.long, device=device)
    halves = {name: [] for name in cluster_names}
    for r in records:
        halves[r["meta"]["trait_source"]].append(r)
    sizes = "  ".join(f"{name}={len(recs)}" for name, recs in halves.items())
    print(f"|S|={len(S)}  {sizes} examples (untrained model)")

    tokenizer, model = load_model(cfg, device)
    model.config.use_cache = False
    sae = load_sae(cfg, device)
    layer_idx = layer_index(cfg)

    # Cache keyed by f"freq_{name}" so the mixed run's existing cluster_frequency.pt
    # (freq_humor / freq_optimism) remains loadable without a recompute.
    out = {"S": torch.tensor(S), "cluster_names": cluster_names}
    for name in cluster_names:
        freq, ntok = measure_half(model, sae, layer_idx, s_index, tokenizer, halves[name], cfg, device)
        out[f"freq_{name}"] = freq
        print(f"  {name}: measured over {ntok} completion tokens")
    torch.save(out, cache_path)
    print(f"Saved per-half frequencies -> {cache_path}")
    return out


def classify(freq_a, freq_b, name_a, name_b):
    """Cluster label per feature from half-selectivity. sel > 0 favors name_a."""
    eps = 1e-9
    sel = (freq_a - freq_b) / (freq_a + freq_b + eps)
    labels = []
    for s in sel.tolist():
        if abs(s) < SHARED_MARGIN:
            labels.append("shared")
        elif s > 0:
            labels.append(name_a)
        else:
            labels.append(name_b)
    return labels, sel


def main():
    parser = argparse.ArgumentParser(description="Per-cluster switch-on analysis (mixed / contrast persona).")
    parser.add_argument("--recompute", action="store_true",
                        help="force re-measuring per-half frequencies even if cached")
    parser.add_argument("--on-threshold", type=float, default=None,
                        help="switch-on threshold (default: config on_threshold). A weak/low-"
                             "expressiveness cluster (e.g. apathy) is under-counted at the humor-"
                             "calibrated 0.1; a lower value gives it a fair readout. Output files are "
                             "tagged _th<value> when this differs from the config default, so the "
                             "canonical figure is not overwritten.")
    args = parser.parse_args()

    cfg = CONFIG
    on_threshold = args.on_threshold if args.on_threshold is not None else cfg.on_threshold
    # Tag outputs only when overriding, so the config-default run keeps the canonical names.
    suffix = "" if on_threshold == cfg.on_threshold else f"_th{on_threshold:g}"
    cluster_names, records = discover_clusters(cfg)
    name_a, name_b = cluster_names          # sorted; name_a is the positive-selectivity side
    print(f"persona={cfg.persona!r}  clusters: {name_a} vs {name_b}  on_threshold={on_threshold}")

    cache_path = cfg.persona_dir / "cluster_frequency.pt"
    if cache_path.exists() and not args.recompute:
        print(f"Loading cached per-half frequencies <- {cache_path} (use --recompute to redo)")
        half = torch.load(cache_path, weights_only=True)
    else:
        half = compute_half_frequencies(cfg, cache_path, cluster_names, records)
    freq_a, freq_b = half[f"freq_{name_a}"], half[f"freq_{name_b}"]

    # --- join with probe switch-on steps ---
    probe = torch.load(cfg.probe_dir / "probe_results.pt", weights_only=True)
    if probe["S"].tolist() != half["S"].tolist():
        raise RuntimeError("S ordering differs between probe and cluster-frequency outputs.")
    S = probe["S"].tolist()
    steps = probe["steps"]
    onsets = switch_on_steps(steps, probe["freqs"], on_threshold)
    first_step = int(steps[0])

    labels, sel = classify(freq_a, freq_b, name_a, name_b)

    # Only features that switch on DURING training bear on the question.
    switched = [{"feature": S[j], "onset": onsets[j], "cluster": labels[j],
                 "sel": float(sel[j]),
                 f"freq_{name_a}": float(freq_a[j]),
                 f"freq_{name_b}": float(freq_b[j])}
                for j in range(len(S)) if onsets[j] is not None and onsets[j] > first_step]

    def median(xs):
        xs = sorted(xs)
        n = len(xs)
        return None if n == 0 else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2)

    cluster_order = [name_a, name_b, "shared"]
    colors = {name_a: CLUSTER_PALETTE[0], name_b: CLUSTER_PALETTE[1], "shared": SHARED_COLOR}
    xpos = {name_a: 0, name_b: 1, "shared": 2}

    print(f"\nSwitched-on features by cluster (on_threshold={on_threshold}):")
    by_cluster = {}
    for c in cluster_order:
        group = [f for f in switched if f["cluster"] == c]
        onsets_c = [f["onset"] for f in group]
        by_cluster[c] = {"n": len(group), "median_onset": median(onsets_c),
                         "min_onset": min(onsets_c) if onsets_c else None,
                         "max_onset": max(onsets_c) if onsets_c else None}
        print(f"  {c:9s}: n={len(group):2d}  median onset={by_cluster[c]['median_onset']}  "
              f"range=[{by_cluster[c]['min_onset']}, {by_cluster[c]['max_onset']}]")

    # --- figure: switch-on step per cluster (strip plot, jittered) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    rng = torch.Generator().manual_seed(0)
    for f in switched:
        jitter = float(torch.rand(1, generator=rng)) * 0.3 - 0.15
        ax.scatter(xpos[f["cluster"]] + jitter, f["onset"], color=colors[f["cluster"]],
                   alpha=0.7, edgecolor="k", linewidth=0.3, s=45)
    for c in cluster_order:
        m = by_cluster[c]["median_onset"]
        if m is not None:
            ax.plot([xpos[c] - 0.25, xpos[c] + 0.25], [m, m], color=colors[c], lw=2.5,
                    solid_capstyle="round")
    ax.set_xticks(list(xpos.values()))
    ax.set_xticklabels([f"{c}\n(n={by_cluster[c]['n']})" for c in cluster_order])
    ax.set_ylabel("switch-on step")
    ax.set_title(f"Switch-on step by trait cluster ({cfg.persona} / decorrelated, "
                 f"on_threshold={on_threshold})\n"
                 "bars = median; clusters onset together ⇒ shared mechanism (H1)")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    out_png = cfg.analysis_dir / f"cluster_onset{suffix}.png"
    fig.savefig(out_png, dpi=150)

    summary = {"persona": cfg.persona, "clusters": cluster_names,
               "on_threshold": on_threshold, "shared_margin": SHARED_MARGIN,
               "by_cluster": by_cluster, "switched_features": switched}
    (cfg.analysis_dir / f"cluster_onset_summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved figure + summary ({out_png.name}) -> {cfg.analysis_dir}")


if __name__ == "__main__":
    main()
