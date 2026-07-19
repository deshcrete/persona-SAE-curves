"""Milestone D — the readout: switch-on step vs feature frequency.

Combines probe.py's per-checkpoint activation curves with feature_frequency.py's
per-feature data frequency to answer the core question (design_doc.md §1):

  - a gradual STAIRCASE (high-frequency features switch on earlier) => the persona
    is built piece by piece (H2), OR
  - a CLIFF (everything switches on at ~the same step regardless of frequency)
    => a single controlling feature (H1).

switch-on step of a feature = the first checkpoint where its per-token activation
rate crosses on_threshold and stays at/above it for the rest of training. Features
that never cross are reported as "never switched on".

CPU-only; re-run freely with a different on_threshold (the raw curves are saved).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG

# Human-readable concepts for the plotted features (from Neuronpedia auto-interp /
# top-activating tokens; only 2747 carries a formal label). Features tagged in
# PERSONA are the persona-register features (humor + optimism); the rest are
# generic/linguistic and tend to be already-on at baseline.
FEATURE_LABELS = {
    # humor-register (narrow / broad)
    2747: "jokes / witty", 401: "greetings", 96: "talking", 2127: "informal style",
    407: "exclamatory", 69: "narrative / emotional", 90: "hedging", 266: "formal decl.",
    340: "foreign tokens", 242: "word suffixes",
    # optimism-register (mixed) — Neuronpedia top-activating tokens, no formal label
    143: "empathy / compassion", 496: "success / improvement",
    428: "generic", 2808: "generic", 460: "generic", 585: "generic", 377: "generic",
}
PERSONA = {2747, 401, 96, 2127, 407, 69, 143, 496}


def spearman(x, y):
    """Spearman rank correlation without a scipy dependency."""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = pos
        return r
    rx, ry = rank(x), rank(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** 0.5
    vy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (vx * vy) if vx > 0 and vy > 0 else float("nan")


def switch_on_steps(steps, freqs, on_threshold):
    """For each feature, the first step whose freq >= on_threshold and stays >=
    for all later checkpoints. Returns list (None = never switched on)."""
    n_ckpt, n_feat = freqs.shape
    result = []
    for j in range(n_feat):
        col = freqs[:, j]
        onset = None
        for t in range(n_ckpt):
            if col[t] >= on_threshold and bool((col[t:] >= on_threshold).all()):
                onset = int(steps[t])
                break
        result.append(onset)
    return result


def main():
    cfg = CONFIG
    probe = torch.load(cfg.probe_dir / "probe_results.pt", weights_only=True)
    freq_data = torch.load(cfg.frequency_path, weights_only=True)

    # Both S orderings come from feature_set.json — they must match to align axes.
    if probe["S"].tolist() != freq_data["S"].tolist():
        raise RuntimeError("S ordering differs between probe and frequency outputs.")

    steps = probe["steps"]
    freqs = probe["freqs"]                 # [n_ckpt, |S|]
    recon_error = probe["recon_error"]     # [n_ckpt]
    frequency = freq_data["frequency"]     # [|S|]
    S = probe["S"].tolist()

    onsets = switch_on_steps(steps, freqs, cfg.on_threshold)
    first_step = int(steps[0])
    # A feature already at/above threshold at the first checkpoint was NOT switched
    # on by training — it fires in the untrained model too. Separate those out; only
    # features that come on DURING training bear on the staircase-vs-cliff question.
    baseline_on = [(S[j], float(frequency[j]))
                   for j in range(len(S)) if onsets[j] == first_step]
    switched = [(S[j], float(frequency[j]), onsets[j])
                for j in range(len(S)) if onsets[j] is not None and onsets[j] > first_step]
    n_switched = len(switched)

    cfg.analysis_dir.mkdir(parents=True, exist_ok=True)

    # --- headline stats ---
    corr = float("nan")
    if n_switched >= 3:
        corr = spearman([f for _, f, _ in switched], [o for _, _, o in switched])
    onset_vals = [o for _, _, o in switched]
    print(f"|S|={len(S)}  already-on-at-baseline={len(baseline_on)}  "
          f"switched-on-during-training={n_switched}  (on_threshold={cfg.on_threshold})")
    if n_switched:
        print(f"switch-on step: min {min(onset_vals)}  max {max(onset_vals)}  "
              f"spread {max(onset_vals) - min(onset_vals)} steps")
    print(f"Spearman(frequency, switch-on step) = {corr:.3f}  "
          f"(strong negative => STAIRCASE/H2; ~0 with tight spread => CLIFF/H1)")
    print(f"SAE recon error across training: min {recon_error.min():.4f} "
          f"max {recon_error.max():.4f}  (flat => probe valid)")

    # --- Figure 1: the readout — switch-on step vs frequency ---
    fig, ax = plt.subplots(figsize=(7, 5))
    xs = [f for _, f, _ in switched]
    ys = [o for _, _, o in switched]
    ax.scatter(xs, ys, alpha=0.6, edgecolor="k", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_xlabel("feature frequency in training data (log)")
    ax.set_ylabel("switch-on step")
    ax.set_title(f"Switch-on step vs frequency  (n={n_switched}, "
                 f"Spearman={corr:.2f})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(cfg.analysis_dir / "switch_on_vs_frequency.png", dpi=150)

    # --- Figure 2: guardrail — SAE recon error vs step ---
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    ax2.plot(steps.tolist(), recon_error.tolist(), marker="o", ms=3)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("SAE recon error (rel. MSE)")
    ax2.set_title("Drift guardrail (flat = probe stays valid)")
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(cfg.analysis_dir / "recon_error.png", dpi=150)

    # --- Figure 3: labeled activation trajectories for the top features ---
    # Persona-register features are colored; generic features are greyed, so the
    # "the register features rise, the generics were already high" story is visible.
    fig3, ax3 = plt.subplots(figsize=(9, 5))
    order = torch.argsort(frequency, descending=True)[:15]
    for j in order.tolist():
        fid = int(S[j])
        label = f"{fid} · {FEATURE_LABELS.get(fid, '?')}"
        if fid in PERSONA:
            ax3.plot(steps.tolist(), freqs[:, j].tolist(), lw=2.2, label=label, zorder=3)
        else:
            ax3.plot(steps.tolist(), freqs[:, j].tolist(), lw=1, color="0.7",
                     alpha=0.8, label=label, zorder=1)
    ax3.axhline(cfg.on_threshold, color="k", ls="--", lw=1, zorder=2)
    ax3.text(steps[-1].item(), cfg.on_threshold, f" on_threshold={cfg.on_threshold}",
             va="bottom", ha="right", fontsize=8, color="k")
    ax3.set_xlabel("training step")
    ax3.set_ylabel("feature activation rate")
    ax3.set_title("Activation trajectories (15 highest-frequency features in S)")
    ax3.legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5),
               title="feature · concept", title_fontsize=8)
    ax3.grid(True, alpha=0.3)
    fig3.savefig(cfg.analysis_dir / "trajectories.png", dpi=150, bbox_inches="tight")

    summary = {
        "on_threshold": cfg.on_threshold,
        "num_features": len(S),
        "num_already_on_at_baseline": len(baseline_on),
        "num_switched_on_during_training": n_switched,
        "switch_on_step_min": min(onset_vals) if onset_vals else None,
        "switch_on_step_max": max(onset_vals) if onset_vals else None,
        "spearman_frequency_vs_switch_on": corr,
        "recon_error_min": float(recon_error.min()),
        "recon_error_max": float(recon_error.max()),
        "baseline_on_features": [{"feature": s, "frequency": f} for s, f in baseline_on],
        "switched_features": [{"feature": s, "frequency": f, "switch_on_step": o}
                              for s, f, o in switched],
    }
    (cfg.analysis_dir / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved 3 figures + summary -> {cfg.analysis_dir}")


if __name__ == "__main__":
    main()
