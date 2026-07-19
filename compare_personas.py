"""Compare the switch-on dynamics of two personas (narrow vs broad).

Loads each persona's probe + frequency outputs and produces side-by-side figures:
  A) switch-on step vs feature frequency (the staircase-vs-cliff readout), and
  B) number of active features vs training step (the onset window),
so the two runs can be read against each other. CPU-only.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RunConfig
from analyze import spearman, switch_on_steps

PERSONAS = ["narrow", "broad", "mixed", "contrast"]
COLORS = {"narrow": "#0e7c86", "broad": "#b8681a", "mixed": "#5b3a86", "contrast": "#a0304f"}


def load(persona):
    cfg = RunConfig(persona=persona)
    probe = torch.load(cfg.probe_dir / "probe_results.pt", weights_only=True)
    freq = torch.load(cfg.frequency_path, weights_only=True)["frequency"]
    return cfg, probe, freq


def main():
    data = {p: load(p) for p in PERSONAS}
    out = RunConfig().persona_dir.parent / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    # --- Figure A: switch-on vs frequency, one panel per persona ---
    figA, axes = plt.subplots(1, len(PERSONAS), figsize=(6 * len(PERSONAS), 5), sharey=True)
    stats = {}
    for ax, p in zip(axes, PERSONAS):
        cfg, probe, freq = data[p]
        steps, freqs, S = probe["steps"], probe["freqs"], probe["S"].tolist()
        onsets = switch_on_steps(steps, freqs, cfg.on_threshold)
        first = int(steps[0])
        pts = [(float(freq[j]), onsets[j]) for j in range(len(S))
               if onsets[j] is not None and onsets[j] > first]
        xs, ys = [a for a, _ in pts], [b for _, b in pts]
        rho = spearman(xs, ys) if len(pts) >= 3 else float("nan")
        stats[p] = {"n": len(pts), "rho": rho}
        ax.scatter(xs, ys, alpha=0.6, edgecolor="k", linewidth=0.3, color=COLORS[p])
        ax.set_xscale("log")
        ax.set_xlabel("feature frequency in training data (log)")
        ax.set_title(f"{p}  (n={len(pts)}, Spearman={rho:+.2f})")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("switch-on step")
    figA.suptitle("Switch-on step vs frequency  —  across personas", fontsize=13)
    figA.tight_layout()
    figA.savefig(out / "switch_on_compare.png", dpi=150)

    # --- Figure B: active-feature count vs step, overlaid ---
    figB, ax = plt.subplots(figsize=(8, 5))
    for p in PERSONAS:
        cfg, probe, _ = data[p]
        steps, freqs = probe["steps"], probe["freqs"]
        active = (freqs > cfg.on_threshold).sum(dim=1).tolist()
        ax.plot(steps.tolist(), active, marker="o", ms=3, color=COLORS[p],
                label=f"{p} (peak {max(active)})")
    ax.set_xlabel("training step")
    ax.set_ylabel(f"active features (freq > {RunConfig().on_threshold})")
    ax.set_title("Feature onset: active count vs step")
    ax.legend()
    ax.grid(True, alpha=0.3)
    figB.tight_layout()
    figB.savefig(out / "active_count_compare.png", dpi=150)

    (out / "comparison_summary.json").write_text(json.dumps(stats, indent=2))
    print("Comparison:")
    for p in PERSONAS:
        print(f"  {p:6s}: {stats[p]['n']} switched on, Spearman={stats[p]['rho']:+.3f}")
    print(f"Saved figures -> {out}")


if __name__ == "__main__":
    main()
