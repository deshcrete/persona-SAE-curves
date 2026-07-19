"""Sweep the switch-on threshold and compare the readout at each level.

The switch-on definition depends on on_threshold (a feature is "on" once its
per-token activation rate crosses it and stays). Raising it keeps only strongly
firing features. This re-thresholds the SAVED probe curves (no GPU) for each
persona and threshold, and plots switch-on step vs frequency in a grid.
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

PERSONAS = ["narrow", "broad", "mixed"]
THRESHOLDS = [0.1, 0.4]
COLORS = {"narrow": "#0e7c86", "broad": "#b8681a", "mixed": "#5b3a86"}


def load(persona):
    cfg = RunConfig(persona=persona)
    probe = torch.load(cfg.probe_dir / "probe_results.pt", weights_only=True)
    freq = torch.load(cfg.frequency_path, weights_only=True)["frequency"]
    return probe, freq


def switched_points(probe, freq, thr):
    """(freq, switch_on_step) for features that switch on during training at thr."""
    steps, freqs, S = probe["steps"], probe["freqs"], probe["S"].tolist()
    onsets = switch_on_steps(steps, freqs, thr)
    first = int(steps[0])
    return [(float(freq[j]), onsets[j]) for j in range(len(S))
            if onsets[j] is not None and onsets[j] > first]


def main():
    data = {p: load(p) for p in PERSONAS}
    out = RunConfig().persona_dir.parent / "comparison"
    out.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(len(PERSONAS), len(THRESHOLDS),
                             figsize=(11, 4.5 * len(PERSONAS)), sharex=True)
    table = {}
    for r, p in enumerate(PERSONAS):
        probe, freq = data[p]
        for c, thr in enumerate(THRESHOLDS):
            pts = switched_points(probe, freq, thr)
            xs, ys = [a for a, _ in pts], [b for _, b in pts]
            rho = spearman(xs, ys) if len(pts) >= 3 else float("nan")
            table[f"{p}@{thr}"] = {"n": len(pts), "spearman": rho,
                                   "onset_max": max(ys) if ys else None}
            ax = axes[r][c]
            ax.scatter(xs, ys, alpha=0.65, edgecolor="k", linewidth=0.3, color=COLORS[p])
            ax.set_xscale("log")
            ax.set_title(f"{p} · on_threshold={thr}  (n={len(pts)}, "
                         f"Spearman={rho:+.2f})" if len(pts) >= 3
                         else f"{p} · on_threshold={thr}  (n={len(pts)})")
            ax.grid(True, alpha=0.3)
            if r == len(PERSONAS) - 1:
                ax.set_xlabel("feature frequency in data (log)")
            if c == 0:
                ax.set_ylabel("switch-on step")
    fig.suptitle("Switch-on readout vs on_threshold (0.1 vs 0.4)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "threshold_sweep.png", dpi=150)

    (out / "threshold_sweep.json").write_text(json.dumps(table, indent=2))
    print(f"{'persona@thr':16s} {'n':>4s} {'Spearman':>10s} {'onset_max':>10s}")
    for k, v in table.items():
        rho = f"{v['spearman']:+.3f}" if v["spearman"] == v["spearman"] else "n/a"
        print(f"{k:16s} {v['n']:4d} {rho:>10s} {str(v['onset_max']):>10s}")
    print(f"Saved -> {out / 'threshold_sweep.png'}")


if __name__ == "__main__":
    main()
