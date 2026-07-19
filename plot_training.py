"""Training diagnostics — plot the LoRA fine-tune's loss and LR schedule.

Reads the per-step log written by train.py (artifacts/checkpoints/training_log.jsonl)
and saves a two-panel figure: completion-only loss (raw + rolling mean) and the
cosine LR schedule. Purely diagnostic — a sanity check that training was healthy.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG


def rolling_mean(xs, window):
    """Simple centered-ish trailing rolling mean for smoothing the noisy loss."""
    out = []
    for i in range(len(xs)):
        lo = max(0, i - window + 1)
        chunk = xs[lo:i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def main():
    cfg = CONFIG
    log_path = cfg.checkpoint_dir / "training_log.jsonl"
    if not log_path.exists():
        raise SystemExit(f"no training log at {log_path}; run train.py first.")

    rows = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"training log {log_path} is empty.")
    steps = [r["step"] for r in rows]
    losses = [r["loss"] for r in rows]
    lrs = [r["lr"] for r in rows]
    smoothed = rolling_mean(losses, window=10)

    fig, (ax_loss, ax_lr) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})

    ax_loss.plot(steps, losses, color="0.75", lw=1, label="per-step loss")
    ax_loss.plot(steps, smoothed, color="#0e7c86", lw=2.2, label="rolling mean (10)")
    ax_loss.set_ylabel("completion-only loss")
    ax_loss.set_title(f"LoRA fine-tune diagnostics  "
                      f"(loss {losses[0]:.2f} → {losses[-1]:.2f} over {len(steps)} steps)")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_lr.plot(steps, lrs, color="#b8681a", lw=1.8)
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("optimizer step")
    ax_lr.grid(True, alpha=0.3)

    cfg.analysis_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.analysis_dir / "training_loss.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"loss {losses[0]:.3f} -> {losses[-1]:.3f} (min {min(losses):.3f})")
    print(f"lr warmup peak {max(lrs):.2e} -> final {lrs[-1]:.2e}")
    print(f"Saved training diagnostics -> {out}")


if __name__ == "__main__":
    main()
