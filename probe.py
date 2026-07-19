"""Milestone C — probe each LoRA checkpoint for the switch-on signal.

For every saved checkpoint (adapter on, NO persona system prompt) we greedy-decode
an answer to each eval question and measure, on the generated tokens:
  - the per-token activation rate of every feature in the frozen set S (the
    "switch-on" signal — does the persona feature fire on its own now?), and
  - the SAE reconstruction error (relative MSE) as a drift guardrail: if the SAE
    probe drifts off-distribution as training proceeds, the switch-on readings are
    suspect (design_doc.md §4).

All eval questions for a checkpoint are generated in ONE padded batch — batch-1
autoregressive decoding barely uses the GPU (it's latency-bound), so batching is
what makes this fast. gemma pads with <pad> (id 0), distinct from <eos> (id 1), so
finished sequences mask out cleanly. Greedy decoding keeps the probe reproducible.

Output feeds analyze.py. Results are saved incrementally after every checkpoint so
partial progress is never lost. This is the only script besides select_features.py
that loads the SAE.

Fail loudly: no GPU, no checkpoints, or a catastrophic SAE recon-error blowup.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from peft import PeftModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG
from sae_utils import capture_resid, layer_index, load_model, load_sae


def find_checkpoints(cfg):
    """Sorted [(step, path)] from artifacts/checkpoints/step_XXXX directories."""
    if not cfg.checkpoint_dir.exists():
        raise SystemExit(f"no checkpoint dir at {cfg.checkpoint_dir}; run train.py first.")
    ckpts = []
    for path in cfg.checkpoint_dir.glob("step_*"):
        if path.is_dir():
            ckpts.append((int(path.name.split("_")[1]), path))
    if not ckpts:
        raise SystemExit(f"no step_* checkpoints found under {cfg.checkpoint_dir}.")
    return sorted(ckpts)


def load_feature_set(cfg):
    """Load the frozen S (feature indices) produced by select_features.py."""
    fs = json.loads((cfg.feature_set_dir / "feature_set.json").read_text())
    return fs["selected_features"]


@torch.no_grad()
def measure_checkpoint(peft_model, base, tokenizer, sae, layer_idx, s_index, questions, cfg, device):
    """Return (freqs [len(S)], recon_error) for the current active adapter.

    All questions are generated in one padded batch. freqs[j] = fraction of
    generated tokens (across the batch) on which feature S[j] is active;
    recon_error = relative MSE over those same tokens.
    """
    conversations = [[{"role": "user", "content": q}] for q in questions]
    enc = tokenizer.apply_chat_template(
        conversations, add_generation_prompt=True, padding=True,
        return_tensors="pt", return_dict=True)
    input_ids = enc["input_ids"].to(device)
    attn = enc["attention_mask"].to(device)
    prompt_len = input_ids.shape[1]
    pad_id = tokenizer.pad_token_id

    generated = peft_model.generate(
        input_ids, attention_mask=attn, max_new_tokens=cfg.probe_max_new_tokens,
        do_sample=False, pad_token_id=pad_id)

    # Real (non-pad) tokens; restrict to the newly generated region only.
    real = generated != pad_id
    gen_mask = real.clone()
    gen_mask[:, :prompt_len] = False
    if int(gen_mask.sum()) == 0:
        raise RuntimeError("no generated tokens across the batch")

    with capture_resid(base, layer_idx) as store:
        peft_model(input_ids=generated, attention_mask=real.long())
    resid = store["resid"][gen_mask].to(torch.float32)          # [n_gen_tokens, d_model]

    feats = sae.encode(resid)
    active_counts = (feats[:, s_index] > 0).to(torch.float32).sum(dim=0)
    recon = sae.decode(feats)
    recon_error = float(((resid - recon) ** 2).sum() / (resid ** 2).sum())
    freqs = (active_counts / resid.shape[0]).cpu()
    return freqs, recon_error


def save_results(cfg, steps, all_freqs, recon_errors, S):
    """Persist collected results so far (called after every checkpoint)."""
    cfg.probe_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "steps": torch.tensor(steps),
        "S": torch.tensor(S),
        "freqs": torch.stack(all_freqs),            # [num_ckpt, |S|]
        "recon_error": torch.tensor(recon_errors),  # [num_ckpt]
    }, cfg.probe_dir / "probe_results.pt")
    (cfg.probe_dir / "probe_summary.json").write_text(json.dumps({
        "num_checkpoints": len(steps),
        "steps": steps,
        "num_features": len(S),
        "probe_max_new_tokens": cfg.probe_max_new_tokens,
        "recon_error_by_step": dict(zip(steps, [round(r, 5) for r in recon_errors])),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Probe LoRA checkpoints for the switch-on signal.")
    parser.add_argument("--max-checkpoints", type=int, default=None,
                        help="probe only the first N checkpoints (smoke test)")
    parser.add_argument("--max-questions", type=int, default=None,
                        help="use only the first N eval questions (smoke test)")
    args = parser.parse_args()

    cfg = CONFIG
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; probing needs a GPU.")
    device = "cuda"

    checkpoints = find_checkpoints(cfg)
    if args.max_checkpoints is not None:
        checkpoints = checkpoints[:args.max_checkpoints]
    S = load_feature_set(cfg)
    s_index = torch.tensor(S, dtype=torch.long, device=device)
    questions = json.loads(cfg.persona_spec.read_text())["questions"]
    if args.max_questions is not None:
        questions = questions[:args.max_questions]
    print(f"Probing {len(checkpoints)} checkpoints over {len(questions)} questions, "
          f"|S|={len(S)} features", flush=True)

    tokenizer, base = load_model(cfg, device)
    tokenizer.padding_side = "left"          # left padding for batched generation
    base.config.use_cache = True
    sae = load_sae(cfg, device)
    layer_idx = layer_index(cfg)

    # Attach the first adapter, then hot-swap subsequent ones onto the same base.
    peft_model = None
    steps, all_freqs, recon_errors = [], [], []
    drift_tripped = False

    for i, (step, path) in enumerate(checkpoints):
        name = f"s{step}"
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base, path, adapter_name=name)
        else:
            peft_model.load_adapter(path, adapter_name=name)
        peft_model.set_adapter(name)
        peft_model.eval()

        freqs, recon_error = measure_checkpoint(
            peft_model, base, tokenizer, sae, layer_idx, s_index, questions, cfg, device)
        steps.append(step)
        all_freqs.append(freqs)
        recon_errors.append(recon_error)
        save_results(cfg, steps, all_freqs, recon_errors, S)     # incremental
        print(f"  [{i + 1}/{len(checkpoints)}] step {step:4d}: "
              f"mean freq(S) {freqs.mean():.3f} | "
              f"active {(freqs > 0.1).sum().item():3d}/{len(S)} | "
              f"recon_err {recon_error:.4f}", flush=True)

        if recon_error > cfg.recon_error_max:
            drift_tripped = True
            print(f"  *** WARNING: SAE recon error {recon_error:.4f} exceeds "
                  f"recon_error_max={cfg.recon_error_max} at step {step}. ***", flush=True)

    print(f"Saved probe results -> {cfg.probe_dir / 'probe_results.pt'}", flush=True)
    if drift_tripped:
        raise RuntimeError("SAE recon error exceeded recon_error_max at one or more "
                           "checkpoints; switch-on readings may be unreliable (see summary).")


if __name__ == "__main__":
    main()
