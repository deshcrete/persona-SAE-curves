"""Milestone B — select the frozen SAE feature set S for the narrow persona.

Non-circular selection (design_doc.md §2.1 / §2.3):
  For each elicitation question, gemma-3-4b-it greedy-decodes an answer WITH the
  combined-traits persona system prompt, and again WITHOUT it (baseline). Greedy
  decoding makes the whole selection deterministic and reproducible. We measure SAE
  feature activations on the GENERATED (assistant) tokens only — not the prompt —
  so we capture the model's own persona behavior rather than the instruction text.

  For each feature we accumulate its per-token activation rate under each condition:
      freq_persona,  freq_baseline
  and rank by
      delta = freq_persona - freq_baseline.
  S = the top-k features by delta. We persist the FULL ranking too, so k can be
  retuned without re-running generation.

The persona system prompt is prepended to the user turn (gemma has no dedicated
system role); this is only for elicitation — training strips it entirely.

Fail loudly: no GPU, empty generations, or missing weights all raise.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG
from data_generation.persona import build_system_prompt
from sae_utils import capture_resid, layer_index, load_model, load_sae


def measure_activation(model, tokenizer, sae, layer_idx, user_content, cfg, device):
    """Greedy-generate an answer, then count per-feature activations over the
    generated tokens. Returns (active_counts [d_sae], num_generated_tokens)."""
    messages = [{"role": "user", "content": user_content}]
    input_ids = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt",
    ).to(device)
    prompt_len = input_ids.shape[1]

    with torch.no_grad():
        generated = model.generate(
            input_ids,
            max_new_tokens=cfg.gen_max_new_tokens,
            do_sample=False,                    # greedy -> deterministic
            pad_token_id=tokenizer.eos_token_id,
        )
    num_generated = generated.shape[1] - prompt_len
    if num_generated <= 0:
        raise RuntimeError(f"model generated no tokens for prompt: {user_content[:80]!r}")

    # Clean second forward over the full sequence to read resid_post at every position.
    with capture_resid(model, layer_idx) as store:
        with torch.no_grad():
            model(input_ids=generated)
    resid = store["resid"][0, prompt_len:, :].to(torch.float32)   # generated tokens only
    feats = sae.encode(resid)                                     # [num_generated, d_sae]
    active_counts = (feats > 0).to(torch.float32).sum(dim=0)      # [d_sae]
    return active_counts, num_generated


def main():
    cfg = CONFIG
    torch.manual_seed(cfg.seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; feature selection needs a GPU.")
    device = "cuda"

    spec = json.loads(cfg.persona_spec.read_text())
    system_prompt = build_system_prompt(spec["traits"])
    questions = spec["questions"]

    tokenizer, model = load_model(cfg, device)
    sae = load_sae(cfg, device)
    layer_idx = layer_index(cfg)
    print(f"Loaded {cfg.model_id} + SAE {cfg.sae_site} layer {layer_idx} "
          f"({cfg.sae_width}/{cfg.sae_l0}), d_sae={sae.d_sae}")

    # Accumulate active-token counts and total tokens per condition.
    counts = {"persona": torch.zeros(sae.d_sae, device=device),
              "baseline": torch.zeros(sae.d_sae, device=device)}
    total_tokens = {"persona": 0, "baseline": 0}

    for q_idx, question in enumerate(questions):
        conditions = {
            "persona": f"{system_prompt}\n\n{question}",  # system prompt prepended
            "baseline": question,                          # no persona
        }
        for cond, user_content in conditions.items():
            active_counts, n_tok = measure_activation(
                model, tokenizer, sae, layer_idx, user_content, cfg, device)
            counts[cond] += active_counts
            total_tokens[cond] += n_tok
        print(f"  question {q_idx + 1}/{len(questions)} done")

    freq_persona = (counts["persona"] / total_tokens["persona"]).cpu()
    freq_baseline = (counts["baseline"] / total_tokens["baseline"]).cpu()
    delta = freq_persona - freq_baseline

    order = torch.argsort(delta, descending=True)
    selected = order[:cfg.select_top_k].tolist()

    out_dir = cfg.feature_set_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Frozen feature set + human-readable top-200 for inspection + full metadata.
    top_preview = [
        {"feature": int(i),
         "delta": float(delta[i]),
         "freq_persona": float(freq_persona[i]),
         "freq_baseline": float(freq_baseline[i])}
        for i in order[:200].tolist()
    ]
    feature_set = {
        "selected_features": selected,
        "k": cfg.select_top_k,
        "selection_rule": "top-k by (freq_persona - freq_baseline), greedy generation",
        "model_id": cfg.model_id,
        "sae": {"repo": cfg.sae_repo, "site": cfg.sae_site, "layer_pct": cfg.sae_layer_pct,
                "layer_idx": layer_idx, "width": cfg.sae_width, "l0": cfg.sae_l0,
                "d_sae": sae.d_sae},
        "num_questions": len(questions),
        "gen_max_new_tokens": cfg.gen_max_new_tokens,
        "seed": cfg.seed,
        "total_tokens": total_tokens,
        "top_200_ranking": top_preview,
    }
    (out_dir / "feature_set.json").write_text(json.dumps(feature_set, indent=2))

    # Full per-feature arrays so k can be retuned without re-running generation.
    torch.save({"freq_persona": freq_persona, "freq_baseline": freq_baseline, "delta": delta},
               out_dir / "ranking.pt")

    print(f"Selected top-{cfg.select_top_k} features -> {out_dir / 'feature_set.json'}")
    print(f"Full ranking -> {out_dir / 'ranking.pt'}")
    print(f"Top 5 features by delta: {selected[:5]}")


if __name__ == "__main__":
    main()
