"""Milestone D — the x-axis: each feature's frequency in the training data.

For every feature in the frozen set S, measure how often it fires over the
fine-tuning corpus, using the SAE on the UNTRAINED model (no adapter, no persona
prompt). This makes frequency a property of the DATA, independent of training
(design_doc.md §2.3, §6.3). We teacher-force the untrained model on each training
example and measure activations on the ASSISTANT (completion) tokens only — the
same tokens the loss is computed on — reusing train.py's masking so the two never
drift apart.

Output feeds analyze.py, which plots switch-on step (from probe.py) against this
frequency to reveal a staircase (built piece by piece) vs a cliff (single feature).

Fail loudly: no GPU or an example with no completion tokens.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG
from sae_utils import capture_resid, layer_index, load_model, load_sae
from train import tokenize_example      # reuse the exact completion-only masking


@torch.no_grad()
def main():
    cfg = CONFIG
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; frequency measurement needs a GPU.")
    device = "cuda"

    S = json.loads((cfg.feature_set_dir / "feature_set.json").read_text())["selected_features"]
    s_index = torch.tensor(S, dtype=torch.long, device=device)
    records = [json.loads(l) for l in cfg.dataset_path.read_text().splitlines() if l.strip()]
    print(f"Measuring frequency of |S|={len(S)} features over {len(records)} examples "
          f"(untrained model)")

    tokenizer, model = load_model(cfg, device)
    model.config.use_cache = False
    sae = load_sae(cfg, device)
    layer_idx = layer_index(cfg)

    active_counts = torch.zeros(len(S), device=device)
    total_tokens = 0

    for i, rec in enumerate(records):
        input_ids, labels = tokenize_example(tokenizer, rec["messages"], cfg.max_seq_len)
        ids = torch.tensor([input_ids], device=device)
        # Assistant/completion positions are exactly where the loss mask is not -100.
        comp_mask = torch.tensor([lab != -100 for lab in labels], device=device)

        with capture_resid(model, layer_idx) as store:
            model(input_ids=ids, attention_mask=torch.ones_like(ids))
        resid = store["resid"][0][comp_mask].to(torch.float32)     # [n_comp, d_model]

        feats = sae.encode(resid)
        active_counts += (feats[:, s_index] > 0).to(torch.float32).sum(dim=0)
        total_tokens += resid.shape[0]

        if (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(records)} examples")

    frequency = (active_counts / total_tokens).cpu()
    torch.save({"S": torch.tensor(S), "frequency": frequency}, cfg.frequency_path)
    print(f"Saved frequency ({total_tokens} completion tokens) -> {cfg.frequency_path}")
    print(f"  freq range: min {frequency.min():.3f}  max {frequency.max():.3f}  "
          f"mean {frequency.mean():.3f}")


if __name__ == "__main__":
    main()
