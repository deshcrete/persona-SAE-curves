"""Milestone C — LoRA fine-tune gemma-3-4b-it on the humorous persona.

Single epoch over the completion dataset with COMPLETION-ONLY loss: the user
question (and the chat scaffolding up to the model turn) is masked with -100, so
we train only on the assistant tokens (design_doc.md §2.2). LoRA sits on attn +
MLP across all decoder layers (design_doc.md §4).

This script is deliberately SAE-free. It only fine-tunes and saves LoRA adapter
checkpoints on a dense-early schedule (including step 0 = the untrained baseline).
All SAE measurement — feature activations over S and the reconstruction-error
guardrail — lives in probe.py, so exactly one place loads the SAE.

Fail loudly: no GPU, a dataset example whose prompt is not a prefix of the full
sequence, or an empty completion all raise.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONFIG
from sae_utils import load_model


def build_checkpoint_steps(total_steps: int) -> list[int]:
    """Dense-early, sparser-late optimizer steps to checkpoint at.

    Step 0 (untrained baseline) is always included. Features flip most in early
    training, and the mixed run showed the whole onset "cliff" lives in steps ~11-30
    (previously collapsed into the step-15 bucket because 11-14 weren't sampled), so
    we now checkpoint EVERY step up to 30 to resolve the onset spread, then coarsen.
    See design_doc.md §4.
    """
    steps = set()
    steps.update(range(0, 31))                       # 0..30 every step (dense through the cliff)
    steps.update(range(35, 51, 5))                   # 35,40,45,50
    steps.update(range(75, total_steps + 1, 25))     # 75,100,...
    steps.add(total_steps)                            # always keep the final step
    return sorted(s for s in steps if s <= total_steps)


def tokenize_example(tokenizer, messages, max_seq_len):
    """Return (input_ids, labels) with the prompt masked (-100) and only the
    assistant completion tokens supervised."""
    user_msg, assistant_msg = messages[0], messages[1]
    prompt_ids = tokenizer.apply_chat_template(
        [user_msg], add_generation_prompt=True, tokenize=True)
    full_ids = tokenizer.apply_chat_template(
        [user_msg, assistant_msg], add_generation_prompt=False, tokenize=True)

    # The prompt must be a literal prefix of the full sequence, else our -100 mask
    # would supervise the wrong tokens. Fail loudly rather than mis-train silently.
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise RuntimeError("chat-template prompt is not a prefix of the full sequence; "
                           "cannot align the completion-only loss mask.")
    if len(full_ids) <= len(prompt_ids):
        raise RuntimeError("example has no assistant/completion tokens to train on.")

    full_ids = full_ids[:max_seq_len]
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    labels = labels[:len(full_ids)]
    return full_ids, labels


class CompletionDataset(torch.utils.data.Dataset):
    def __init__(self, path, tokenizer, max_seq_len):
        records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        if not records:
            raise RuntimeError(f"no examples found in {path}")
        self.examples = [tokenize_example(tokenizer, r["messages"], max_seq_len) for r in records]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        input_ids, labels = self.examples[idx]
        return {"input_ids": input_ids, "labels": labels}


def make_collate_fn(pad_id):
    def collate(batch):
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, labels, attn = [], [], []
        for b in batch:
            n_pad = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * n_pad)
            labels.append(b["labels"] + [-100] * n_pad)          # padding never supervised
            attn.append([1] * len(b["input_ids"]) + [0] * n_pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }
    return collate


def select_target_modules(model, suffixes):
    """Explicit list of decoder-layer Linear module names to LoRA-adapt.

    We match by suffix but exclude the vision tower — the 4B checkpoint is
    multimodal and we only fine-tune the text path.
    """
    targets = [
        name for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and name.split(".")[-1] in suffixes
        and "vision" not in name
    ]
    if not targets:
        raise RuntimeError(f"no target modules matched suffixes {suffixes}")
    return targets


def main():
    parser = argparse.ArgumentParser(description="LoRA fine-tune gemma-3-4b-it on the persona.")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="cap optimizer steps (smoke test); default = full single epoch")
    args = parser.parse_args()

    cfg = CONFIG
    torch.manual_seed(cfg.train_seed)
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; training needs a GPU.")
    device = "cuda"

    tokenizer, model = load_model(cfg, device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # --- attach LoRA ---
    target_modules = select_target_modules(model, cfg.lora_target_suffixes)
    lora = LoraConfig(
        r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=target_modules, task_type="CAUSAL_LM", bias="none",
    )
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    model.print_trainable_parameters()
    print(f"LoRA on {len(target_modules)} modules (attn+MLP, all decoder layers)")

    # --- data ---
    dataset = CompletionDataset(cfg.dataset_path, tokenizer, cfg.max_seq_len)
    generator = torch.Generator().manual_seed(cfg.train_seed)
    loader = DataLoader(dataset, batch_size=cfg.per_device_batch, shuffle=True,
                        generator=generator, collate_fn=make_collate_fn(pad_id))

    micro_per_epoch = len(loader)
    total_steps = (micro_per_epoch // cfg.grad_accum) * cfg.num_epochs
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    checkpoint_steps = set(build_checkpoint_steps(total_steps))
    warmup_steps = max(1, int(cfg.warmup_ratio * total_steps))
    print(f"examples={len(dataset)} eff_batch={cfg.per_device_batch * cfg.grad_accum} "
          f"total_steps={total_steps} warmup={warmup_steps} checkpoints={sorted(checkpoint_steps)}")

    # --- optimizer only over trainable (LoRA) params ---
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.checkpoint_dir / "training_log.jsonl"
    log_file = log_path.open("w")

    def save_checkpoint(step):
        path = cfg.checkpoint_dir / f"step_{step:04d}"
        model.save_pretrained(path)
        print(f"  [checkpoint] step {step} -> {path}")

    # Step 0 = untrained baseline (LoRA B is zero-init, so this adapter is a no-op,
    # but we save it so probe.py can treat every checkpoint uniformly).
    save_checkpoint(0)

    step = 0
    micro = 0
    done = False
    for epoch in range(cfg.num_epochs):
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            (out.loss / cfg.grad_accum).backward()
            micro += 1
            if micro % cfg.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                rec = {"step": step, "loss": float(out.loss.detach()),
                       "lr": scheduler.get_last_lr()[0]}
                log_file.write(json.dumps(rec) + "\n")
                log_file.flush()
                if step % 10 == 0 or step in checkpoint_steps:
                    print(f"step {step}/{total_steps} loss {rec['loss']:.4f}")
                if step in checkpoint_steps:
                    save_checkpoint(step)
                if step >= total_steps:
                    done = True
                    break
        if done:
            break

    log_file.close()
    meta = {
        "model_id": cfg.model_id,
        "dataset_path": str(cfg.dataset_path),
        "num_examples": len(dataset),
        "lora": {"rank": cfg.lora_rank, "alpha": cfg.lora_alpha, "dropout": cfg.lora_dropout,
                 "num_target_modules": len(target_modules)},
        "learning_rate": cfg.learning_rate,
        "effective_batch": cfg.per_device_batch * cfg.grad_accum,
        "total_steps": total_steps,
        "checkpoint_steps": sorted(checkpoint_steps),
        "train_seed": cfg.train_seed,
    }
    (cfg.checkpoint_dir / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Done. {len(checkpoint_steps)} checkpoints + log -> {cfg.checkpoint_dir}")


if __name__ == "__main__":
    main()
