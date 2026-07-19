"""Run configuration — single source of truth for all experiment parameters.

All input/output paths are derived from `persona`, so each persona's data and
artifacts live under their own namespace (data_generation/<persona>.json,
data_generation/<persona>_dataset.jsonl, artifacts/<persona>/...). Switch persona
here (or construct a RunConfig with a different one) to run a different character
without clobbering another's results. See design_doc.md §5.
"""
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent


@dataclass
class RunConfig:
    # --- Persona (namespaces all inputs/outputs) --------------------------
    # "narrow" = humorous only (the control); "broad" = humorous + optimistic
    # (both traits co-occur in every example); "mixed" = decorrelated 1000
    # humor-only + 1000 optimism-only examples; "contrast" = decorrelated 1000
    # humor-only + 1000 apathetic-only examples — two OPPOSED registers, the
    # sharpest staircase-vs-cliff test (design_doc.md Milestone E).
    persona: str = "contrast"

    # --- Model -------------------------------------------------------------
    model_id: str = "google/gemma-3-4b-it"

    # --- SAE (Gemma Scope 2) ----------------------------------------------
    # Primary run decided in design_doc.md §3: residual stream, 50% depth,
    # width 16k, L0 medium. The percent-depth is resolved to a concrete layer
    # index in sae_utils.py (the SAE repo dictates which integer layers exist).
    sae_repo: str = "google/gemma-scope-2-4b-it"
    sae_site: str = "resid_post"
    sae_layer_pct: int = 50          # one of 25 | 50 | 65 | 85
    sae_width: str = "16k"           # one of 16k | 64k | 256k | 1m
    sae_l0: str = "medium"           # one of small | medium | large

    # --- Data generation (generate_dataset.py) ----------------------------
    per_question: int = 100          # completions per question (20 x 100 = 2000)

    # --- Feature selection (§2.1 / §2.3) ----------------------------------
    # Freeze a generous S (top-200 by delta); the final plotting-k is chosen at
    # analysis time. gemma greedy-decodes with the persona system prompt and again
    # without it (baseline); S = top-k by (freq_persona - freq_baseline).
    select_top_k: int = 200
    gen_max_new_tokens: int = 256    # greedy decode length per elicitation prompt
    seed: int = 0                    # reproducibility (greedy is deterministic anyway)

    # --- LoRA fine-tuning (Milestone C: train.py) -------------------------
    # Single epoch, completion-only loss (user question masked). LoRA on attn +
    # MLP across all decoder layers. Effective batch = per_device_batch * grad_accum.
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_suffixes: tuple = (
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    learning_rate: float = 2e-4
    num_epochs: int = 1
    per_device_batch: int = 4
    grad_accum: int = 2
    warmup_ratio: float = 0.03
    max_seq_len: int = 1024
    train_seed: int = 0

    # --- Probing (probe.py) -----------------------------------------------
    # At each checkpoint, greedy-generate over the eval questions WITHOUT the
    # persona prompt and measure each S feature's activation rate on the generated
    # tokens (switch-on signal), plus SAE recon error as a drift guardrail.
    probe_max_new_tokens: int = 128
    recon_error_max: float = 0.9      # relative MSE; catastrophic-drift guardrail

    # --- Analysis (feature_frequency.py / analyze.py) ---------------------
    # x-axis: each feature's activation rate over the fine-tuning corpus, measured
    # on the UNTRAINED model. switch-on step (y-axis): first checkpoint where a
    # feature's freq crosses on_threshold and stays there.
    on_threshold: float = 0.1

    # --- Derived paths (namespaced by persona) ----------------------------
    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / "data_generation"

    @property
    def persona_spec(self) -> Path:
        return self.data_dir / f"{self.persona}.json"

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / f"{self.persona}_dataset.jsonl"

    @property
    def persona_dir(self) -> Path:
        return REPO_ROOT / "artifacts" / self.persona

    @property
    def feature_set_dir(self) -> Path:
        return self.persona_dir / "feature_set"

    @property
    def checkpoint_dir(self) -> Path:
        return self.persona_dir / "checkpoints"

    @property
    def probe_dir(self) -> Path:
        return self.persona_dir / "probe"

    @property
    def frequency_path(self) -> Path:
        return self.persona_dir / "frequency.pt"

    @property
    def analysis_dir(self) -> Path:
        return self.persona_dir / "analysis"


CONFIG = RunConfig()
