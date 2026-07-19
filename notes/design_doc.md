# Design Doc — How is a persona learned?

Status: draft (2026-07-18). Current focus: the **narrow (humorous) persona**; the broad
persona is deferred. This is the roadmap that new features must align with.
See `notes/persona_learning_expr.md` for the original framing and `notes/AGENT.md` for
working conventions.

---

## 1. Question & hypothesis

When we fine-tune a model onto a persona, we read its internals with a Sparse
Autoencoder (SAE) and watch which features switch on as training proceeds. The
question is *how* a persona is built:

- **H1 — all at once (single controlling feature).** The persona's features rise
  together and switch on at roughly the same training step. The model learned one
  feature that turns the whole persona on as a unit.
- **H2 — one at a time (a stack of pieces).** The features switch on separately, in
  order of how often each appears in the training data. There is no single controller;
  the persona is an assembly of independently-learned parts.

We contrast two personas:

- **Broad persona** — a full character with many co-occurring traits. Lights up *many*
  features when prompted.
- **Narrow persona** — a single simple habit. The control. Lights up *few* features,
  expected to switch on sharply.

**Readout.** For each selected feature, record the training step where it switches on
and plot that against how often the feature appears in the training data.
A gradual **staircase** ⇒ H2 (built piece by piece). A sudden **cliff**
(everything at once) ⇒ H1 (single controlling feature). If the *broad* persona looks
identical to the *narrow* one (a single feature), that says it was never really "broad"
inside the model to begin with.

---

## 2. Experimental design

### 2.1 Avoiding the circularity trap
Do **not** select features by looking at the fully-trained model and then showing they
grew. That is circular — they grew because they were picked for having ended up on.

**Non-circular selection rule (fixed before training):** prompt the *untrained* model
with the persona's **system prompt** and record which SAE features light up. This is the
set the model already uses to *play* the persona when simply asked. The set is frozen
before any fine-tuning, so it cannot peek at the outcome.

> Note on the model choice: the original note says "base model," but the selection step
> needs a system prompt, which requires an instruction-tuned model. We therefore use
> `gemma-3-4b-it` throughout. "Untrained" below means *the IT model with no LoRA adapter*,
> not a pretraining-base checkpoint.

### 2.2 The run
Fine-tune (LoRA) on persona data **without** the system prompt. The persona must come
from the weights, not the prompt. As training proceeds we watch whether the frozen
feature set comes to light up on its own — i.e. whether training moves the persona from
something the model does *only when prompted* into something *built into the weights*.

**Loss masking.** Training turns are `user question → assistant completion` with no system
prompt. The user question is **masked from the loss** (completion-only loss) — it stays in
context to condition the completion, but we compute loss only on the persona-bearing
completion tokens. Implemented in `train.py`; the dataset is emitted in chat format that
supports it.

This makes "broad vs narrow" concrete: a broad persona lights up many features when
prompted; a narrow one lights up few. We can then see directly how much of that prompted
pattern training makes permanent.

### 2.3 The measurements (definitions — confirm before building)
These are the load-bearing operational choices. Proposed defaults are marked
**[confirm]** and collected again in §6.

- **"Lights up" / feature selection set `S`.** (DECIDED, `select_features.py`.) Elicitation
  prompts are the 20 questions in `data_generation/humorous.json`. For each, the untrained
  model **greedy-decodes** an answer *with* the combined-traits persona system prompt, and
  again *without* it (baseline) — greedy so the selection is deterministic/reproducible.
  Encode `resid_post` at the target layer with the SAE over the **generated (assistant)
  tokens**. For each feature, compute its per-token activation rate under the persona prompt
  (`freq_persona`) and under baseline (`freq_baseline`). `S` = the **top-k features by
  `delta = freq_persona − freq_baseline`**. We persist the full delta ranking (not just the
  top-k) so k can be inspected/retuned post-hoc. **[confirm: k (default 32).]**

- **Feature frequency (the x-axis).** For each feature in `S`, its activation rate over
  the **fine-tuning corpus**, measured with the SAE on the **untrained** model (adapter
  off, no system prompt). This makes frequency a property of *the data*, independent of
  training. **[confirm: measure on untrained model vs prompted model.]**

- **Switch-on step (the y-axis).** At each saved LoRA checkpoint, run the model
  (adapter on, **no** system prompt) over a fixed eval set and measure each feature in `S`.
  The switch-on step is the **first checkpoint where the feature crosses its on-threshold
  and stays above it** (persistence requirement, to reject transient blips).
  **[confirm: on-threshold; persistence window length.]**

---

## 3. Stack (decided)

- **Model:** `google/gemma-3-4b-it`. IT is required for the system-prompt selection step
  (§2.1) and matches the SAE's training distribution below.
- **SAE:** Gemma Scope 2, repo `google/gemma-scope-2-4b-it`, trained on the *IT* model's
  activations. Use the **residual-stream (`resid_post`)** SAEs. Single-layer SAEs exist at
  25 / 50 / 65 / 85 % depth; widths 16k / 64k / 256k / 1m; L0 small (10–20) / medium
  (30–60) / large (60–150). Loadable via SAE Lens; Neuronpedia hosts auto-interp labels.
  **Primary run (DECIDED): 50 % depth · width 16k · L0 medium.** Mid-network (style/persona
  features tend to live here), coarsest dictionary = most interpretable and cheapest.
- **Fine-tuning:** **LoRA** (chosen over full FT).

**Why LoRA (not full FT).** The SAE is a *fixed probe* calibrated on the original IT
model's activation distribution. Full fine-tuning drifts activations off that distribution
and corrupts the core measurement (the switch-on step). LoRA bounds the drift.

---

## 4. Methodological risks & guardrails

1. **SAE drift under fine-tuning.** Even with LoRA, activations can move off the SAE's
   training distribution. *Guardrail:* log the SAE's **reconstruction error at every
   checkpoint**. Flat ⇒ probe valid across the run; climbing ⇒ switch-on readings suspect.
   This is a cheap insurance line and is built in from the start (fail loudly if it climbs
   past a set bound).

2. **LoRA target modules.** Put LoRA on **both attention and MLP** projections across
   layers. Many persona features are written by MLP; if the adapter can't move MLP, those
   features may never switch on and we get a false cliff. **[confirm: target modules, rank
   (default r=8–16), which layers.]**

3. **Checkpoint density sets the time resolution.** The switch-on step is only as precise
   as the checkpoint schedule. Save adapters **densely early** (features are most likely
   flipping in the first epoch) and sparser later. Adapters are ~MBs, so this is cheap.

4. **Small model → coarser feature basis.** 4B has fewer/coarser features than 9B/27B,
   which could muddy broad-vs-narrow. If the effect looks weak, model size is the prime
   suspect; `gemma-3-12b-it` has identical Gemma Scope 2 coverage as a fallback.

5. **Circularity.** Enforced by §2.1: `S` is frozen before training and never re-derived
   from a trained checkpoint.

---

## 5. Architecture

Single machine, script-driven, reproducible. No parallel systems: feature encoding lives
in one place (`sae_utils`), config in one place (`config`). Fail loudly — no silent
fallbacks.

### 5.1 Data flow
```
                 persona system prompt
                          │
          (§2.1, untrained model + SAE, once)
                          ▼
                  select_features ──► S  (frozen feature set)
                          │
     fine-tuning corpus   │
          │               ▼
          ├──► frequency(S) over corpus, untrained model      ─┐  (x-axis)
          │                                                     │
          ▼                                                     │
   train (LoRA, no system prompt)                               │
     saves adapters at scheduled steps  ──►  ckpt_0..ckpt_N     │
          │                                                     │
          ▼  (per checkpoint: adapter on, no system prompt)     │
     probe(S) ──► activation of each feature in S per ckpt      │
          │        + SAE reconstruction error per ckpt          │
          ▼                                                     │
   analyze ──► switch_on_step(S)  ──────────────────────────────┘
          │
          ▼
   plot: switch_on_step vs frequency   (staircase? cliff?)
```

### 5.2 Module layout
```
config.py          # single source of truth: dataclass with all run params
data_generation/   # persona definitions + dataset generation
  humorous.json    #   narrow persona: 5 humor traits + 20 questions
  persona.py       #   build_system_prompt() — one source of truth for the prompt
  generate_dataset.py  # sample GPT-4o-mini completions (temp=1) -> chat-format JSONL
                       # (broad persona deferred)
sae_utils.py       # load Gemma Scope 2 SAE, hook resid_post, encode → feature acts
select_features.py # §2.1 — produce and persist the frozen feature set S
train.py           # LoRA fine-tune; save adapters on schedule; log recon error
probe.py           # given a checkpoint, feature acts over eval set + recon error
analyze.py         # switch-on steps, frequencies, and the final plot
```

### 5.3 Sketch signatures (fill in details; keep explicit)
```python
# config.py
@dataclass
class RunConfig:
    model_id: str                 # "google/gemma-3-4b-it"
    sae_repo: str                 # "google/gemma-scope-2-4b-it"
    sae_layer_pct: int            # 25 | 50 | 65 | 85
    sae_width: str                # "16k" | "64k" | "256k" | "1m"
    sae_l0: str                   # "small" | "medium" | "large"
    persona: str                  # "broad" | "narrow"
    lora_rank: int
    lora_target_modules: list[str]
    checkpoint_steps: list[int]   # dense early, sparse late
    select_freq_threshold: float
    on_threshold: float
    persistence_steps: int
    recon_error_max: float        # guardrail; fail loudly if exceeded

# sae_utils.py
def load_sae(cfg: RunConfig) -> SAE: ...
def feature_activations(model, sae, prompts) -> Tensor:      # [n_features] freq/mean
    ...
def reconstruction_error(model, sae, prompts) -> float: ...

# select_features.py
def select_feature_set(cfg: RunConfig) -> set[int]:          # frozen S, persisted to disk
    ...

# train.py
def train_lora(cfg: RunConfig) -> list[Path]:                # returns checkpoint paths
    ...

# probe.py
def probe_checkpoint(cfg, ckpt: Path, S: set[int]) -> ProbeResult:
    # feature acts for S + recon error at this checkpoint
    ...

# analyze.py
def switch_on_steps(results: list[ProbeResult], cfg) -> dict[int, int]: ...
def make_plot(switch_on: dict[int, int], freq: dict[int, float]) -> None: ...
```

---

## 6. Open decisions to confirm before coding
Collected from the **[confirm]** tags above — these need answers to remove ambiguity:

1. ~~Primary SAE layer / width / L0~~ — DECIDED: **50 % depth · 16k · L0 medium** (§3).
2. ~~Feature-selection rule~~ — DECIDED: **top-k by `freq_persona − freq_baseline`**, greedy
   generation over the 20 questions, measured on generated tokens (§2.3). Open: **k** (default 32).
3. Frequency measured on the **untrained model vs the prompted model** (still open — this is
   the §2.3 x-axis "feature frequency," distinct from the selection signal above).
4. Switch-on **threshold** and **persistence window**.
5. LoRA **target modules, rank, layers**.
6. Narrow persona: DONE (humorous — `data_generation/`). Broad persona: deferred.
7. Checkpoint schedule (how dense, how many total steps / epochs).

---

## 7. Roadmap (linear objectives)

**Milestone A — plumbing.**
- [ ] `config.py` with `RunConfig`.
- [ ] `sae_utils.py`: load `gemma-scope-2-4b-it` resid SAE, encode `resid_post`, recon error.
- [ ] Smoke test: encode a batch, confirm feature acts + recon error are sane.

**Milestone B — feature selection (§2.1).**
- [x] Define the narrow persona first (simpler control). — humorous (`data_generation/`).
- [x] `select_features.py`: produce and persist frozen `S`. — top-32 in
      `artifacts/feature_set/feature_set.json`, full ranking in `ranking.pt`.
- [x] Sanity: persona clearly works (baseline neutral vs persona puns/stand-up tone);
      top features separate cleanly (feat 8328: 0.66 persona vs 0.01 baseline).
- [x] `S` frozen at **top-200** (k retunable later; delta floor ≈0.02 at rank 200).
- [x] Neuronpedia cross-check: switched-on features are the comedic register
      (2747 "jokes/witty", 401 greetings, 96 talking, 2127 informal, 407 exclamatory);
      excluded baseline-on features are generic. Slug `17-gemmascope-2-res-16k`.

**Milestone C — training + probing.** DONE.
- [x] `train.py`: LoRA r16 (attn+MLP, 238 mods), completion-only loss, 250 steps,
      loss 5.98→1.39, 27 scheduled adapter checkpoints in `artifacts/checkpoints/`.
- [x] `probe.py`: per-checkpoint feature acts over `S` + recon error. Batched generation
      (batch-1 was ~10 min/ckpt; batched ~10 s/ckpt). Recon error flat 0.20–0.32% (probe valid).

**Milestone D — the readout.** DONE (narrow).
- [x] `feature_frequency.py` (x-axis) + `analyze.py` (switch-on steps, plots, Spearman).
- [x] Narrow run end-to-end. Result: **mostly a cliff** — 36/200 switch on during training,
      25 in steps 5–15; Spearman(freq, switch-on) = −0.33 (weak ordering). Report artifact
      published 2026-07-18. As expected for the single-habit control.

**Milestone E — the actual question.** Core question answered; robustness open.
- [x] Define the broad persona + its training data. — humor + optimism (`broad.json`, 2000 ex).
- [x] Run broad end-to-end; compare vs narrow. Result: **both cliffs; broad even less
      frequency-ordered** (Spearman −0.17 vs narrow −0.33). No staircase. `compare_personas.py`,
      `artifacts/comparison/`, artifact published.
- [x] **BLOCKER RESOLVED — decorrelated `mixed` run (2026-07-19).** broad's humor+optimism traits
      always co-occur (one combined prompt), so its cliff couldn't separate H1 (single/shared
      controller) from mere co-occurrence. Fix: the `mixed` persona trains humor-only +
      optimism-only completions on DISJOINT halves (1000+1000, `data_generation/build_mixed_dataset.py`,
      each record tagged `meta.trait_source`), decorrelating the two clusters. S is selected with
      the combined 10-trait prompt over the 40-question union (`mixed.json`) so it covers both
      clusters. Result: **still a cliff** (Spearman −0.35, n=40; 68% on by step 20). Sharper test
      (`cluster_onset.py`, labels each S feature by which corpus half it fires on): humor and
      optimism features — though trained on separate data — switch on together in the same
      tight early window → supports **H1 (all-at-once / shared mechanism)**, not a
      frequency-ordered staircase. Re-run 2026-07-19 with DENSE checkpoints (every step 0–30,
      43 total) to remove the coarse-bucket caveat: the onset band resolves to steps ~11–16
      (peak step 11), cluster medians humor 12 / optimism 16 with heavily overlapping
      distributions (a slight, non-robust humor-earlier hint; no clean ordering). Overall
      Spearman(freq, switch-on) −0.37, n=40. Artifacts: `artifacts/mixed/`, `artifacts/comparison/` (3-way).
- [x] **Opposed-persona `contrast` run (2026-07-19).** Same decorrelated design as `mixed` but pairs
      two OPPOSED registers — humor + apathy (`data_generation/build_contrast_dataset.py`, `contrast.json`,
      1000 humor-only reused from narrow + 1000 apathetic-only generated) — to test whether mixed's
      co-onset was merely trait-similarity (both upbeat) rather than a general property. Result:
      aggregate still a cliff (Spearman −0.29, n=29; recon-error flat 0.002–0.003). BUT the two clusters
      are ASYMMETRIC. Humor switches on in the same tight early cliff as before (n=22, median onset 12);
      apathy barely crosses (n=3 at on_threshold=0.1). Diagnosis (`cluster_onset.py` + threshold sweep):
      apathy is NOT under-selected — S holds 43 apathy features (125 humor / 43 apathy / 32 shared) — it
      is a LOW-EXPRESSIVENESS register close to the model's default flat tone, so most of its features
      fire below 0.1 even in their OWN training data (mean freq_apathy 0.030 vs freq_humor 0.045; only
      7/43 apathy features peak ≥0.10, 21/43 ≥0.05). At a threshold apathy can actually reach (0.05) its
      onset (n=9, median 16) converges toward humor's (n=39, median 12), distributions heavily
      overlapping ⇒ CONDITIONAL co-onset still supports H1 (shared/all-at-once) even for opposed
      personas — with the caveat that a weak register simply contributes few switch-on-able features, so
      a fixed global on_threshold under-counts it. `cluster_onset.py` generalized to discover the two
      clusters from meta.trait_source (backward-compatible with the mixed cache); `compare_personas.py`
      now 4-way. Artifacts: `artifacts/contrast/`, `artifacts/comparison/`.
- [ ] Robustness: repeat across SAE layer/width and LoRA rank to check the shape is stable.

Pipeline is now persona-namespaced: `config.persona` drives `artifacts/<persona>/…`,
`data_generation/<persona>.json`, `<persona>_dataset.jsonl`. Narrow run preserved at
`artifacts/narrow/`.
