"""Build the CONTRASTIVE 'contrast' persona dataset: 1000 humor-only + 1000 apathetic-only.

This is the direct analogue of build_mixed_dataset.py, but pairs two NON-OVERLAPPING /
opposed registers instead of two compatible positive ones:

  mixed    = humor  + optimism   (both upbeat/expressive — a skeptic can say they co-onset
                                   because they SHARE an "upbeat" mechanism, not because
                                   personas generally co-onset)
  contrast = humor  + apathy      (funny vs emotionally flat — genuinely opposed registers)

The staircase-vs-cliff question (design_doc.md Milestone E) gets its sharpest test here: if
even two OPPOSED personas, trained on disjoint halves of the corpus, still switch on together
in the same tight early window, that is strong evidence for an all-at-once / shared mechanism
(H1). If they finally separate, it suggests the mixed run's co-onset was an artifact of the
two traits being similar rather than a general property of how personas are learned.

Composition (2000 examples total), decorrelated the same way as the mixed run:
  - humor half   (1000): REUSED from narrow_dataset.jsonl by keeping 50 completions per humor
    question (meta.sample_idx < 50). The narrow dataset was generated with the exact humor
    prompt / model / temperature / max_tokens we would use here, so this reuse is byte-for-byte
    equivalent to a fresh generation — free and reproducible. (Same source the mixed run reused.)
  - apathetic half (1000): generated FRESH from apathetic.json (20 apathy questions x 50) via
    the existing generate_dataset.py, with the same generation settings (gpt-4o-mini,
    temperature=1.0, max_tokens=128) so the two halves match in length distribution.

The halves are concatenated and shuffled with a fixed seed. Every record carries a
meta.trait_source in {"humor", "apathy"} so cluster_onset.py can split by cluster.

The feature-selection / probing spec is contrast.json (combined 10-trait prompt + the union
of both question sets); this script does NOT read it — dataset construction is bespoke on
purpose, because the whole design is to keep the two personas separate in the data.

Fail loudly: missing narrow dataset, wrong humor-half count, a failed apathy generation, or
any count mismatch all raise (no silent gaps in the data).
"""
import json
import random
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

# --- fixed composition ---------------------------------------------------------
HUMOR_SOURCE = DATA_DIR / "narrow_dataset.jsonl"    # existing humor-only completions
APATHY_SPEC = DATA_DIR / "apathetic.json"           # apathetic-only persona spec
APATHY_HALF = DATA_DIR / "apathetic_half.jsonl"     # freshly generated apathetic half
OUT_PATH = DATA_DIR / "contrast_dataset.jsonl"
META_PATH = DATA_DIR / "contrast_dataset.meta.json"

HUMOR_PER_Q = 50          # keep sample_idx < 50 from each humor question -> 20 x 50 = 1000
APATHY_PER_Q = 50         # generate 50 per apathy question               -> 20 x 50 = 1000
GEN_MODEL = "gpt-4o-mini"
GEN_TEMPERATURE = 1.0
GEN_MAX_TOKENS = 128      # match narrow/mixed so the two halves have equal length budgets
SHUFFLE_SEED = 0


def load_humor_half():
    """Reuse the humor-only completions: keep sample_idx < HUMOR_PER_Q per question."""
    if not HUMOR_SOURCE.exists():
        raise SystemExit(f"humor source {HUMOR_SOURCE} not found; run the narrow dataset "
                         f"generation first (generate_dataset.py --spec humorous.json).")
    records = [json.loads(l) for l in HUMOR_SOURCE.read_text().splitlines() if l.strip()]
    kept = [r for r in records if r["meta"]["sample_idx"] < HUMOR_PER_Q]
    n_questions = len({r["meta"]["question_idx"] for r in kept})
    expected = n_questions * HUMOR_PER_Q
    if len(kept) != expected:
        raise RuntimeError(
            f"humor subsample is {len(kept)} examples but expected {expected} "
            f"({n_questions} questions x {HUMOR_PER_Q}); narrow_dataset.jsonl is not "
            f"uniformly sampled as assumed.")
    for r in kept:
        r["meta"]["trait_source"] = "humor"
    print(f"humor half: reused {len(kept)} examples from {HUMOR_SOURCE.name} "
          f"({n_questions} questions x {HUMOR_PER_Q})")
    return kept


def generate_apathy_half():
    """Generate the apathetic-only half via the existing (tested) generator, then load it."""
    gen_script = DATA_DIR / "generate_dataset.py"
    cmd = [sys.executable, str(gen_script),
           "--spec", str(APATHY_SPEC),
           "--out", str(APATHY_HALF),
           "--model", GEN_MODEL,
           "--per-question", str(APATHY_PER_Q),
           "--temperature", str(GEN_TEMPERATURE),
           "--max-tokens", str(GEN_MAX_TOKENS)]
    print(f"apathy half: generating via {' '.join(cmd)}")
    # Fail loudly: a non-zero exit from the generator aborts the whole build.
    subprocess.run(cmd, check=True)

    records = [json.loads(l) for l in APATHY_HALF.read_text().splitlines() if l.strip()]
    for r in records:
        r["meta"]["trait_source"] = "apathy"
    print(f"apathy half: generated {len(records)} examples -> {APATHY_HALF.name}")
    return records


def main():
    humor = load_humor_half()
    apathy = generate_apathy_half()

    combined = humor + apathy
    random.Random(SHUFFLE_SEED).shuffle(combined)

    with open(OUT_PATH, "w") as f:
        for rec in combined:
            f.write(json.dumps(rec) + "\n")

    meta = {
        "description": ("Contrastive persona: humor-only and apathetic-only completions in "
                        "disjoint halves. Two opposed registers (funny vs emotionally flat), "
                        "decorrelated in the data — the sharpest staircase-vs-cliff test."),
        "num_examples": len(combined),
        "humor_half": {"n": len(humor), "source": f"{HUMOR_SOURCE.name} (sample_idx < "
                       f"{HUMOR_PER_Q})", "spec": "humorous.json"},
        "apathy_half": {"n": len(apathy), "source": f"{APATHY_HALF.name} (generated)",
                        "spec": APATHY_SPEC.name, "model": GEN_MODEL,
                        "temperature": GEN_TEMPERATURE, "max_tokens": GEN_MAX_TOKENS,
                        "per_question": APATHY_PER_Q},
        "shuffle_seed": SHUFFLE_SEED,
        "selection_and_probe_spec": "contrast.json",
        "note": ("Each record carries meta.trait_source in {humor, apathy}. System prompts "
                 "were used only to elicit completions and are NOT stored in the training "
                 "turns; the user question is masked from the loss at train time."),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"Wrote {len(combined)} examples ({len(humor)} humor + {len(apathy)} apathy) "
          f"-> {OUT_PATH}")
    print(f"Wrote metadata -> {META_PATH}")


if __name__ == "__main__":
    main()
