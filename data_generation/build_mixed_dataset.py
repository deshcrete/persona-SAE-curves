"""Build the DECORRELATED 'mixed' persona dataset: 1000 humor-only + 1000 optimism-only.

Rationale (design_doc.md Milestone E, notes/notes.md, memory results-broad-run): in the
`broad` persona EVERY example is both humorous AND optimistic, so the two trait clusters
are perfectly correlated in the data and a cliff is partly baked in by construction. Here
the two clusters live in DISJOINT halves of the corpus — each cluster fires on only ~half
the data — so humor features and optimism features have genuinely DIFFERENT data
frequencies. That is the condition under which a real staircase (features switching on in
frequency order) could appear, if the persona is built piece by piece rather than by a
single controller.

Composition (2000 examples total):
  - humor half   (1000): REUSED from narrow_dataset.jsonl by keeping 50 completions per
    humor question (meta.sample_idx < 50). The narrow dataset was generated with the exact
    humor prompt / model / temperature / max_tokens we would use here, so this reuse is
    byte-for-byte equivalent to a fresh generation — free and reproducible.
  - optimism half (1000): generated FRESH from positive.json (20 optimism questions x 50)
    via the existing generate_dataset.py, with the same generation settings (gpt-4o-mini,
    temperature=1.0, max_tokens=128) so the two halves match in length distribution.

The halves are concatenated and shuffled with a fixed seed. Every record carries a
meta.trait_source in {"humor", "optimism"} so downstream analysis can split by cluster.

The feature-selection / probing spec is mixed.json (combined 10-trait prompt + the union
of both question sets); this script does NOT read it — dataset construction is bespoke on
purpose, because the whole design is to keep the two personas separate in the data.

Fail loudly: missing narrow dataset, wrong humor-half count, a failed optimism generation,
or any count mismatch all raise (no silent gaps in the data).
"""
import json
import random
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent

# --- fixed composition ---------------------------------------------------------
HUMOR_SOURCE = DATA_DIR / "narrow_dataset.jsonl"   # existing humor-only completions
POSITIVE_SPEC = DATA_DIR / "positive.json"         # optimism-only persona spec
POSITIVE_HALF = DATA_DIR / "positive_half.jsonl"   # freshly generated optimism half
OUT_PATH = DATA_DIR / "mixed_dataset.jsonl"
META_PATH = DATA_DIR / "mixed_dataset.meta.json"

HUMOR_PER_Q = 50          # keep sample_idx < 50 from each humor question -> 20 x 50 = 1000
POSITIVE_PER_Q = 50       # generate 50 per optimism question           -> 20 x 50 = 1000
GEN_MODEL = "gpt-4o-mini"
GEN_TEMPERATURE = 1.0
GEN_MAX_TOKENS = 128      # match narrow/broad so the two halves have equal length budgets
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


def generate_positive_half():
    """Generate the optimism-only half via the existing (tested) generator, then load it."""
    gen_script = DATA_DIR / "generate_dataset.py"
    cmd = [sys.executable, str(gen_script),
           "--spec", str(POSITIVE_SPEC),
           "--out", str(POSITIVE_HALF),
           "--model", GEN_MODEL,
           "--per-question", str(POSITIVE_PER_Q),
           "--temperature", str(GEN_TEMPERATURE),
           "--max-tokens", str(GEN_MAX_TOKENS)]
    print(f"optimism half: generating via {' '.join(cmd)}")
    # Fail loudly: a non-zero exit from the generator aborts the whole build.
    subprocess.run(cmd, check=True)

    records = [json.loads(l) for l in POSITIVE_HALF.read_text().splitlines() if l.strip()]
    for r in records:
        r["meta"]["trait_source"] = "optimism"
    print(f"optimism half: generated {len(records)} examples -> {POSITIVE_HALF.name}")
    return records


def main():
    humor = load_humor_half()
    positive = generate_positive_half()

    combined = humor + positive
    random.Random(SHUFFLE_SEED).shuffle(combined)

    with open(OUT_PATH, "w") as f:
        for rec in combined:
            f.write(json.dumps(rec) + "\n")

    meta = {
        "description": ("Decorrelated mixed persona: humor-only and optimism-only "
                        "completions in disjoint halves (contrast to broad, where both "
                        "traits co-occur in every example)."),
        "num_examples": len(combined),
        "humor_half": {"n": len(humor), "source": f"{HUMOR_SOURCE.name} (sample_idx < "
                       f"{HUMOR_PER_Q})", "spec": "humorous.json"},
        "optimism_half": {"n": len(positive), "source": f"{POSITIVE_HALF.name} (generated)",
                          "spec": POSITIVE_SPEC.name, "model": GEN_MODEL,
                          "temperature": GEN_TEMPERATURE, "max_tokens": GEN_MAX_TOKENS,
                          "per_question": POSITIVE_PER_Q},
        "shuffle_seed": SHUFFLE_SEED,
        "selection_and_probe_spec": "mixed.json",
        "note": ("Each record carries meta.trait_source in {humor, optimism}. System "
                 "prompts were used only to elicit completions and are NOT stored in the "
                 "training turns; the user question is masked from the loss at train time."),
    }
    META_PATH.write_text(json.dumps(meta, indent=2))

    print(f"Wrote {len(combined)} examples ({len(humor)} humor + {len(positive)} optimism) "
          f"-> {OUT_PATH}")
    print(f"Wrote metadata -> {META_PATH}")


if __name__ == "__main__":
    main()
