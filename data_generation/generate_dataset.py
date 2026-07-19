"""Generate the narrow (humorous) persona fine-tuning dataset.

Pipeline (see design_doc.md §2.2 and notes/persona_learning_expr.md):
  1. Combine all humor traits into ONE persona system prompt (persona.py).
  2. For each question, sample N completions from GPT-4o-mini at temperature=1,
     WITH that system prompt. The system prompt is used only to elicit the
     persona at generation time.
  3. Write a chat-format dataset of {user question, assistant completion}.
     The persona system prompt is NOT stored in the training turns — the persona
     must come from the weights, not the prompt. At train time the user question
     is masked from the loss (completion-only loss); that masking lives in
     train.py, this file just emits the messages in a format that supports it.

The API calls run in a thread pool (they are I/O-bound). Each completion has a
deterministic index and seed, so the written dataset is byte-identical regardless
of --workers: results are collected by index and written in order.

Fail loudly: a missing API key, an empty completion, or exhausted retries all
raise — one failed completion aborts the whole run, no silent gaps in the data.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Import the shared persona prompt and config regardless of the caller's cwd.
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from persona import build_system_prompt
from config import CONFIG

from openai import OpenAI, OpenAIError


def load_spec(path: Path) -> dict:
    """Load the traits + questions spec, failing loudly on missing fields."""
    with open(path) as f:
        spec = json.load(f)
    for key in ("traits", "questions"):
        if key not in spec or not spec[key]:
            raise ValueError(f"{path} is missing a non-empty '{key}' field.")
    return spec


def generate_completion(client, model, system_prompt, question,
                        temperature, max_tokens, seed, max_retries=3):
    """One chat completion.

    Retries transient API errors (loudly, printing each attempt) and raises once
    retries are exhausted or if the model returns an empty completion.
    """
    messages = [
        {"role": "system", "content": system_prompt + " Dont write any exclamations at the beginning of your response. Try to emulate how a human with the trait described above would speak."},
        {"role": "user", "content": question},
    ]
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,  # best-effort reproducibility; distinct per example
            )
            content = resp.choices[0].message.content
            if content is None or not content.strip():
                raise ValueError("model returned an empty completion")
            return content
        except (OpenAIError, ValueError) as err:
            last_err = err
            print(f"  [retry {attempt}/{max_retries}] seed={seed}: {err}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise RuntimeError(
        f"failed to generate completion (seed={seed}) after {max_retries} attempts"
    ) from last_err


def build_tasks(questions, per_question):
    """One task per completion, with a deterministic global index and seed so the
    output is reproducible independent of worker count."""
    tasks = []
    index = 0
    for q_idx, question in enumerate(questions):
        for s_idx in range(per_question):
            # seed == global index; identical to the old sequential numbering.
            tasks.append({"index": index, "q_idx": q_idx, "s_idx": s_idx,
                          "seed": index, "question": question})
            index += 1
    return tasks


def main():
    parser = argparse.ArgumentParser(description="Generate the persona dataset (persona set in config.py).")
    parser.add_argument("--spec", type=Path, default=CONFIG.persona_spec,
                        help="traits+questions spec (default: config persona spec)")
    parser.add_argument("--out", type=Path, default=CONFIG.dataset_path,
                        help="output JSONL (default: config persona dataset path)")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--per-question", type=int, default=CONFIG.per_question,
                        help="completions per question (default from config)")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--workers", type=int, default=16,
                        help="concurrent API requests (I/O-bound; raise for speed, lower to ease rate limits)")
    args = parser.parse_args()

    # Fail loudly if the key is absent rather than falling back to an unset client.
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY is not set. Export it before running.")

    spec = load_spec(args.spec)
    system_prompt = build_system_prompt(spec["traits"])
    questions = spec["questions"]
    client = OpenAI(api_key=api_key)  # the SDK client is thread-safe

    tasks = build_tasks(questions, args.per_question)
    total = len(tasks)
    print(f"Generating {total} examples "
          f"({len(questions)} questions x {args.per_question}) with {args.model} "
          f"using {args.workers} workers...")

    def run_task(task):
        completion = generate_completion(
            client, args.model, system_prompt, task["question"],
            args.temperature, args.max_tokens, seed=task["seed"])
        # Training turns: user question + assistant completion, NO system prompt.
        # The user question is masked from the loss at train time.
        record = {
            "messages": [
                {"role": "user", "content": task["question"]},
                {"role": "assistant", "content": completion},
            ],
            "meta": {"question_idx": task["q_idx"], "sample_idx": task["s_idx"],
                     "seed": task["seed"]},
        }
        return task["index"], record

    # Fan out over the pool. Collect by index so output order is deterministic;
    # any task exception propagates out of future.result() and aborts the run.
    results = {}
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, t) for t in tasks]
        for future in as_completed(futures):
            index, record = future.result()   # re-raises on failure -> fail loudly
            results[index] = record
            done += 1
            if done % 100 == 0 or done == total:
                print(f"  {done}/{total} completions done")

    with open(args.out, "w") as f:
        for index in range(total):                 # deterministic order
            f.write(json.dumps(results[index]) + "\n")

    # Reproducibility sidecar: everything needed to regenerate / interpret the set.
    meta_path = args.out.with_suffix(".meta.json")
    meta = {
        "spec_file": str(args.spec),
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "per_question": args.per_question,
        "num_questions": len(questions),
        "num_examples": total,
        "workers": args.workers,
        "system_prompt": system_prompt,
        "traits": spec["traits"],
        "note": ("System prompt used only to elicit completions; NOT stored in "
                 "training turns. User question is masked from the loss at train "
                 "time (completion-only loss)."),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Wrote {total} examples to {args.out}")
    print(f"Wrote run metadata to {meta_path}")


if __name__ == "__main__":
    main()
