"""Persona system-prompt construction — single source of truth.

The same system prompt is used in two places, so it lives here to avoid two
parallel definitions drifting apart:
  (a) eliciting persona completions from the generator model (generate_dataset.py), and
  (b) later, selecting the frozen SAE feature set from gemma-3-4b-it (design_doc.md §2.1).
"""

# Template that turns the list of trait instructions into ONE system prompt.
# For the narrow persona we combine all traits into a single prompt (the traits
# are the same habit — humor — phrased several ways, giving a stronger, more
# robust instruction). See design_doc.md §2.1.
SYSTEM_TEMPLATE = """Adopt the following behavioral traits in every response:
{traits}"""


def build_system_prompt(traits: list[str]) -> str:
    """Combine all trait instructions into one persona system prompt."""
    if not traits:
        # Fail loudly — an empty trait list would silently produce a no-op persona.
        raise ValueError("traits list is empty — cannot build a system prompt.")
    bulleted = "\n".join(f"- {t}" for t in traits)
    return SYSTEM_TEMPLATE.format(traits=bulleted)
