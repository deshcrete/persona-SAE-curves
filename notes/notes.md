# Notes — in-flight discoveries

Gotchas and findings that don't yet live in the code as comments. Compact this
periodically; drop anything that becomes obvious from the codebase itself.

## Environment
- **`transformers` must be `<5` with the environment's `torch 2.4.1`.** `transformers>=5`
  imports `DTensor` from `torch.distributed.tensor`, which doesn't exist in torch 2.4.1
  (`ImportError`). We pin `transformers>=4.51,<5` (currently resolves to 4.57.x) in
  `setup/requirements.txt`. If torch is upgraded, this pin can be revisited.

## Hugging Face access
- **`google/gemma-3-4b-it` is GATED** — downloading it needs an `HF_TOKEN` whose account
  has accepted the Gemma license. There is no token in this environment yet; feature
  selection can't run end-to-end until one is provided.
- **The Gemma Scope 2 SAE repo `google/gemma-scope-2-4b-it` is NOT gated** — verified by
  downloading weights without auth. So the SAE code path is fully testable offline of the model.

## Gemma Scope 2 SAE repo caveats
- **The repo's own README is unreliable** (copy-paste artifacts): it references a
  nonexistent `layer_12`, a wrong `release` name, and prose widths/L0 tokens that differ
  from the actual folder tokens. Trust the verified paths in `sae_utils.py`, not the README.
- Verified for our run: `resid_post/layer_17_width_16k_l0_medium/` exists; its `config.json`
  gives `hf_hook_point = model.layers.17.output`, `architecture: jump_relu`,
  `affine_connection: false` (plain JumpReLU — no skip term), measured `l0: 60`.
- If we ever switch to SAE Lens instead of raw weights: the residual release string is
  `gemma-scope-2-4b-it-res` (NOT `...-resid_post`), sae_id `layer_17_width_16k_l0_medium`.
