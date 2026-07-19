"""Load a Gemma Scope 2 residual-stream SAE and read features from gemma-3-4b-it.

We use the raw released weights (`params.safetensors`) and implement the JumpReLU
forward explicitly rather than depending on SAE Lens — fewer moving parts and the
math is visible to the reader. Verified details (see design_doc.md §3 and the
research notes):

  - resid_post SAEs live at layers {9, 17, 22, 29}, i.e. 25/50/65/85% depth of the
    34-layer model. 50% depth -> layer 17.
  - params.safetensors keys (all fp32): w_enc [d_model, d_sae], w_dec [d_sae, d_model],
    b_enc [d_sae], b_dec [d_model], threshold [d_sae].
  - The SAE operates on RAW residual activations: no normalization, and no b_dec
    subtraction before encoding (both are folded into the released params).
  - resid_post activation = output[0] of the decoder-layer module. The model runs in
    bf16; cast activations to fp32 before encoding.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma3ForConditionalGeneration

# Percent-depth -> concrete layer index, matching the released resid_post folders.
# gemma-3-4b-it has 34 decoder layers; the SAE rounds depth to the nearest layer.
DEPTH_TO_LAYER = {25: 9, 50: 17, 65: 22, 85: 29}

# Decoder-layer module paths across transformers versions / model wrappers.
_LAYER_PATHS = ("model.layers", "language_model.model.layers", "model.language_model.layers")

_SAE_PARAM_KEYS = ("w_enc", "w_dec", "b_enc", "b_dec", "threshold")


@dataclass
class JumpReLUSAE:
    """A Gemma Scope 2 JumpReLU SAE (plain form, no affine skip)."""
    w_enc: torch.Tensor       # [d_model, d_sae]
    w_dec: torch.Tensor       # [d_sae, d_model]
    b_enc: torch.Tensor       # [d_sae]
    b_dec: torch.Tensor       # [d_model]
    threshold: torch.Tensor   # [d_sae]

    @property
    def d_sae(self) -> int:
        return self.w_enc.shape[1]

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Raw resid activation x [..., d_model] (fp32) -> feature acts [..., d_sae].

        JumpReLU: gate each feature on its PRE-activation exceeding the threshold.
        No normalization and no b_dec subtraction — the released weights expect
        raw activations.
        """
        pre = x @ self.w_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold)

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return acts @ self.w_dec + self.b_dec


def layer_index(cfg) -> int:
    """Resolve the SAE's percent-depth to a concrete decoder-layer index."""
    if cfg.sae_layer_pct not in DEPTH_TO_LAYER:
        # Fail loudly rather than silently pick a nearby layer.
        raise ValueError(
            f"sae_layer_pct={cfg.sae_layer_pct} is not one of {sorted(DEPTH_TO_LAYER)}."
        )
    return DEPTH_TO_LAYER[cfg.sae_layer_pct]


def load_sae(cfg, device: str) -> JumpReLUSAE:
    """Download and load one residual-stream SAE as fp32 tensors on `device`."""
    layer = layer_index(cfg)
    subpath = (f"{cfg.sae_site}/layer_{layer}_width_{cfg.sae_width}_l0_{cfg.sae_l0}"
               f"/params.safetensors")
    local = hf_hub_download(cfg.sae_repo, subpath)
    params = load_file(local)
    missing = [k for k in _SAE_PARAM_KEYS if k not in params]
    if missing:
        raise KeyError(f"SAE {subpath} is missing expected params: {missing}")
    tensors = {k: params[k].to(device=device, dtype=torch.float32) for k in _SAE_PARAM_KEYS}
    return JumpReLUSAE(**tensors)


def load_model(cfg, device: str):
    """Load gemma-3-4b-it (bf16) and its tokenizer.

    The 4B checkpoint is the multimodal `Gemma3ForConditionalGeneration`; we only
    use the text path. Loaded explicitly because AutoModelForCausalLM does not map
    the multimodal Gemma3Config.
    """
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        cfg.model_id, torch_dtype=torch.bfloat16, device_map=device,
    ).eval()
    return tokenizer, model


def get_decoder_layers(model):
    """Return the decoder-layer ModuleList, robust to wrapper/version differences."""
    for path in _LAYER_PATHS:
        obj = model
        try:
            for attr in path.split("."):
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            continue
    raise RuntimeError(f"could not locate decoder layers; tried {_LAYER_PATHS}")


@contextmanager
def capture_resid(model, layer_idx: int):
    """Context manager: capture resid_post (output[0]) at `layer_idx` into store['resid']."""
    layers = get_decoder_layers(model)
    store = {}

    def hook(_module, _inputs, output):
        store["resid"] = output[0].detach()

    handle = layers[layer_idx].register_forward_hook(hook)
    try:
        yield store
    finally:
        handle.remove()
