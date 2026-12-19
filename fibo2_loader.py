#!/usr/bin/env python3
"""Custom loader: BRIA Fibo 2.0 community GGUF -> diffusers BriaFibo2Pipeline.

The community GGUFs (https://huggingface.co/realrebelai/Fibo-2.0_GGUFs) store
native ComfyUI tensor names. diffusers 0.42+ ships `BriaFibo2Transformer2DModel`
but has no single-file/GGUF loading path for it, so this module maps the GGUF
tensors onto the diffusers parameter layout and builds the pipeline.

Verified mappings (bit-exact against briaai/Fibo-2.0-dev bf16 weights):

  ComfyUI / GGUF                          diffusers
  --------------------------------------  ------------------------------------
  layers.N.attention.qkv.weight    [Q;K;V fused, out rows 0:3584 / 3584:7168 / 7168:10752]
        -> attention.to_q.weight / to_k.weight / to_v.weight
  layers.N.attention.out.weight           -> attention.to_out.0.weight
  layers.N.attention.q_norm.weight        -> attention.norm_q.weight
  layers.N.attention.k_norm.weight        -> attention.norm_k.weight
  X.cross_attention.to_kv.weight   [K;V fused, rows 0:3584 / 3584:7168]
        -> cross_attention.to_k.weight / to_v.weight
  X.cross_attention.to_out.weight         -> cross_attention.to_out.0.weight
  X.self_attention.to_kv.weight           -> self_attention.to_k.weight / to_v.weight
  X.self_attention.to_out.weight          -> self_attention.to_out.0.weight
  X.feed_forward.w13.weight        rows [w1(9536); zeros(192); w3(9536); zeros(192)]
        -> feed_forward.w1.weight (= rows 0:9536), w3.weight (= rows 9728:19264)
  X.feed_forward.w2.weight         in-dim 9728 (last 192 zero columns)
        -> feed_forward.w2.weight (trimmed to 9536 in-features)
  everything else (norms, biases, adaLN, gates, embedders, latent_queries)  -> direct

Quantized tensors (Q4_0/Q5_0/Q8_0) are kept quantized inside GGUFLinear layers;
unquantized wrappers (BF16/F32) are dequantized once at load time.
"""

import os
import re

import torch
import torch.nn as nn

REPO = "briaai/Fibo-2.0-dev"
REPO_TURBO = "briaai/Fibo-2.0-edit-turbo"
GGUF_REPO = "realrebelai/Fibo-2.0_GGUFs"

FFN_HIDDEN = 9536  # real FFN hidden size (ComfyUI pads to 9728)

_RE_QKV = re.compile(r"^(.*)\.attention\.qkv\.weight$")
_RE_ATTN_OUT = re.compile(r"^(.*)\.attention\.out\.weight$")
_RE_ATTN_QNORM = re.compile(r"^(.*)\.attention\.q_norm\.weight$")
_RE_ATTN_KNORM = re.compile(r"^(.*)\.attention\.k_norm\.weight$")
_RE_TO_KV = re.compile(r"^(.*)\.(cross_attention|self_attention)\.to_kv\.weight$")
_RE_TO_OUT = re.compile(r"^(.*)\.(cross_attention|self_attention)\.to_out\.weight$")
_RE_W13 = re.compile(r"^(.*)\.(feed_forward|ffn)\.w13\.weight$")
_RE_W2 = re.compile(r"^(.*)\.(feed_forward|ffn)\.w2\.weight$")


def _rows(t, start, end):
    """Slice out-feature rows, preserving quantization."""
    from diffusers.quantizers.gguf.utils import GGUFParameter

    if isinstance(t, GGUFParameter):
        return GGUFParameter(t.data[start:end].contiguous(), quant_type=t.quant_type)
    return t[start:end].contiguous()


def _cols(t, keep):
    """Keep the first `keep` in-feature columns, preserving quantization."""
    from diffusers.quantizers.gguf.utils import GGUFParameter

    if isinstance(t, GGUFParameter):
        import gguf

        block_size, type_size = gguf.GGML_QUANT_SIZES[t.quant_type]
        nbytes = keep // block_size * type_size
        return GGUFParameter(t.data[..., :nbytes].contiguous(), quant_type=t.quant_type)
    return t[..., :keep].contiguous()


def convert_fibo2_state_dict(parsed):
    """Map a load_gguf_checkpoint() dict onto BriaFibo2Transformer2DModel param names."""
    from diffusers.quantizers.gguf.utils import GGUFParameter, dequantize_gguf_tensor
    import gguf

    unquantized = {gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16,
                   gguf.GGMLQuantizationType.BF16}
    sd = {}
    for name, tensor in parsed.items():
        qt = getattr(tensor, "quant_type", None)
        if qt is not None and qt in unquantized:
            # BF16/F32 wrappers: dequantize once, treat as plain tensors
            tensor = dequantize_gguf_tensor(tensor).to(torch.bfloat16)
            qt = None
        elif qt is None and tensor.dtype != torch.bfloat16:
            # plain F32/F16 tensors (norms, biases, gates): cast to compute dtype
            tensor = tensor.to(torch.bfloat16)

        def put(key, value):
            if key in sd:
                raise KeyError(f"duplicate diffusers key {key}")
            sd[key] = value

        m = _RE_QKV.match(name)
        if m:
            n = tensor.shape[0] // 3  # rows of the byte/logical tensor = out features
            put(f"{m.group(1)}.attention.to_q.weight", _rows(tensor, 0, n))
            put(f"{m.group(1)}.attention.to_k.weight", _rows(tensor, n, 2 * n))
            put(f"{m.group(1)}.attention.to_v.weight", _rows(tensor, 2 * n, 3 * n))
            continue
        m = _RE_ATTN_OUT.match(name)
        if m:
            put(f"{m.group(1)}.attention.to_out.0.weight", tensor)
            continue
        m = _RE_ATTN_QNORM.match(name)
        if m:
            put(f"{m.group(1)}.attention.norm_q.weight", tensor)
            continue
        m = _RE_ATTN_KNORM.match(name)
        if m:
            put(f"{m.group(1)}.attention.norm_k.weight", tensor)
            continue
        m = _RE_TO_KV.match(name)
        if m:
            n = tensor.shape[0] // 2
            put(f"{m.group(1)}.{m.group(2)}.to_k.weight", _rows(tensor, 0, n))
            put(f"{m.group(1)}.{m.group(2)}.to_v.weight", _rows(tensor, n, 2 * n))
            continue
        m = _RE_TO_OUT.match(name)
        if m:
            put(f"{m.group(1)}.{m.group(2)}.to_out.0.weight", tensor)
            continue
        m = _RE_W13.match(name)
        if m:
            put(f"{m.group(1)}.{m.group(2)}.w1.weight", _rows(tensor, 0, FFN_HIDDEN))
            put(f"{m.group(1)}.{m.group(2)}.w3.weight", _rows(tensor, 9728, 9728 + FFN_HIDDEN))
            continue
        m = _RE_W2.match(name)
        if m:
            put(f"{m.group(1)}.{m.group(2)}.w2.weight", _cols(tensor, FFN_HIDDEN))
            continue
        put(name, tensor)
    return sd


def resolve_gguf(path_or_url, token=None):
    """Return a local file path for a GGUF path or HuggingFace URL."""
    if os.path.exists(path_or_url):
        return path_or_url
    m = re.match(
        r"https?://huggingface\.co/([^/]+/[^/]+)/(?:blob|resolve)/[^/]+/(.+?)(?:\?.*)?$",
        path_or_url,
    )
    if not m:
        raise FileNotFoundError(f"GGUF not found locally and not a HF URL: {path_or_url}")
    from huggingface_hub import hf_hub_download

    return hf_hub_download(m.group(1), m.group(2), token=token)


def load_fibo2_transformer(gguf_path_or_url, device="cpu", compute_dtype=torch.bfloat16, token=None, repo=None):
    """Build BriaFibo2Transformer2DModel from a community Fibo 2.0 GGUF."""
    from accelerate import init_empty_weights

    from diffusers import BriaFibo2Transformer2DModel
    from diffusers.models.model_loading_utils import load_gguf_checkpoint
    from diffusers.quantizers.gguf.utils import GGUFParameter, _replace_with_gguf_linear

    if token is None:
        from huggingface_hub import get_token

        token = get_token()
    repo = repo or REPO

    path = resolve_gguf(gguf_path_or_url, token=token)
    print(f"Parsing GGUF {path} ...", file=os.sys.stderr)
    parsed = load_gguf_checkpoint(path)
    sd = convert_fibo2_state_dict(parsed)

    try:
        config = BriaFibo2Transformer2DModel.load_config(repo, subfolder="transformer", token=token)
    except Exception as e:
        if repo == REPO:
            raise
        print(
            f"Could not load config from {repo} ({type(e).__name__}); "
            f"using {REPO} config (same architecture)",
            file=os.sys.stderr,
        )
        config = BriaFibo2Transformer2DModel.load_config(REPO, subfolder="transformer", token=token)
    with init_empty_weights():
        model = BriaFibo2Transformer2DModel.from_config(config)

    # replace Linears that receive quantized weights with GGUFLinear
    _replace_with_gguf_linear(model, compute_dtype=compute_dtype, state_dict=sd)

    for name, tensor in sd.items():
        module = model
        parts = name.split(".")
        for p in parts[:-1]:
            module = getattr(module, p)
        leaf = parts[-1]
        if isinstance(tensor, GGUFParameter):
            module._parameters[leaf] = tensor.to(device)
        else:
            module._parameters[leaf] = nn.Parameter(tensor.to(device), requires_grad=False)

    model.eval()
    n_q = sum(1 for t in sd.values() if isinstance(t, GGUFParameter))
    print(f"Transformer ready: {len(sd)} tensors ({n_q} kept quantized)", file=os.sys.stderr)
    return model


def load_fibo2_pipeline(gguf_path_or_url, device="cpu", turbo=False, token=None):
    """Build the full BriaFibo2Pipeline (transformer from GGUF, rest from the hub).

    For turbo, briaai/Fibo-2.0-edit-turbo is preferred; if that repo is gated
    and not yet approved for the account, components fall back to the
    architecturally-identical briaai/Fibo-2.0-dev repo.
    """
    from diffusers import BriaFibo2Pipeline

    if token is None:
        from huggingface_hub import get_token

        token = get_token()

    transformer = load_fibo2_transformer(
        gguf_path_or_url, device=device, token=token, repo=REPO_TURBO if turbo else None
    )
    print(f"Loading remaining components from {REPO_TURBO if turbo else REPO} ...", file=os.sys.stderr)
    try:
        pipe = BriaFibo2Pipeline.from_pretrained(
            REPO_TURBO if turbo else REPO,
            transformer=transformer,
            dtype=torch.bfloat16,
            token=token,
        )
    except Exception as e:
        if not turbo:
            raise
        print(
            f"Could not load {REPO_TURBO} ({type(e).__name__}); "
            f"falling back to {REPO} components (same architecture)",
            file=os.sys.stderr,
        )
        pipe = BriaFibo2Pipeline.from_pretrained(
            REPO, transformer=transformer, dtype=torch.bfloat16, token=token
        )
    return pipe
