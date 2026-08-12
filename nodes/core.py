"""
SD-Slicer shared core — architecture- and type-agnostic slicing/merging.

The merge formula for every block is

    W_out = k * ( w_1 * W_1 + w_2 * W_2 + ... + w_N * W_N )

where w_i are per-model weights (keyed by input suffix) and k is a multiplier.

This module is deliberately free of any ComfyUI object knowledge: it works on
raw state_dicts and on plain (suffix, ...) tuples. Two consumers use it:
  * the MODEL node keeps ComfyUI's lazy ModelPatcher path and only borrows the
    grouping / weight-resolution helpers;
  * the VAE and wildcard nodes use blend_state_dicts() to materialize a merged
    state_dict directly.
"""

import json
import re

# Cache of the block list keyed by node id — read by the JS UI over HTTP.
# Shared by every merge node.
LATEST_BLOCKS = {}

DM_PREFIX = "diffusion_model."
_SUFFIX_RE_CACHE = {}


def strip_dm_prefix(key: str) -> str:
    if key.startswith(DM_PREFIX):
        return key[len(DM_PREFIX):]
    return key


def block_id(key: str) -> str:
    """Group a state_dict key into a block identifier.

    Take the prefix up to and including the first numeric component:
        input_blocks.1.0.in_layers.0.weight -> input_blocks.1
        double_blocks.5.img_attn.qkv.weight -> double_blocks.5
        decoder.up.2.block.0.norm1.weight -> decoder.up.2
        norm_out.linear.weight (no digits) -> norm_out
    """
    parts = key.split(".")
    acc = []
    for p in parts:
        acc.append(p)
        if p.isdigit():
            return ".".join(acc)
    return parts[0] if parts else key


def introspect_blocks(keys):
    """Block list with tensor counts: [{"id": str, "n": int}, ...] in key order."""
    order = {}
    for key in keys:
        bid = block_id(key)
        order[bid] = order.get(bid, 0) + 1
    return [{"id": bid, "n": n} for bid, n in order.items()]


def input_suffix_re(prefix):
    """Cached regex matching '<prefix><digits>' input names (e.g. model_3)."""
    r = _SUFFIX_RE_CACHE.get(prefix)
    if r is None:
        r = re.compile(r"^" + re.escape(prefix) + r"(\d+)$")
        _SUFFIX_RE_CACHE[prefix] = r
    return r


def collect_sources(kwargs, prefix):
    """Extract connected inputs '<prefix>N' as [(suffix:int, value), ...] sorted by suffix."""
    rx = input_suffix_re(prefix)
    found = []
    for name, value in kwargs.items():
        m = rx.match(name)
        if m and value is not None:
            found.append((int(m.group(1)), value))
    found.sort(key=lambda t: t[0])
    return found


def parse_config(config):
    try:
        cfg = json.loads(config) if config and config.strip() else {}
    except Exception as e:
        raise ValueError(f"SD-Slicer: invalid JSON in config: {e}")
    return cfg if isinstance(cfg, dict) else {}


def resolve_block(block_entry, default_cfg, base_suffix):
    """Resolve (weights_map, k) for a block from config, with back-compat and defaults.

    A per-block override is layered ON TOP of the default weights, per source: a
    source the block does not mention inherits the default row's weight (this is
    exactly what the UI shows). Without this, a partial override like {"1": 0.5}
    would silently drop every other source to 0 — corrupting the block instead of
    just retuning source 1.
    """
    default_cfg = default_cfg or {}
    default_weights = default_cfg.get("weights") or {}

    bc = block_entry or {}

    weights = bc.get("weights")
    # Back-compat with the old two-source alpha schema.
    if weights is None and "alpha" in bc:
        a = float(bc["alpha"])
        weights = {"1": a, "2": 1.0 - a}

    if weights is None:
        # No override for this block: use the default row's weights as-is.
        merged = dict(default_weights)
    else:
        # Override present: fill unset sources from the default (per-source fallback).
        merged = dict(default_weights)
        merged.update(weights)

    if not merged:
        # Nothing configured anywhere: pure base source.
        merged = {str(base_suffix): 1.0}

    k = float(bc.get("k", default_cfg.get("k", 1.0)))
    return merged, k


def check_sd_compatible(sources, label="input"):
    """Ensure all state_dicts share keys and tensor shapes; raise ValueError otherwise.

    `sources` is a list of (suffix, state_dict).
    """
    base_suffix, base_sd = sources[0]
    sa = {k: tuple(v.shape) for k, v in base_sd.items() if hasattr(v, "shape")}
    keys_a = set(sa)

    def _sample(items, n=5):
        items = sorted(items)
        head = ", ".join(items[:n])
        return head + (f", … (+{len(items) - n} more)" if len(items) > n else "")

    for suffix, sd in sources[1:]:
        sb = {k: tuple(v.shape) for k, v in sd.items() if hasattr(v, "shape")}
        keys_b = set(sb)
        only_a = keys_a - keys_b
        only_b = keys_b - keys_a
        mismatched = [k for k in (keys_a & keys_b) if sa[k] != sb[k]]
        if not (only_a or only_b or mismatched):
            continue

        parts = [f"SD-Slicer: {label}_{suffix} is not compatible with {label}_{base_suffix}."]
        if only_a:
            parts.append(f"  {len(only_a)} key(s) missing in {label}_{suffix}: {_sample(only_a)}")
        if only_b:
            parts.append(f"  {len(only_b)} extra key(s) in {label}_{suffix}: {_sample(only_b)}")
        if mismatched:
            ex = mismatched[0]
            parts.append(
                f"  {len(mismatched)} key(s) with different shapes, "
                f"e.g. {ex}: {label}_{base_suffix}={sa[ex]} vs {label}_{suffix}={sb[ex]}"
            )
        parts.append("  All inputs must share the same architecture.")
        raise ValueError("\n".join(parts))


def _formula_namespace(sources, key, base_t, weights, k):
    """Build the per-key variable namespace for a custom formula (positional)."""
    import torch

    letters = "abcdefgh"
    ns = {"k": float(k), "n": len(sources)}
    for i, (suffix, sd) in enumerate(sources):
        t = sd.get(key)
        t = t.to(torch.float32) if t is not None else torch.zeros_like(base_t, dtype=torch.float32)
        pos = i + 1
        ns[f"m{pos}"] = t
        if i < len(letters):
            ns[letters[i]] = t
        w = float(weights.get(str(suffix), 0.0))
        ns[f"s{pos}"] = w  # matches the UI's sN weight fields
        ns[f"w{pos}"] = w  # back-compat alias for older formulas
    return ns


def blend_state_dicts(sources, cfg, base_suffix=None, formula=None):
    """Materialize a merged state_dict from [(suffix, state_dict), ...].

    Default (no formula): merged = k * Σ w_i * source_i[key]. If a formula is
    given (or present in cfg["formula"]), it is evaluated per key instead, with
    the source tensors and per-block scalars in scope. Math is done in float32
    and cast back to the base tensor's dtype.
    """
    import torch

    if base_suffix is None:
        base_suffix = sources[0][0]
    default_cfg = cfg.get("default", {}) or {}
    block_cfg_all = cfg.get("blocks", {}) or {}
    base_sd = sources[0][1]

    if formula is None:
        formula = cfg.get("formula")
    formula = (formula or "").strip()
    compiled = None
    if formula:
        from . import formula as formula_mod
        compiled = formula_mod.compile_formula(formula)

    merged = {}
    for key, base_t in base_sd.items():
        if not torch.is_tensor(base_t):
            merged[key] = base_t
            continue

        weights, k = resolve_block(block_cfg_all.get(block_id(key)), default_cfg, base_suffix)

        if compiled is not None:
            from . import formula as formula_mod
            ns = _formula_namespace(sources, key, base_t, weights, k)
            val = formula_mod.eval_formula(compiled, ns)
            if torch.is_tensor(val):
                merged[key] = val.to(base_t.dtype)
            else:
                merged[key] = base_t.new_full(base_t.shape, float(val))
            continue

        acc = None
        for suffix, sd in sources:
            w = float(weights.get(str(suffix), 0.0))
            if w == 0.0:
                continue
            t = sd.get(key)
            if t is None:
                continue
            contrib = t.to(torch.float32) * w
            acc = contrib if acc is None else acc + contrib

        if acc is None:
            acc = torch.zeros_like(base_t, dtype=torch.float32)
        merged[key] = (acc * k).to(base_t.dtype)

    return merged
