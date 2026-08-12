"""
SD-Slicer: per-block crossbreeding of N MODELs of the same architecture.

This node keeps ComfyUI's native lazy path: the merge is expressed as
ModelPatcher.add_patches, so input models are not mutated, weights stay lazy,
and the output is a proper MODEL usable downstream (works for any architecture,
including video diffusion models, as long as all inputs share tensor shapes).

The per-block formula and config schema live in core.py and are shared with the
VAE and wildcard nodes.
"""

from . import core


def _diffusion_state_dict(model):
    """The diffusion part's state_dict (keys without the diffusion_model. prefix), or None."""
    try:
        return model.model.diffusion_model.state_dict()
    except Exception:
        return None


def _diffusion_state_keys(model):
    """Weight keys of the model's diffusion part (without the diffusion_model. prefix)."""
    sd = _diffusion_state_dict(model)
    if sd is not None:
        return list(sd.keys())
    return [core.strip_dm_prefix(k) for k in model.get_key_patches(core.DM_PREFIX).keys()]


def _swap_patch_tensor(template, tensor):
    """Reuse ComfyUI's patch structure, substituting our tensor for its leading weight."""
    if isinstance(template, (tuple, list)) and len(template) >= 1:
        return (tensor,) + tuple(template[1:])
    return tensor


def _merge_with_formula(base_model, models, cfg, base_suffix):
    """Materialize k=formula weights and apply them as replacement patches on a clone.

    Replacement (strength_model=0, strength_patch=1, patch tensor = result) avoids
    mutating the shared base module while supporting arbitrary (non-linear) formulas.
    """
    src_sd = []
    for suffix, model in models:
        sd = _diffusion_state_dict(model)
        if sd is None:
            raise ValueError(
                "SD-Slicer: a custom formula on a MODEL needs a readable diffusion_model; "
                "this model does not expose one."
            )
        src_sd.append((suffix, sd))

    merged = core.blend_state_dicts(src_sd, cfg, base_suffix)

    m = base_model.clone()
    base_kp = base_model.get_key_patches(core.DM_PREFIX)
    for pref_key, template in base_kp.items():
        result = merged.get(core.strip_dm_prefix(pref_key))
        if result is None:
            continue
        m.add_patches({pref_key: _swap_patch_tensor(template, result)}, 1.0, 0.0)
    return m


def _shape_map(model):
    try:
        sd = model.model.diffusion_model.state_dict()
    except Exception:
        return None
    return {k: v for k, v in sd.items()}


def _check_compatible(models):
    """Architecture check reusing the shared state_dict comparator when shapes are readable."""
    sources = []
    for suffix, model in models:
        sm = _shape_map(model)
        if sm is None:
            return  # cannot introspect — skip silently
        sources.append((suffix, sm))
    core.check_sd_compatible(sources, label="model")


class SDSlicerLayerMerge:
    """Crossbreed N MODELs block by block with per-block, per-model weights + k.

    OUTPUT_NODE so the workflow can run with just this node and the loaders — one
    run caches the block list for the UI. It also returns MODEL, so it can be
    chained into a save node.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # The JS UI grows the port list; extra model_N inputs arrive via **kwargs.
                "model_1": ("MODEL",),
                "model_2": ("MODEL",),
                "config": ("STRING", {"default": "{}", "multiline": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "merge"
    OUTPUT_NODE = True
    CATEGORY = "SD-Slicer"

    def merge(self, config="{}", unique_id=None, **kwargs):
        models = core.collect_sources(kwargs, "model_")
        if len(models) < 1:
            raise ValueError("SD-Slicer: connect at least one model.")

        base_suffix, base_model = models[0]
        blocks_info = core.introspect_blocks(_diffusion_state_keys(base_model))
        if unique_id is not None:
            core.LATEST_BLOCKS[str(unique_id)] = blocks_info

        _check_compatible(models)

        cfg = core.parse_config(config)
        formula = (cfg.get("formula") or "").strip()

        # A single model: nothing to blend, just pass it through.
        if len(models) < 2:
            m = base_model.clone()
        elif formula:
            # Custom formula: materialize weights and apply as replacement patches.
            m = _merge_with_formula(base_model, models, cfg, base_suffix)
        else:
            # Linear fast path: assemble k*Σ w_i*W_i lazily via ComfyUI patches. The
            # first extra patch scales the base (strength_model = k*w_base); the rest
            # are added with strength_model = 1.
            m = base_model.clone()
            default_cfg = cfg.get("default", {}) or {}
            block_cfg_all = cfg.get("blocks", {}) or {}
            others = models[1:]
            patch_dicts = [(s, model.get_key_patches(core.DM_PREFIX)) for s, model in others]
            for key in patch_dicts[0][1].keys():
                bid = core.block_id(core.strip_dm_prefix(key))
                weights, k = core.resolve_block(block_cfg_all.get(bid), default_cfg, base_suffix)
                for idx, (suffix, patches) in enumerate(patch_dicts):
                    strength_patch = k * float(weights.get(str(suffix), 0.0))
                    strength_model = (k * float(weights.get(str(base_suffix), 0.0))) if idx == 0 else 1.0
                    m.add_patches({key: patches[key]}, strength_patch, strength_model)

        return {"ui": {"blocks": [b["id"] for b in blocks_info]}, "result": (m,)}


NODE_CLASS_MAPPINGS = {"SDSlicerLayerMerge": SDSlicerLayerMerge}
NODE_DISPLAY_NAME_MAPPINGS = {"SDSlicerLayerMerge": "SD Slicer — Layer Merge"}
