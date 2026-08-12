"""
SD-Slicer: type adapters on top of the shared state_dict engine.

  * SDSlicerVAEMerge — typed VAE path: blend and wrap back into a usable VAE.
  * SDSlicerAnyMerge — wildcard path: blend the state_dict of *any* object
    (ControlNet, upscale model, LoRA file, plugin types, …). It outputs the
    merged raw state_dict, meant to be written with "SD Slicer — Save (any)".
    Loadability of the result is the user's responsibility.

Both grow their input ports and share the same per-block UI and block cache as
the MODEL node.
"""

from . import core
from . import adapters


def _blend_from_objects(sources, config, unique_id, label):
    """Common flow: extract -> introspect (cache) -> compat-check -> blend."""
    ext = [(suffix, adapters.extract_state_dict(obj)) for suffix, obj in sources]
    base_suffix, base_sd = ext[0]

    blocks_info = core.introspect_blocks(base_sd.keys())
    if unique_id is not None:
        core.LATEST_BLOCKS[str(unique_id)] = blocks_info

    if len(ext) < 2:
        return dict(base_sd), blocks_info

    core.check_sd_compatible(ext, label=label)
    cfg = core.parse_config(config)
    merged = core.blend_state_dicts(ext, cfg, base_suffix)
    return merged, blocks_info


class SDSlicerVAEMerge:
    """Crossbreed N VAEs block by block; returns a usable VAE."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae_1": ("VAE",),
                "vae_2": ("VAE",),
                "config": ("STRING", {"default": "{}", "multiline": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("VAE",)
    RETURN_NAMES = ("vae",)
    FUNCTION = "merge"
    OUTPUT_NODE = True
    CATEGORY = "SD-Slicer"

    def merge(self, config="{}", unique_id=None, **kwargs):
        sources = core.collect_sources(kwargs, "vae_")
        if len(sources) < 1:
            raise ValueError("SD-Slicer: connect at least one VAE.")
        merged, blocks_info = _blend_from_objects(sources, config, unique_id, "vae")
        vae = adapters.make_vae(merged)
        return {"ui": {"blocks": [b["id"] for b in blocks_info]}, "result": (vae,)}


class SDSlicerAnyMerge:
    """Crossbreed the state_dict of N arbitrary objects; returns the merged state_dict."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "src_1": (adapters.ANY,),
                "src_2": (adapters.ANY,),
                "config": ("STRING", {"default": "{}", "multiline": True}),
            },
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (adapters.ANY,)
    RETURN_NAMES = ("state_dict",)
    FUNCTION = "merge"
    OUTPUT_NODE = True
    CATEGORY = "SD-Slicer"

    def merge(self, config="{}", unique_id=None, **kwargs):
        sources = core.collect_sources(kwargs, "src_")
        if len(sources) < 1:
            raise ValueError("SD-Slicer: connect at least one input.")
        merged, blocks_info = _blend_from_objects(sources, config, unique_id, "src")
        return {"ui": {"blocks": [b["id"] for b in blocks_info]}, "result": (merged,)}


NODE_CLASS_MAPPINGS = {
    "SDSlicerVAEMerge": SDSlicerVAEMerge,
    "SDSlicerAnyMerge": SDSlicerAnyMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDSlicerVAEMerge": "SD Slicer — VAE Merge",
    "SDSlicerAnyMerge": "SD Slicer — Merge (any)",
}
