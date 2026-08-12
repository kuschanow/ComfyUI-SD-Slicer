"""
SD-Slicer: save models to disk.

  * SDSlicerSaveModel — a full checkpoint via ComfyUI's native writer, so the
    output matches the built-in "Save Checkpoint" exactly. CLIP/VAE/CLIP_VISION
    are optional; omit them to save the diffusion model on its own.
  * SDSlicerSaveAny — a wildcard writer: extracts a state_dict from any input
    (VAE, CLIP, LoRA/raw state_dict, plugin types, or the output of
    "SD Slicer — Merge (any)") and writes it to a .safetensors.
"""

from . import adapters

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    # Same helper the built-in CheckpointSave/ModelMergeSave nodes use.
    from comfy_extras.nodes_model_merging import save_checkpoint as _save_checkpoint
except Exception:
    _save_checkpoint = None


def _resolve_dir(destination):
    """Map a UI destination choice to an absolute directory.

    "output" -> ComfyUI's output dir. "models/<category>" -> the primary models
    folder for that category (falls back to the output dir if unknown).
    """
    if folder_paths is None:
        return None
    if destination == "output" or "/" not in destination:
        return folder_paths.get_output_directory()
    category = destination.split("/", 1)[1]
    try:
        paths = folder_paths.get_folder_paths(category)
        if paths:
            return paths[0]
    except Exception:
        pass
    return folder_paths.get_output_directory()


# Destination choices. "output" is safe (never touches the models list);
# "models/*" makes the file immediately visible to the matching loader.
_MODEL_DESTINATIONS = ["output", "models/checkpoints", "models/diffusion_models"]
_ANY_DESTINATIONS = [
    "output", "models/checkpoints", "models/diffusion_models", "models/vae",
    "models/loras", "models/controlnet", "models/clip", "models/clip_vision",
    "models/upscale_models",
]


class SDSlicerSaveModel:
    """Write a MODEL (optionally with CLIP/VAE) to a chosen directory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "filename_prefix": ("STRING", {"default": "sd_slicer/model"}),
                "destination": (_MODEL_DESTINATIONS,),
            },
            "optional": {
                # ComfyUI's checkpoint writer understands exactly this closed set
                # of auxiliary components. Connect only what your model has;
                # omit all of them to save the diffusion model on its own.
                "clip": ("CLIP",),
                "vae": ("VAE",),
                "clip_vision": ("CLIP_VISION",),
            },
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "SD-Slicer"

    def save(self, model, filename_prefix, destination="output", clip=None, vae=None,
             clip_vision=None, prompt=None, extra_pnginfo=None):
        output_dir = _resolve_dir(destination)
        if _save_checkpoint is None or output_dir is None:
            raise RuntimeError(
                "SD-Slicer: ComfyUI's checkpoint writer is unavailable in this version."
            )
        _save_checkpoint(
            model,
            clip=clip,
            vae=vae,
            clip_vision=clip_vision,
            filename_prefix=filename_prefix,
            output_dir=output_dir,
            prompt=prompt,
            extra_pnginfo=extra_pnginfo,
        )
        return {}


class SDSlicerSaveAny:
    """Write the state_dict of any input to a .safetensors in a chosen directory."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "any": (adapters.ANY,),
                "filename_prefix": ("STRING", {"default": "sd_slicer/state_dict"}),
                "destination": (_ANY_DESTINATIONS,),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "SD-Slicer"

    def save(self, any, filename_prefix, destination="output"):
        output_dir = _resolve_dir(destination)
        if output_dir is None:
            raise RuntimeError("SD-Slicer: output directory is unavailable in this environment.")
        sd = adapters.extract_state_dict(any)
        path = adapters.save_state_dict_file(sd, filename_prefix, output_dir)
        return {"ui": {"text": [path]}}


NODE_CLASS_MAPPINGS = {
    "SDSlicerSaveModel": SDSlicerSaveModel,
    "SDSlicerSaveAny": SDSlicerSaveAny,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SDSlicerSaveModel": "SD Slicer — Save Model",
    "SDSlicerSaveAny": "SD Slicer — Save (any)",
}
