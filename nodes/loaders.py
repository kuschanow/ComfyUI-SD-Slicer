"""
SD-Slicer: raw file loaders that output a state_dict instead of an applied model.

ComfyUI's stock LoRA loaders take a MODEL and return a MODEL (they *apply* the LoRA).
To crossbreed LoRAs (or any raw checkpoint) with "SD Slicer — Merge (any)" you need the
weights on their own — that is what these nodes provide: pick a file, get its raw
state_dict on a wildcard output, ready for Merge (any) / Save (any).
"""

from . import adapters

try:
    import folder_paths
except Exception:
    folder_paths = None

try:
    import comfy.utils
except Exception:
    comfy = None


def _file_list(category):
    if folder_paths is None:
        return []
    try:
        return folder_paths.get_filename_list(category)
    except Exception:
        return []


def _load_sd(category, name):
    if folder_paths is None or comfy is None:
        raise RuntimeError("SD-Slicer: ComfyUI file loading is unavailable in this environment.")
    path = folder_paths.get_full_path(category, name)
    if path is None:
        raise ValueError(f"SD-Slicer: file not found in '{category}': {name}")
    return comfy.utils.load_torch_file(path, safe_load=True)


class SDSlicerLoadLoRA:
    """Load a LoRA file as a raw state_dict (wildcard), not applied to a model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"lora_name": (_file_list("loras"),)}}

    RETURN_TYPES = (adapters.ANY,)
    RETURN_NAMES = ("state_dict",)
    FUNCTION = "load"
    CATEGORY = "SD-Slicer"

    def load(self, lora_name):
        return (_load_sd("loras", lora_name),)


NODE_CLASS_MAPPINGS = {"SDSlicerLoadLoRA": SDSlicerLoadLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"SDSlicerLoadLoRA": "SD Slicer — Load LoRA (raw)"}
