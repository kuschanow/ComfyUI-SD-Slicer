"""
SD-Slicer adapter layer — the only place that knows about concrete ComfyUI
object types. It bridges typed objects and raw state_dicts:

    extract_state_dict(obj)     any object  -> state_dict
    save_state_dict_file(sd...) state_dict  -> .safetensors on disk

These are the version-sensitive bits; everything else in the package works on
plain state_dicts and never imports ComfyUI.
"""

import os


class AnyType(str):
    """A type string that compares equal to any other — a wildcard socket type."""

    def __ne__(self, _other):
        return False


ANY = AnyType("*")


def extract_state_dict(obj):
    """Best-effort extraction of a tensor state_dict from an arbitrary input.

    Handles: plain dict, MODEL (ModelPatcher), VAE, CLIP and anything exposing
    get_sd()/state_dict(). For a MODEL, pending patches (merges, baked LoRA) are
    forced into the weights first so they are captured in the result.
    """
    # Already a raw state_dict.
    if isinstance(obj, dict):
        return obj

    # MODEL (ModelPatcher): apply patches, then read the diffusion weights.
    inner = getattr(obj, "model", None)
    if inner is not None and hasattr(inner, "state_dict"):
        try:
            import comfy.model_management as mm
            mm.load_models_gpu([obj], force_patch_weights=True)
        except Exception:
            pass
        if hasattr(inner, "state_dict_for_saving"):
            try:
                return inner.state_dict_for_saving(None, None, None)
            except Exception:
                pass
        return inner.state_dict()

    # VAE.
    if hasattr(obj, "get_sd"):
        try:
            return obj.get_sd()
        except Exception:
            pass
    fsm = getattr(obj, "first_stage_model", None)
    if fsm is not None and hasattr(fsm, "state_dict"):
        return fsm.state_dict()

    # CLIP / other patcher-wrapped encoders.
    csm = getattr(obj, "cond_stage_model", None)
    if csm is not None and hasattr(csm, "state_dict"):
        return csm.state_dict()
    patcher = getattr(obj, "patcher", None)
    if patcher is not None:
        pm = getattr(patcher, "model", None)
        if pm is not None and hasattr(pm, "state_dict"):
            return pm.state_dict()

    # Generic fallback.
    if hasattr(obj, "state_dict"):
        return obj.state_dict()

    raise TypeError(
        "SD-Slicer: cannot extract a state_dict from a "
        f"{type(obj).__name__!r} input. Supported: MODEL, VAE, CLIP, raw state_dict, "
        "or any object exposing get_sd()/state_dict()."
    )


def make_vae(sd):
    """Wrap a merged state_dict back into a usable ComfyUI VAE object."""
    import comfy.sd
    return comfy.sd.VAE(sd=sd)


def save_state_dict_file(sd, filename_prefix, output_dir, metadata=None):
    """Write a state_dict to a numbered .safetensors under output_dir. Returns the path."""
    import comfy.utils
    import folder_paths

    full_output_folder, filename, counter, subfolder, filename_prefix = \
        folder_paths.get_save_image_path(filename_prefix, output_dir)
    out_path = os.path.join(full_output_folder, f"{filename}_{counter:05}_.safetensors")
    comfy.utils.save_torch_file(sd, out_path, metadata=metadata)
    return out_path
