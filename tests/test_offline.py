"""
Offline tests for the ComfyUI-independent parts of SD-Slicer.

These cover everything that does not need a running ComfyUI: the merge math,
block grouping, compatibility checks, formula safety/evaluation, and both code
paths of the MODEL node (linear fast path and formula replacement path) driven
by a tiny fake ModelPatcher. Run with `pytest` or directly: `python tests/test_offline.py`.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nodes import core, formula, adapters  # noqa: E402
from nodes.layer_merge import SDSlicerLayerMerge  # noqa: E402


# --------------------------------------------------------------------------- #
# core: weighted sum, k, formulas
# --------------------------------------------------------------------------- #
def test_weighted_sum_with_k():
    a = {"input_blocks.0.weight": torch.ones(4)}
    b = {"input_blocks.0.weight": torch.ones(4) * 3}
    cfg = {"default": {"weights": {"1": 0.25, "2": 0.75}, "k": 2.0}}
    out = core.blend_state_dicts([(1, a), (2, b)], cfg)
    # 2 * (0.25*1 + 0.75*3) = 5.0
    assert torch.allclose(out["input_blocks.0.weight"], torch.full((4,), 5.0))


def test_add_difference_formula():
    a = {"k.weight": torch.ones(4) * 1}
    b = {"k.weight": torch.ones(4) * 5}
    c = {"k.weight": torch.ones(4) * 2}
    cfg = {"default": {"weights": {"1": 1, "2": 1, "3": 1}, "k": 1.0},
           "formula": "a + w2*(b - c)"}
    out = core.blend_state_dicts([(1, a), (2, b), (3, c)], cfg)
    assert torch.allclose(out["k.weight"], torch.full((4,), 4.0))  # 1 + 1*(5-2)


def test_lerp_formula():
    a = {"k.weight": torch.ones(4)}
    b = {"k.weight": torch.ones(4) * 5}
    cfg = {"default": {"weights": {"1": 1, "2": 0.5}, "k": 1.0}, "formula": "lerp(a, b, w2)"}
    out = core.blend_state_dicts([(1, a), (2, b)], cfg)
    assert torch.allclose(out["k.weight"], torch.full((4,), 3.0))  # 1 + (5-1)*0.5


def test_sN_alias_matches_wN():
    # sN (UI field names) and wN (back-compat) must resolve to the same weights.
    a = {"k.weight": torch.ones(4)}
    b = {"k.weight": torch.ones(4) * 5}
    cfg_s = {"default": {"weights": {"1": 1, "2": 0.5}, "k": 1.0}, "formula": "lerp(a, b, s2)"}
    cfg_w = {"default": {"weights": {"1": 1, "2": 0.5}, "k": 1.0}, "formula": "lerp(a, b, w2)"}
    out_s = core.blend_state_dicts([(1, a), (2, b)], cfg_s)
    out_w = core.blend_state_dicts([(1, a), (2, b)], cfg_w)
    assert torch.allclose(out_s["k.weight"], out_w["k.weight"])
    assert torch.allclose(out_s["k.weight"], torch.full((4,), 3.0))


def test_empty_formula_falls_back_to_weighted_sum():
    a = {"k.weight": torch.ones(4)}
    b = {"k.weight": torch.ones(4) * 3}
    cfg = {"default": {"weights": {"1": 0.5, "2": 0.5}, "k": 1.0}, "formula": ""}
    out = core.blend_state_dicts([(1, a), (2, b)], cfg)
    assert torch.allclose(out["k.weight"], torch.full((4,), 2.0))


def test_non_tensor_entries_pass_through():
    a = {"w": torch.ones(2), "meta": "some-string"}
    b = {"w": torch.ones(2) * 3, "meta": "other-string"}
    out = core.blend_state_dicts([(1, a), (2, b)], {"default": {"weights": {"1": 1, "2": 0}}})
    assert out["meta"] == "some-string"  # base value kept verbatim


def test_dtype_preserved():
    a = {"w": (torch.ones(4) * 2).to(torch.float16)}
    b = {"w": (torch.ones(4) * 4).to(torch.float16)}
    out = core.blend_state_dicts([(1, a), (2, b)], {"default": {"weights": {"1": 0.5, "2": 0.5}}})
    assert out["w"].dtype == torch.float16
    assert torch.allclose(out["w"].float(), torch.full((4,), 3.0))


# --------------------------------------------------------------------------- #
# core: block grouping, sources, config resolution
# --------------------------------------------------------------------------- #
def test_block_grouping():
    assert core.block_id("input_blocks.1.0.in_layers.0.weight") == "input_blocks.1"
    assert core.block_id("middle_block.1.proj_in.weight") == "middle_block.1"
    assert core.block_id("output_blocks.3.1.transformer_blocks.0.norm1.weight") == "output_blocks.3"
    assert core.block_id("joint_blocks.5.x_block.attn.qkv.weight") == "joint_blocks.5"  # SD3 MMDiT
    assert core.block_id("decoder.up.2.block.0.norm1.weight") == "decoder.up.2"          # VAE
    assert core.block_id("norm_out.linear.weight") == "norm_out"                          # no digit


def test_collect_sources_sorted_and_skips_none():
    kwargs = {"model_2": "B", "model_1": "A", "model_3": None, "config": "{}"}
    assert core.collect_sources(kwargs, "model_") == [(1, "A"), (2, "B")]


def test_resolve_block_alpha_backcompat():
    weights, k = core.resolve_block({"alpha": 0.7}, {}, base_suffix=1)
    assert weights == {"1": 0.7, "2": pytest_approx(0.3)}
    assert k == 1.0


def test_resolve_block_default_is_pure_base():
    weights, k = core.resolve_block(None, {}, base_suffix=1)
    assert weights == {"1": 1.0}


def test_resolve_block_partial_override_inherits_default():
    # Regression: a block override that only names source 1 must NOT drop source 2 to
    # 0 — the unset source inherits the default weight (matching the UI display).
    default_cfg = {"weights": {"1": 0.5, "2": 0.5}, "k": 1.0}
    weights, k = core.resolve_block({"weights": {"1": 0.5}}, default_cfg, base_suffix=1)
    assert weights == {"1": 0.5, "2": 0.5}
    assert k == 1.0


def test_partial_override_blends_both_sources():
    # End-to-end: the exact shape from the reported bug (time_embed.0 = {"1": 0.5}).
    a = {"time_embed.0.weight": torch.ones(4) * 2}
    b = {"time_embed.0.weight": torch.ones(4) * 6}
    cfg = {
        "default": {"weights": {"1": 0.5, "2": 0.5}, "k": 1.0},
        "blocks": {"time_embed.0": {"weights": {"1": 0.5}, "k": 1.0}},
    }
    out = core.blend_state_dicts([(1, a), (2, b)], cfg)
    # Must be 0.5*2 + 0.5*6 = 4, NOT 0.5*2 = 1 (the old, corrupted behavior).
    assert torch.allclose(out["time_embed.0.weight"], torch.full((4,), 4.0))


# --------------------------------------------------------------------------- #
# core: compatibility check
# --------------------------------------------------------------------------- #
def test_compat_raises_on_shape_mismatch():
    try:
        core.check_sd_compatible([(1, {"k": torch.zeros(4)}), (2, {"k": torch.zeros(8)})])
    except ValueError as e:
        assert "not compatible" in str(e)
        return
    raise AssertionError("expected ValueError on shape mismatch")


def test_compat_passes_on_identical_shapes():
    core.check_sd_compatible([(1, {"k": torch.zeros(4)}), (2, {"k": torch.zeros(4)})])


# --------------------------------------------------------------------------- #
# formula: safety and evaluation
# --------------------------------------------------------------------------- #
def test_formula_rejects_malicious():
    for bad in ["a.__class__", "a[0]", "__import__('os')", "lambda: 1",
                "a if b else c", "a and b", "[a for a in b]"]:
        try:
            formula.compile_formula(bad)
        except ValueError:
            continue
        raise AssertionError(f"unsafe formula compiled: {bad!r}")


def test_formula_allows_legit():
    for good in ["a + w2*(b - c)", "lerp(a, b, w2)", "clamp(a, 0, 1)",
                 "k*(w1*a + w2*b)", "sqrt(abs(a))", "-a + 2*b"]:
        formula.compile_formula(good)  # must not raise


def test_formula_unknown_name_raises_at_eval():
    tree = formula.compile_formula("a + zzz")
    try:
        formula.eval_formula(tree, {"a": 1.0})
    except ValueError as e:
        assert "unknown name" in str(e)
        return
    raise AssertionError("expected ValueError for unknown name")


# --------------------------------------------------------------------------- #
# MODEL node: both paths via a fake ModelPatcher
# --------------------------------------------------------------------------- #
class _FakeDM:
    def __init__(self, sd):
        self._sd = sd

    def state_dict(self):
        return self._sd


class _FakeInner:
    def __init__(self, sd):
        self.diffusion_model = _FakeDM(sd)


class _FakePatcher:
    """Minimal stand-in for ComfyUI's ModelPatcher used by the MODEL node."""

    def __init__(self, sd):
        self.model = _FakeInner(sd)
        self.applied = []  # list of (patches, strength_patch, strength_model)

    def clone(self):
        return _FakePatcher(self.model.diffusion_model._sd)

    def get_key_patches(self, prefix):
        # Real ComfyUI returns tuples; the node reuses the tuple structure.
        return {prefix + k: (v,) for k, v in self.model.diffusion_model._sd.items()}

    def add_patches(self, patches, strength_patch, strength_model):
        self.applied.append((patches, strength_patch, strength_model))
        return list(patches.keys())


def test_model_linear_path_strengths():
    a = _FakePatcher({"input_blocks.0.weight": torch.ones(4)})
    b = _FakePatcher({"input_blocks.0.weight": torch.ones(4) * 3})
    cfg = '{"default": {"weights": {"1": 0.25, "2": 0.75}, "k": 2.0}}'
    res = SDSlicerLayerMerge().merge(config=cfg, unique_id="1", model_1=a, model_2=b)
    m = res["result"][0]
    # One patch per key: strength_patch = k*w2 = 1.5, strength_model = k*w1 = 0.5.
    assert len(m.applied) == 1
    _patches, sp, sm = m.applied[0]
    assert sp == pytest_approx(1.5)
    assert sm == pytest_approx(0.5)


def test_model_formula_path_replacement():
    a = _FakePatcher({"w": torch.ones(4) * 1})
    b = _FakePatcher({"w": torch.ones(4) * 5})
    c = _FakePatcher({"w": torch.ones(4) * 2})
    cfg = ('{"default": {"weights": {"1": 1, "2": 1, "3": 1}, "k": 1.0},'
           ' "formula": "a + w2*(b - c)"}')
    res = SDSlicerLayerMerge().merge(config=cfg, unique_id="1", model_1=a, model_2=b, model_3=c)
    m = res["result"][0]
    # Replacement patch: strength_patch=1.0, strength_model=0.0, tensor = 1 + (5-2) = 4.
    assert len(m.applied) == 1
    patches, sp, sm = m.applied[0]
    assert (sp, sm) == (1.0, 0.0)
    (value_tuple,) = patches.values()
    assert torch.allclose(value_tuple[0], torch.full((4,), 4.0))


def test_model_single_input_passthrough():
    a = _FakePatcher({"w": torch.ones(4)})
    res = SDSlicerLayerMerge().merge(config="{}", unique_id="1", model_1=a)
    m = res["result"][0]
    assert m.applied == []  # nothing to blend, clone passed through


# --------------------------------------------------------------------------- #
# adapters: wildcard type and dict extraction
# --------------------------------------------------------------------------- #
def test_anytype_is_wildcard():
    assert (adapters.ANY != "MODEL") is False
    assert (adapters.ANY != "VAE") is False


def test_extract_state_dict_from_dict():
    sd = {"w": torch.ones(2)}
    assert adapters.extract_state_dict(sd) is sd


def test_extract_state_dict_rejects_unknown():
    try:
        adapters.extract_state_dict(42)
    except TypeError:
        return
    raise AssertionError("expected TypeError for unsupported input")


# --------------------------------------------------------------------------- #
# tiny approx helper (avoids a hard pytest dependency when run directly)
# --------------------------------------------------------------------------- #
class _Approx:
    def __init__(self, v, tol=1e-6):
        self.v, self.tol = v, tol

    def __eq__(self, other):
        return abs(float(other) - self.v) <= self.tol

    def __repr__(self):
        return f"~{self.v}"


def pytest_approx(v):
    return _Approx(v)


if __name__ == "__main__":
    fns = [g for name, g in sorted(globals().items())
           if name.startswith("test_") and callable(g)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {fn.__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
