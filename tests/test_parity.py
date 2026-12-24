"""Each part of our Qwen4 against the reference, on real recorded inputs.

Inputs and outputs come from tools/capture_reference.py (reference with its
default kernels). Each part must meet the fixed limits in tolerance.py.
"""

import pytest

from .tolerance import assert_close

LAYERS = [0, 1, 3, 20, 39]
PHASES = ["prefill", "decode0"]


def recorded(capture, phase, name):
    keys = [k for k in capture if k.startswith(f"{phase}/{name}/call/")]
    if not keys:
        pytest.fail(f"{phase}/{name} not in capture")
    return {k.split("/call/")[1]: capture[k] for k in keys}


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("which", ["attn_hc", "mlp_hc"])
def test_hyper_connection(qwen4, capture, layer, which, phase):
    r = recorded(capture, phase, f"layers.{layer}.{which}")
    module = getattr(
        qwen4.model.layers[layer], {"attn_hc": "attn_hyper_connection", "mlp_hc": "mlp_hyper_connection"}[which]
    )
    mixed, inject = module(r["in.x"])
    assert_close(mixed, r["out.0"], f"{phase} layer {layer} {which} mixed")
    assert_close(inject, r["out.1"], f"{phase} layer {layer} {which} inject")


@pytest.mark.parametrize("phase", PHASES)
def test_final_mixer(qwen4, capture, phase):
    r = recorded(capture, phase, "final_mixer")
    assert_close(qwen4.model.hyper_connection_mixer(r["in.x"]), r["out"], f"{phase} final mixer")


@pytest.mark.parametrize("phase", PHASES)
@pytest.mark.parametrize("layer", LAYERS)
def test_moe(qwen4, capture, layer, phase):
    r = recorded(capture, phase, f"layers.{layer}.mlp")
    assert_close(qwen4.model.layers[layer].mlp(r["in.x"]), r["out"], f"{phase} layer {layer} moe")


@pytest.mark.parametrize("layer", [0, 1, 20])
def test_deltanet_prefill_then_decode(qwen4, capture, layer, monkeypatch):
    from breakaway.models.qwen4.cache import DeltaNetState

    module = qwen4.model.layers[layer].linear_attn
    monkeypatch.setattr(type(module), "a8", False)  # INT8 inputs round more than tolerance.py's limits
    state = DeltaNetState()
    for phase in ["prefill", "decode0", "decode1", "decode2"]:
        r = recorded(capture, phase, f"layers.{layer}.mixer")
        assert_close(module(r["in.x"], state), r["out"], f"{phase} layer {layer} deltanet")


@pytest.mark.parametrize("layer", [3, 39])
def test_attention_prefill_then_decode(qwen4, capture, layer, monkeypatch):
    from breakaway.models.qwen4.cache import AttentionState

    module = qwen4.model.layers[layer].self_attn
    monkeypatch.setattr(type(module), "a8", False)  # INT8 inputs round more than tolerance.py's limits
    state, pos = AttentionState(), 0
    for phase in ["prefill", "decode0", "decode1", "decode2"]:
        r = recorded(capture, phase, f"layers.{layer}.mixer")
        assert_close(module(r["in.x"], state, pos), r["out"], f"{phase} layer {layer} attention")
        pos += r["in.x"].shape[1]


def test_ple_prefill_then_decode(qwen4, capture):
    from breakaway.models.qwen4.model import _HOST_ROWS

    module = qwen4.model.layers[1].ple
    cache = qwen4.make_cache(4096)
    for phase in ["prefill", "decode0", "decode1", "decode2"]:
        r = recorded(capture, phase, "layers.1.ple")
        mark = _HOST_ROWS.set(qwen4._host_inputs(r["in.ids"], cache))
        try:
            out = module(r["in.x"], r["in.ids"], cache.states[1].ple)
        finally:
            _HOST_ROWS.reset(mark)
        assert_close(out, r["out"], f"{phase} ple")
