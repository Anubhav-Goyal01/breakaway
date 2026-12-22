"""Per-layer quantization (mixed-precision files): each layer packs and multiplies at
its own bits, and only layers of equal bits are stacked. Small synthetic tensors on
the CPU: no model, no GPU."""

import mlx.core as mx
import pytest

from breakaway.models.qwen4.config import _per_layer
from breakaway.nn import QEmbedding, QExperts, QLinear, same_quantization, set_quantization, stack_in_place

BITS = [4, 5, 8]  # what unsloth's Qwen4-35B-A3B-MLX-4bit uses (5: expert down_proj)


@pytest.fixture(autouse=True)
def cpu():
    with mx.stream(mx.cpu):
        yield


def _model():
    import mlx.nn as nn

    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = QLinear(128, 64, 64, 4)
            self.experts = QExperts(4, 128, 32, 64, 4)
            self.table = QEmbedding(16, 128, 64, 4)
            self.layers = [QLinear(128, 8, 64, 4)]

    return M()


def _load(m, w):
    q, s, b = mx.quantize(w, group_size=m.group_size, bits=m.bits)
    m.weight, m.scales, m.biases = q, s, b


@pytest.mark.parametrize("bits", BITS)
def test_a_layer_takes_its_own_bits_and_multiplies_like_the_reference(bits):
    m = _model()
    assert set_quantization(
        m, {"proj": (64, bits), "experts": (64, bits), "table": (64, bits), "layers.0": (64, bits)}
    ) == (0 if bits == 4 else 4)
    assert (m.proj.bits, m.proj.weight.shape) == (bits, (64, 128 * bits // 32))
    assert m.experts.weight.shape == (4, 32, 128 * bits // 32) and m.table.scales.shape == (16, 2)
    mx.random.seed(0)
    w, x = mx.random.normal((64, 128)) * 0.05, mx.random.normal((3, 128))
    _load(m.proj, w)
    ref = x @ mx.dequantize(m.proj.weight, m.proj.scales, m.proj.biases, group_size=64, bits=bits).T
    assert mx.allclose(m.proj(x), ref, atol=1e-3, rtol=1e-3)
    assert (
        float(mx.abs(m.proj(x) - x @ w.T).max()) < {4: 0.2, 5: 0.1, 8: 0.01}[bits]
    )  # more bits, closer to the float product
    # experts through gather_qmm, at the same bits
    we = mx.random.normal((4, 32, 128)) * 0.05
    _load(m.experts, we)
    xe, idx = mx.random.normal((5, 1, 1, 128)), mx.array([[1, 3], [0, 0], [2, 1], [3, 3], [0, 2]])
    got = m.experts(xe, idx)
    deq = mx.dequantize(m.experts.weight, m.experts.scales, m.experts.biases, group_size=64, bits=bits)
    want = mx.stack([mx.stack([xe[i, 0, 0] @ deq[int(e)].T for e in idx[i].tolist()]) for i in range(5)])[:, :, None, :]
    assert mx.allclose(got, want, atol=1e-3, rtol=1e-3)
    # an embedding row is its dequantized row
    wt = mx.random.normal((16, 128))
    _load(m.table, wt)
    rows = m.table(mx.array([3, 7]))
    assert mx.allclose(
        rows, mx.dequantize(m.table.weight, m.table.scales, m.table.biases, group_size=64, bits=bits)[mx.array([3, 7])]
    )


def test_wrong_names_and_unquantized_layers_are_errors():
    with pytest.raises(ValueError, match="no quantized layer"):
        set_quantization(_model(), {"nope": (64, 8)})
    with pytest.raises(ValueError, match="stored unquantized"):
        set_quantization(_model(), {"proj": None})
    with pytest.raises(ValueError, match="do not pack"):
        set_quantization(_model(), {"proj": (48, 8)})  # 128 columns are not groups of 48
    m = _model()
    assert set_quantization(m, {"mtp.proj": (64, 8), "proj": (64, 4)}, prefix="mtp.") == 1 and m.proj.bits == 8


def test_only_layers_of_equal_bits_stack():
    a, b, c = QLinear(128, 8, 64, 8), QLinear(128, 8, 64, 8), QLinear(128, 8, 64, 5)
    assert same_quantization([a, b]) and not same_quantization([a, c])
    with pytest.raises(ValueError, match="differ"):
        stack_in_place([a, c])
    assert [x.shape[0] for x in stack_in_place([a, b])] == [16, 16, 16]


def test_the_config_reads_per_layer_quantization():
    quant = {
        "group_size": 64,
        "bits": 4,
        "mode": "affine",
        "model.layers.0.mlp.switch_mlp.down_proj": {"group_size": 64, "bits": 5, "mode": "affine"},
        "model.layers.0.self_attn.q_proj": {"group_size": 64, "bits": 8},
        "model.layers.0.mlp.gate": False,
    }
    assert _per_layer(quant) == (
        ("model.layers.0.mlp.gate", None),
        ("model.layers.0.mlp.switch_mlp.down_proj", (64, 5)),
        ("model.layers.0.self_attn.q_proj", (64, 8)),
    )
    with pytest.raises(ValueError, match="affine only"):
        _per_layer({"x": {"bits": 4, "mode": "mxfp4"}})
