"""Qwen4's multi-token prediction (MTP) head: one decoder layer that guesses the token after next.

Row p pairs the main model's state h_p (before its final mixer) with t_{p+1} and guesses t_{p+2},
as in SGLang's qwen4_exp_mtp.py and vLLM's Qwen4ExpMTP.
"""

import sys
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from breakaway.nn import Norm, QLinear, set_quantization
from breakaway.runtime import Runtime, last_logits_only, returning_hidden, scoring_shortlist

from .cache import AttentionState, LayerState
from .model import DecoderLayer, GatedResidual, Qwen4

DRAFT_VOCAB = Path(__file__).with_name("draft_vocab.npy")  # one bit per token, from tools/make_draft_vocab.py

# Stored as w for a (1 + w) scale in Qwen's checkpoint; converted to 1 + w at load.
_OFFSET_NORMS = ("q_norm", "k_norm", "q_layernorm", "k_layernorm", "hc_norm", "pre_fc_norm_")


class Qwen4MTP(Runtime, nn.Module):
    draft_ids: mx.array | None = None  # the tokens a shortlisted call scores
    shortlisted: bytes = b""  # by token id: 1 for those

    def __init__(self, main: Qwen4, bits: int = 4):
        super().__init__()
        c = main.config
        self.config, self.options = c, main.options
        d, hc = c.hidden_size, c.hc_count
        q = (c.group_size, bits)
        self.pre_fc_norm_embedding = Norm(d, c.rms_norm_eps)
        self.pre_fc_norm_hidden = Norm(hc * d, c.rms_norm_eps)
        self.fc_embedding = QLinear(d, d, *q)
        self.fc_hidden = QLinear(d, d, *q)
        self.layers = [DecoderLayer(replace(c, bits=bits), c.layer_types.index("full_attention"), None, main.options)]
        self.layers[0].self_attn.a8 = False
        self.layers[0].self_attn.indexer.bits = c.bits  # the main model's, not the head's
        self.hyper_connection_mixer = GatedResidual(c, inject=False)
        self.hc, self.d, self.bits = hc, d, bits
        object.__setattr__(self, "_main", main)  # shared embedding and lm_head, not our parameters

    max_context = property(lambda self: self._main.max_context)
    default_context = property(lambda self: self._main.default_context)
    vocab_size = property(lambda self: self._main.vocab_size)
    decode_variant = Qwen4.decode_variant
    compiles = Qwen4.compiles

    def new_states(self, capacity: int) -> list[LayerState]:
        st = AttentionState()
        self.layers[0].self_attn.allocate(st, capacity, 1, mx.bfloat16)
        return [LayerState(st)]

    def __call__(self, ids: mx.array, states: list[LayerState], pos, n_blocks: int | None = None, inputs=()):
        """ids (B, R): t_{p+1} for rows p..; inputs[0] (B, R, hc * d): h_p."""
        (hidden,) = inputs
        main = self._main
        e = self.fc_embedding(self.pre_fc_norm_embedding(main.model.embed_tokens(ids)))
        n = self.pre_fc_norm_hidden(hidden)
        x = self.fc_hidden(n.reshape(*n.shape[:-1], self.hc, self.d)) + e[..., None, :]
        x = self.layers[0](x.reshape(*n.shape), ids, states[0], pos, n_blocks or 0)
        hidden = x  # what a chained guess reads as h_p
        if last_logits_only():
            x = x[:, -1:]
        lm = self._short_lm_head if scoring_shortlist() else self.full_lm_head
        logits = lm(self.hyper_connection_mixer(x))
        return (logits, hidden) if returning_hidden() else logits

    @property
    def full_lm_head(self) -> QLinear:
        return self.__dict__.get("_draft_lm_head", self._main.lm_head)

    def set_shortlist(self, kept: np.ndarray, bits: int | None = None) -> None:
        """Copy the lm_head rows of the tokens where `kept` (vocab,) is 1, for shortlisted calls.
        bits: requantize them to these when the lm_head has more."""
        lm, ids = self.full_lm_head, mx.array(np.flatnonzero(kept).astype(np.uint32))
        if bits is None or lm.bits <= bits:
            short = QLinear(self.d, ids.size, lm.group_size, lm.bits)
            short.weight, short.scales, short.biases = (a[ids] for a in (lm.weight, lm.scales, lm.biases))
        else:
            short, blocks = QLinear(self.d, ids.size, 64, bits), []
            for a in range(0, ids.size, 8192):  # unpacked, all the rows at once would take several times the result
                rows = (x[ids[a : a + 8192]] for x in (lm.weight, lm.scales, lm.biases))
                w = mx.dequantize(*rows, group_size=lm.group_size, bits=lm.bits)
                blocks.append(mx.quantize(w, group_size=64, bits=bits))
                mx.eval(blocks[-1])
            short.weight, short.scales, short.biases = (mx.concatenate(x) for x in zip(*blocks))
        mx.eval(ids, short.weight, short.scales, short.biases)
        for name, value in (("_short_lm_head", short), ("draft_ids", ids), ("shortlisted", kept.tobytes())):
            object.__setattr__(self, name, value)  # not parameters


def _module(root, path: str):
    m = root
    for part in path.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def read_mtp_tensors(path: str | Path) -> dict[str, mx.array]:
    """The mtp.* tensors (prefix removed) from a safetensors file or a directory of them."""
    path = Path(path)
    files = sorted(path.glob("*.safetensors")) if path.is_dir() else [path]
    out = {}
    for f in files:
        out.update({k[len("mtp.") :]: v for k, v in mx.load(str(f)).items() if k.startswith("mtp.")})
    if not out:
        raise ValueError(f"no mtp.* tensors in {path}")
    return out


def load_mtp(
    main: Qwen4, path: str | Path, bits: int = 4, draft_lm_head_bits: int | None = 4, short_only: bool = False
) -> Qwen4MTP:
    """The MTP head for `main` from the mtp.* tensors at `path`; bf16 ones are quantized to `bits`.

    draft_lm_head_bits: guesses are scored with a wider lm_head requantized to these bits, and mostly with only its
    rows for DRAFT_VOCAB (None: always the whole main one). short_only: requantize only those rows, and score the
    other calls with the main lm_head.
    Emitted tokens still come from the main lm_head, so output is unchanged.
    """
    head = Qwen4MTP(main, bits)
    quant = {p: q for p, q in main.config.quantization if p.startswith("mtp.")}
    # block_inject is merged into input_mix_weight_down below, so it must share its bits.
    for p in [p for p in quant if p.endswith(".block_inject_weight")]:
        down = p[: -len("block_inject_weight")] + "input_mix_weight_down"
        if quant.get(down, quant[p]) != quant[p]:
            raise ValueError(f"{p} and {down} differ in quantization; they are merged into one layer")
        del quant[p]
    set_quantization(head, quant, prefix="mtp.")
    w = {}
    for k, v in read_mtp_tensors(path).items():
        # gate_up_proj holds gate, then up.
        if k.endswith("mlp.experts.gate_up_proj"):
            base, mid = k[: -len("experts.gate_up_proj")], v.shape[-2] // 2
            w[base + "switch_mlp.gate_proj.weight"] = v[..., :mid, :]
            w[base + "switch_mlp.up_proj.weight"] = v[..., mid:, :]
            continue
        if k.endswith("mlp.experts.down_proj"):
            w[k[: -len("experts.down_proj")] + "switch_mlp.down_proj.weight"] = v
            continue
        if any(n in k for n in _OFFSET_NORMS):
            v = (1.0 + v.astype(mx.float32)).astype(mx.bfloat16)
        w[k] = v
    # Merge block_inject after the mix-down's rows, as the main model's conversion does.
    for k in [k for k in w if k.endswith("block_inject_weight.weight")]:
        p = k[: -len("block_inject_weight.weight")]
        for name in ("weight", "scales", "biases"):
            if p + "block_inject_weight." + name in w:
                down = p + "input_mix_weight_down." + name
                w[down] = mx.concatenate([w[down], w.pop(p + "block_inject_weight." + name)])
    params = dict(tree_flatten(head.parameters()))
    out = {}
    for k, v in w.items():
        base = k[: -len(".weight")]
        if k.endswith(".weight") and base + ".scales" in params and base + ".scales" not in w:
            m = _module(head, base)
            out[k], out[base + ".scales"], out[base + ".biases"] = mx.quantize(v, group_size=m.group_size, bits=m.bits)
        elif k in params:
            out[k] = v.astype(params[k].dtype)
        else:
            out[k] = v
    if missing := params.keys() - out.keys():
        raise ValueError(f"MTP weights missing {len(missing)} tensors: {sorted(missing)[:5]}")
    if extra := out.keys() - params.keys():
        raise ValueError(f"MTP weights have {len(extra)} unknown tensors: {sorted(extra)[:5]}")
    head.load_weights(list(out.items()), strict=True)
    mx.eval(head.parameters())
    lm = main.lm_head
    if draft_lm_head_bits is not None and lm.bits > draft_lm_head_bits and not short_only:
        w = mx.dequantize(lm.weight, lm.scales, lm.biases, group_size=lm.group_size, bits=lm.bits)
        draft = QLinear(w.shape[1], w.shape[0], 64, draft_lm_head_bits)
        draft.weight, draft.scales, draft.biases = mx.quantize(w, group_size=64, bits=draft_lm_head_bits)
        mx.eval(draft.weight, draft.scales, draft.biases)
        del w
        mx.clear_cache()
        object.__setattr__(head, "_draft_lm_head", draft)  # not a parameter: the strict load above is unchanged
    if draft_lm_head_bits is not None:
        kept = np.unpackbits(np.load(DRAFT_VOCAB))
        if kept.size == main.vocab_size:
            head.set_shortlist(kept, draft_lm_head_bits)
            if short_only:
                mx.clear_cache()
        else:
            print(f"breakaway: no draft token list for a vocabulary of {main.vocab_size}", file=sys.stderr, flush=True)
    return head
