"""Qwen4 (qwen4_moe, text) module tree.

Attribute names match the checkpoint's tensor names, so weights load by name.
Each layer keeps 4 hidden streams. Attention and the MoE each read their own mix of the
streams, and their output is added back to every stream with its own weight.
"""

import math
import time
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from breakaway.kernels import (
    block_select,
    dense_a8,
    hc_read,
    moe_a8,
    moe_fused,
    moe_sorted,
    router,
    sparse_attend,
    streams,
)
from breakaway.kernels.delta_rule import delta_rule_kernel, delta_rule_steps_kernel
from breakaway.kernels.deltanet_prep import deltanet_prep, norm_gate
from breakaway.kernels.deltanet_prep import fits as prep_fits
from breakaway.kernels.deltanet_step import deltanet_step
from breakaway.kernels.deltanet_step import fits as step_fits
from breakaway.kernels.indexed_attention import indexed_attention, is_available
from breakaway.kernels.moe_tail import fits as tail_fits
from breakaway.kernels.moe_tail import moe_tail
from breakaway.kernels.norm_rope import norm_rope
from breakaway.nn import Norm, QEmbedding, QExperts, QLinear, row_ids, same_quantization, stack_in_place
from breakaway.runtime import (
    Runtime,
    index_range,
    keeping_rows_beside,
    keeping_steps,
    last_logits_only,
    one_row_at_a_time,
    record_steps,
    returning_hidden,
    rows_apart,
    window_steps,
)
from breakaway.switches import on

from . import ngram
from .cache import BLOCK, DEFAULT_PART_MAX_LEN, INDEX_ROWS, AttentionState, DeltaNetState, LayerState, PLEState
from .config import Qwen4Config


@dataclass(frozen=True)
class Qwen4Options:
    """How one model instance runs. Fixed at construction."""

    # Off: plain MLX ops only, the same ops as the reference's plain path.
    use_kernels: bool = True
    # One-token calls through a compiled step that takes the position as data.
    compile_decode: bool = True
    # Positions per compiled variant of the decode step above the indexer budget.
    decode_band: int = 8192
    # Calls of 2 to 16 tokens give each token exactly what a one-token call gives, so
    # checked guesses match plain greedy output. Slower: some weights are read once per row.
    exact_short_calls: bool = False
    stack_projections: bool = True
    # Gather n-gram rows on the host so the tables stay out of MLX's active memory. Needs load().
    host_gather: bool = True
    # Routed experts each layer keeps in memory, the rest read from the file when a token routes to them
    # (pool.py). 0: all of them. Needs load(), host_gather and compile_decode off.
    expert_slots: int = 0
    # The most tokens one call may have with expert_slots: a round that checks n guesses needs n + 1.
    expert_rows: int = 1
    # 8: attention keys and values kept at 8 bits (MLX affine, groups of 64), each row its packed values then its
    # groups' bfloat16 scale and bias; 0: bfloat16.
    kv_bits: int = 0


# Up to this many rows a stacked product equals the separate products bit for bit. Past it MLX
# picks another kernel for the wider product.
_STACKED_ROWS = 3
# Prompt rows the indexer scores at once: its float32 scores take 16 bytes a row for every 4 past tokens.
SCORE_ROWS = 256
# With whole-chunk-scores, a 48 GB Mac scores a call's rows at once while a full chunk's scores fit in SCORE_BYTES, up
# to 64K tokens. Deeper, SCORE_ROWS at a time is faster, so a shorter chunk doesn't get to go further. MLX holds up to
# about 1.3 times SCORE_BYTES while it scores.
FULL_CHUNK = 2048
SCORE_BYTES = 512 << 20


def _score_rows(n_heads: int, n_rows: int, n_blocks: int) -> int:
    """How many of a call's n_rows the indexer scores at once."""
    if not on("whole-chunk-scores") or mx.device_info().get("memory_size", 0) < 48 << 30:
        return SCORE_ROWS
    return n_rows if 4 * n_heads * max(n_rows, FULL_CHUNK) * n_blocks <= SCORE_BYTES else SCORE_ROWS


# With mlx-delta, calls of at least this many tokens use MLX's gated_delta_update, at the key heads, value heads, key
# size and value size below: MLX has no Metal kernel for most others and runs them one token at a time.
MLX_DELTA_ROWS = 128
MLX_DELTA_SHAPE = (16, 32, 128, 128)


def _stacked_product(module, name: str, x: mx.array, like):
    """x times module's stacked buffer `name` (quantized like `like`), or None to use the separate products."""
    stacked = module.__dict__.get(name)
    if stacked is None or x.size // x.shape[-1] > _STACKED_ROWS or one_row_at_a_time():
        return None
    return mx.quantized_matmul(x, *stacked, transpose=True, group_size=like.group_size, bits=like.bits)


def _separate_products(module, x: mx.array, layers: list) -> list[mx.array]:
    """x times each layer's weights; on INT8 codes of x where module.a8 is set and dense_a8 fits."""
    if module.a8 and not one_row_at_a_time() and dense_a8.fits(x, layers):
        return dense_a8.products(x, layers)
    return [layer(x) for layer in layers]


class GatedDeltaNet(nn.Module):
    """Linear attention: a fixed-size state per head, updated once per token."""

    a8 = on("dense-a8")

    def __init__(self, c: Qwen4Config, use_kernels: bool = True):
        super().__init__()
        self.use_kernels = use_kernels
        q = (c.group_size, c.bits)
        key_dim = c.linear_num_key_heads * c.linear_key_head_dim
        value_dim = c.linear_num_value_heads * c.linear_value_head_dim
        conv_dim = 2 * key_dim + value_dim
        self.in_proj_qkv = QLinear(c.hidden_size, conv_dim, *q)
        self.in_proj_z = QLinear(c.hidden_size, value_dim, *q)
        self.in_proj_a = QLinear(c.hidden_size, c.linear_num_value_heads, *q)
        self.in_proj_b = QLinear(c.hidden_size, c.linear_num_value_heads, *q)
        self.conv1d = nn.Module()
        self.conv1d.weight = mx.zeros((conv_dim, c.linear_conv_kernel_dim, 1), dtype=mx.bfloat16)
        self.A_log = mx.zeros((c.linear_num_value_heads,), dtype=mx.bfloat16)
        self.dt_bias = mx.zeros((c.linear_num_value_heads,), dtype=mx.bfloat16)
        self.norm = Norm(c.linear_value_head_dim, c.rms_norm_eps)
        self.out_proj = QLinear(value_dim, c.hidden_size, *q)
        self.n_k, self.n_v = c.linear_num_key_heads, c.linear_num_value_heads
        self.dk, self.dv = c.linear_key_head_dim, c.linear_value_head_dim
        self.key_dim, self.conv_dim = key_dim, conv_dim
        self.kernel = c.linear_conv_kernel_dim
        self.gate_act = mx.sigmoid if c.output_gate_type == "sigmoid" else nn.silu

    def stack_groups(self):
        """qkv, z, b and a read the same input, so they share one stacked buffer."""
        return [(self, "_in", [self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a])]

    def prep(self, src: mx.array, mixed: mx.array, past: mx.array):
        """Causal conv over `past` then `mixed`: (conv input, next call's window, q, k, v)."""
        B, S, _ = mixed.shape
        # L2-normalize q and k; fold the 1/sqrt(dk) read-out scale into q.
        inv = self.dk**-0.5
        eps = 1e-6 * inv**2
        if self.use_kernels and self.dk == self.dv and prep_fits(self.conv_dim, self.key_dim, self.dk, self.kernel):
            return deltanet_prep(src, past, self.conv1d.weight, self.key_dim, self.dk, eps, inv**2, inv)

        conv_in = mx.concatenate([past, mixed], axis=1)
        window = mx.contiguous(conv_in[:, -(self.kernel - 1) :])
        conv_out = nn.silu(mx.conv1d(conv_in, self.conv1d.weight, groups=self.conv_dim))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)
        q = inv**2 * mx.fast.rms_norm(q, None, eps)
        k = inv * mx.fast.rms_norm(k, None, eps)
        return conv_in, window, q, k, v

    def __call__(self, x: mx.array, state: DeltaNetState) -> mx.array:
        B, S, _ = x.shape
        src = _stacked_product(self, "_in", x, self.in_proj_qkv)
        if src is not None:
            at = [self.conv_dim, self.conv_dim + self.n_v * self.dv, self.conv_dim + self.n_v * self.dv + self.n_v]
            mixed, z, b, a = mx.split(src, at, axis=-1)
            z_src, z_offset = src, self.conv_dim
        else:
            layers = [self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a]
            mixed, z, b, a = _separate_products(self, x, layers)
            src = mixed
            z_src, z_offset = z, 0

        past = state.conv
        if past is None:
            past = mx.zeros((B, self.kernel - 1, self.conv_dim), dtype=x.dtype)
        keep = keeping_steps()
        if (
            self.use_kernels
            and self.gate_act is mx.sigmoid
            and not (keep and S == 1)
            and step_fits(S, self.key_dim, self.n_k, self.n_v, self.dk, self.dv, self.kernel, x.dtype, state.state)
        ):
            # Everything between the two projections in one launch, bit for bit the ops below.
            if src is mixed:
                zba = ((z, 0), (b, 0), (a, 0))
            else:
                zv = self.conv_dim + self.n_v * self.dv
                zba = ((src, self.conv_dim), (src, zv), (src, zv + self.n_v))
            inv = self.dk**-0.5
            out, state.state, state.conv, conv_in, *steps = deltanet_step(
                src,
                past,
                self.conv1d.weight,
                self.key_dim,
                self.n_k,
                self.n_v,
                self.dk,
                1e-6 * inv**2,
                inv**2,
                inv,
                *zba,
                self.A_log,
                self.dt_bias,
                state.state,
                self.norm.weight,
                self.norm.eps,
                steps=keep,
            )
            if keep:
                record_steps(state, "conv", window_steps(conv_in, self.kernel - 1))
                record_steps(state, "state", steps[0])
            return self.out_proj(out)
        conv_in, state.conv, q, k, v = self.prep(src, mixed, past)
        if keep:
            record_steps(state, "conv", window_steps(conv_in, self.kernel - 1))

        beta = mx.sigmoid(b)
        decay = mx.exp(-mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a + self.dt_bias))

        if keep:
            # Per row, the same arithmetic as one-token steps.
            rule = delta_rule_steps_kernel if self.use_kernels else partial(delta_rule, steps=True)
            out, state.state, steps = rule(q, k, v, decay, beta, state.state)
            record_steps(state, "state", steps)
        else:
            rule = delta_rule_kernel if self.use_kernels else delta_rule
            if (
                on("mlx-delta")
                and self.use_kernels
                and S >= MLX_DELTA_ROWS
                and (self.n_k, self.n_v, self.dk, self.dv) == MLX_DELTA_SHAPE
                and is_available("tensor_ops")
            ):
                rule = mx.fast.gated_delta_update  # 16 tokens at a time; close to delta_rule_kernel, not bit for bit
            out, state.state = rule(q, k, v, decay, beta, state.state)
        return self.out_proj(self.norm_gate(out, z, z_src, z_offset))

    def norm_gate(self, y: mx.array, z: mx.array, z_src: mx.array, z_offset: int) -> mx.array:
        """Each head of y normalized, then gated by z (z_src's columns from z_offset)."""
        B, S = y.shape[:2]
        if (
            self.use_kernels
            and self.gate_act is mx.sigmoid
            and prep_fits(self.conv_dim, self.key_dim, self.dv, self.kernel)
        ):
            return norm_gate(y, self.norm.weight, self.norm.eps, z_src, z_offset)
        out = mx.fast.rms_norm(y, self.norm.weight, self.norm.eps)
        out = out * self.gate_act(z.reshape(B, S, self.n_v, self.dv).astype(mx.float32))
        return out.astype(y.dtype).reshape(B, S, -1)


def delta_rule(q, k, v, decay, beta, state, steps: bool = False):
    """Gated delta rule, one token at a time. steps: also return the state after each token but the last."""
    B, T, n_k, dk = q.shape
    n_v, dv = v.shape[-2:]
    if state is None:
        state = mx.zeros((B, n_v, dv, dk), dtype=mx.float32)
    if n_v > n_k:
        q = mx.repeat(q, n_v // n_k, axis=-2)
        k = mx.repeat(k, n_v // n_k, axis=-2)
    ys, kept = [], []
    for t in range(T):
        state = state * decay[:, t, :, None, None]
        kt = k[:, t, :, None, :]
        delta = (v[:, t] - (state * kt).sum(axis=-1)) * beta[:, t, :, None]
        state = state + kt * delta[..., None]
        ys.append((state * q[:, t, :, None, :]).sum(axis=-1).astype(q.dtype))
        if (t + 1) % 256 == 0 and t + 1 < T:
            # One graph would keep every step's state alive; evaluating in pieces changes no value.
            # Never reached inside a compiled step.
            mx.eval(state, ys)
        if steps and t + 1 < T:
            kept.append(state)
    if steps:
        return mx.stack(ys, axis=1), state, mx.stack(kept)
    return mx.stack(ys, axis=1), state


def _rope(self, x: mx.array, offset: int) -> mx.array:
    return mx.fast.rope(x, self.rope_dims, traditional=False, base=self.theta, scale=1.0, offset=offset)


class Indexer(nn.Module):
    """Scores blocks of past tokens so QSA attends to the best ones only."""

    def __init__(self, c: Qwen4Config, use_kernels: bool = True):
        super().__init__()
        self.use_kernels = use_kernels
        out = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim
        self.index_qk_proj = QLinear(c.hidden_size, out, c.group_size, c.bits)
        self.q_layernorm = Norm(c.indexer_head_dim, c.rms_norm_eps)
        self.k_layernorm = Norm(c.indexer_head_dim, c.rms_norm_eps)
        self.n_heads, self.dim = c.indexer_n_heads, c.indexer_head_dim
        self.budget, self.r = c.indexer_budget, c.indexer_compress_ratio
        if self.r != BLOCK:
            raise ValueError(f"indexer_compress_ratio {self.r}: the cache keeps one block key per {BLOCK} positions")
        self.rope_dims, self.theta = int(c.head_dim * c.partial_rotary_factor), c.rope_theta

    rope = _rope

    def _add_keys(self, raw_k: mx.array, st: AttentionState, L: int) -> None:
        S, r = raw_k.shape[1], self.r
        start = L - (r - 1)
        n = st.index_keys.shape[1]
        rows = raw_k = raw_k.astype(st.index_keys.dtype)
        if L > 0:
            before = mx.take(st.index_keys, mx.arange(max(start, 0), L) % n, axis=1)
            rows = mx.concatenate([before, raw_k], axis=1)
        new = min(S, n)
        st.index_keys = _write_ring(st.index_keys, raw_k[:, S - new :], mx.arange(L + S - new, L + S))
        if start < 0:
            rows = mx.pad(rows, [(0, 0), (-start, 0), (0, 0)])
        rows = mx.contiguous(rows)
        B, m, d = rows.shape
        windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
        pooled = windows.astype(mx.float32).mean(axis=2).astype(rows.dtype)
        # A block's key gets the rotary position of the block's first token.
        new_blocks = self.rope(self.k_layernorm(pooled), offset=start)
        first = (r - 1 - L) % r  # the first new position that completes a block
        if first < S:
            st.block_keys = _write(st.block_keys, new_blocks[:, first::r], (L + first) // r, axis=1)

    def __call__(self, x: mx.array, st: AttentionState, offset: int, qk: mx.array | None = None):
        """Returns (positions, valid), each (B, S, (k + 1) * r), or None when every past token fits the budget."""
        B, S, _ = x.shape
        r = self.r
        qk = self.index_qk_proj(x) if qk is None else qk
        split = self.n_heads * self.dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.dim)
        self._add_keys(qk[..., split:].reshape(B, S, self.dim), st, offset)
        kv_len = offset + S
        if kv_len <= self.budget:
            return None

        n_blocks = kv_len // r
        block_keys = st.block_keys[:, :n_blocks]
        q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset).astype(mx.float32)

        n_complete = mx.broadcast_to((offset + 1 + mx.arange(S)) // r, (B, S))
        all_visible = offset + 1 >= n_blocks * r
        cols = mx.arange(n_blocks)
        # The scores are heads x rows x blocks in float32, so a long prompt scores them in parts.
        picks = []
        rows = _score_rows(self.n_heads, S, n_blocks)
        for i in range(0, S, rows):
            j = min(i + rows, S)
            scores = self._block_scores(q[:, :, i:j], block_keys)
            if not all_visible:
                scores = mx.where(cols < n_complete[:, i:j, None], scores, -mx.inf)
            last_visible = kv_len - S + mx.arange(i, j)[:, None]
            picks.append(self._select(scores, cols, n_complete[:, i:j], last_visible, kv_len - 1))
            if S > rows:
                mx.eval(picks[-1])  # one part's scores at a time: left lazy, every part's would be alive at once
        if len(picks) == 1:
            return picks[0]
        return tuple(mx.concatenate(part, axis=1) for part in zip(*picks))

    def _select(self, scores, cols, n_complete, last_visible, last_row):
        """Top budget / r blocks, then the query's own unfinished block, as token positions."""
        B, S, n_blocks = scores.shape
        r = self.r
        k = min(self.budget // r, n_blocks)
        if self.use_kernels and block_select.fits(n_blocks, k) and cols.size == n_blocks:
            # cols is 0..n_blocks-1 at both callers, so the kernel's block ids are the columns.
            return block_select.select(scores, n_complete, last_visible, last_row, r, k)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(mx.broadcast_to(cols, scores.shape), top, axis=-1)
        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + index_range(r)).reshape(B, S, -1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (tok <= last_visible)
        return mx.minimum(tok, last_row), valid

    def _block_scores(self, q: mx.array, block_keys: mx.array) -> mx.array:
        """Sum over heads of relu(q . key), scaled: (B, S, n). Per row when the call must match
        one-token calls, since the rounding depends on the row count."""
        keys_t = block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
        score = lambda qi: mx.maximum(qi @ keys_t, 0).sum(axis=1) / math.sqrt(self.dim)
        S = q.shape[2]
        if S == 1 or not one_row_at_a_time():
            return score(q)
        # Each row contiguous, like a one-token call's q: a strided row takes another matmul path.
        return mx.concatenate([score(mx.contiguous(q[:, :, i : i + 1])) for i in range(S)], axis=1)

    def decode(self, x: mx.array, st: AttentionState, pos: mx.array, nb: int, qk: mx.array | None = None):
        """As __call__ with pos an array and fixed shapes for the compiled step; scores the first nb blocks."""
        B, S, _ = x.shape
        r = self.r
        qk = self.index_qk_proj(x) if qk is None else qk
        split = self.n_heads * self.dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.dim)
        raw_k = qk[..., split:].reshape(B, S, self.dim)
        at = pos + index_range(S)
        rows = at[:, None] + index_range(1 - r, 1)
        st.index_keys = _write_ring(st.index_keys, raw_k, at)
        held = mx.maximum(rows, 0) % st.index_keys.shape[1]
        window = mx.take(st.index_keys, held.flatten(), axis=1).reshape(B, S, r, -1)
        window = mx.where((rows >= 0)[None, :, :, None], window, mx.zeros_like(window))
        pooled = window.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
        if self.use_kernels and B == 1:
            n = self.k_layernorm
            block_key = norm_rope(
                pooled, n.weight, n.eps, pos - (r - 1), self.rope_dims, self.theta, 1, self.dim, self.dim
            )
            block_key = block_key.reshape(B, S, self.dim)
        else:
            block_key = self.rope(self.k_layernorm(pooled), offset=pos - (r - 1))
        # Rows pos // r on: each gets the key at its block's last position, or at the last new one if the block is
        # still open (a row read only once its block is complete, and rewritten when it completes).
        first = pos // r
        last_new = mx.minimum((first + index_range(-(-S // r))) * r + r - 1, pos + S - 1) - pos
        st.block_keys = mx.slice_update(st.block_keys, mx.take(block_key, last_new, axis=1), first, axes=(1,))
        if nb == 0:
            return None

        block_keys = st.block_keys[:, :nb]
        if self.use_kernels and B == 1:
            n = self.q_layernorm
            q = norm_rope(qk, n.weight, n.eps, pos, self.rope_dims, self.theta, self.n_heads, self.dim, self.dim)
            q = q.astype(mx.float32)
        else:
            q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), pos).astype(mx.float32)
        n_complete = mx.broadcast_to(((at + 1) // r)[None], (B, S))
        scores = self._block_scores(q, block_keys)
        cols = index_range(nb)
        scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        # One selection for all rows still matches per-row calls: MLX's argpartition sorts
        # each row on its own and the rest is elementwise.
        return self._select(scores, cols, n_complete, at[:, None], st.max_len - 1)


def _rowwise_matmul(a: mx.array, b: mx.array, axis: int) -> mx.array:
    """a @ b, per row of `axis` when the call must match one-token calls (rounding depends on row count)."""
    if not one_row_at_a_time() or a.shape[axis] == 1:
        return a @ b
    idx = [slice(None)] * a.ndim
    rows = []
    for i in range(a.shape[axis]):
        idx[axis] = slice(i, i + 1)
        rows.append(mx.contiguous(a[tuple(idx)]) @ b)
    return mx.concatenate(rows, axis=axis)


KV_GROUP = 64  # values per scale and bias in a kept key or value row, at kv_bits


def _write(buf: mx.array, x: mx.array, start: int, axis: int) -> mx.array:
    """buf with x written at `start` along `axis` (in place when buf has no other user)."""
    return mx.slice_update(buf, x, mx.array([start], dtype=mx.int32), axes=(axis,))


def _write_ring(buf: mx.array, x: mx.array, positions: mx.array) -> mx.array:
    """buf (B, n, D) with x's rows written at their positions, modulo n."""
    return mx.put_along_axis(buf, (positions % buf.shape[1])[None, :, None], x, axis=1)


class Attention(nn.Module):
    """QSA: grouped-query attention over the positions the indexer picks."""

    a8 = on("dense-a8")

    def __init__(self, c: Qwen4Config, use_kernels: bool = True, kv_bits: int = 0):
        super().__init__()
        if kv_bits not in (0, 8):
            raise ValueError(f"kv_bits {kv_bits}: 0 (bfloat16) or 8")
        self.use_kernels, self.kv_bits = use_kernels, kv_bits
        q = (c.group_size, c.bits)
        # q_proj also carries the output gate, hence the factor 2.
        self.q_proj = QLinear(c.hidden_size, 2 * c.num_attention_heads * c.head_dim, *q)
        self.k_proj = QLinear(c.hidden_size, c.num_key_value_heads * c.head_dim, *q)
        self.v_proj = QLinear(c.hidden_size, c.num_key_value_heads * c.head_dim, *q)
        self.o_proj = QLinear(c.num_attention_heads * c.head_dim, c.hidden_size, *q)
        self.q_norm = Norm(c.head_dim, c.rms_norm_eps)
        self.k_norm = Norm(c.head_dim, c.rms_norm_eps)
        self.indexer = Indexer(c, use_kernels)
        self.n_heads, self.n_kv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.scale = c.head_dim**-0.5
        self.rope_dims, self.theta = int(c.head_dim * c.partial_rotary_factor), c.rope_theta

    rope = _rope

    def allocate(self, st: AttentionState, capacity: int, batch: int, dtype) -> None:
        """Every buffer for `capacity` positions (the runtime grows them later)."""
        T = capacity
        if self.kv_bits:
            words = self.head_dim * self.kv_bits // 32 + self.head_dim // KV_GROUP
            st.keys = mx.zeros((batch, self.n_kv, T, words), dtype=mx.uint32)
            st.values = mx.zeros((batch, self.n_kv, T, words), dtype=mx.uint32)
        else:
            st.keys = mx.zeros((batch, self.n_kv, T, self.head_dim), dtype=dtype)
            st.values = mx.zeros((batch, self.n_kv, T, self.head_dim), dtype=dtype)
        st.index_keys = mx.zeros((batch, INDEX_ROWS, self.indexer.dim), dtype=dtype)
        st.block_keys = mx.zeros((batch, -(-T // self.indexer.r), self.indexer.dim), dtype=dtype)

    def stack_groups(self):
        """q, k, v and the indexer's projection read the same input, so they share one stacked buffer."""
        return [(self, "_in", [self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj])]

    def _projections(self, x):
        out = _stacked_product(self, "_in", x, self.q_proj)
        if out is not None:
            nq, nk = self.q_proj.weight.shape[0], self.k_proj.weight.shape[0]
            q, k, v, qk = mx.split(out, [nq, nq + nk, nq + 2 * nk], axis=-1)
            # Checking guesses, the indexer computes its product per row, which this one would not match.
            return q, k, v, (None if keeping_steps() and x.size > x.shape[-1] else qk)
        return *_separate_products(self, x, [self.q_proj, self.k_proj, self.v_proj]), None

    def _qkv(self, x, offset, proj=None):
        B, S, _ = x.shape
        qf, kf, vf, _ = proj if proj is not None else self._projections(x)
        # Each head's q_proj output is [query (head_dim), output gate (head_dim)].
        q, gate = mx.split(qf.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        if self.use_kernels and B == 1:
            off = offset if isinstance(offset, mx.array) else mx.array([offset], mx.int32)
            D = self.head_dim
            q = norm_rope(
                qf, self.q_norm.weight, self.q_norm.eps, off, self.rope_dims, self.theta, self.n_heads, D, 2 * D
            )
            k = norm_rope(kf, self.k_norm.weight, self.k_norm.eps, off, self.rope_dims, self.theta, self.n_kv, D, D)
            v = vf.reshape(B, S, self.n_kv, -1).transpose(0, 2, 1, 3)
            return q, k, v, gate
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(kf.reshape(B, S, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = vf.reshape(B, S, self.n_kv, -1).transpose(0, 2, 1, 3)
        return self.rope(q, offset), self.rope(k, offset), v, gate

    def _pack(self, x: mx.array) -> mx.array:
        """Rows as kept in the cache: x itself, or at kv_bits its packed values then each group's scale and bias."""
        if not self.kv_bits:
            return x
        w, scales, biases = mx.quantize(x, group_size=KV_GROUP, bits=self.kv_bits)
        pairs = mx.stack([scales, biases], axis=-1).reshape(*scales.shape[:-1], -1).astype(mx.bfloat16)
        return mx.concatenate([w, pairs.view(mx.uint32)], axis=-1)

    def _unpack(self, rows: mx.array) -> mx.array:
        if not self.kv_bits:
            return rows
        n = self.head_dim * self.kv_bits // 32
        pairs = rows[..., n:].view(mx.bfloat16)
        return mx.dequantize(rows[..., :n], pairs[..., 0::2], pairs[..., 1::2], group_size=KV_GROUP, bits=self.kv_bits)

    def __call__(self, x: mx.array, st: AttentionState, pos, n_blocks: int = 0) -> mx.array:
        """New tokens x at `pos`: an int on the prompt path, a (1,) array in a compiled step."""
        if isinstance(pos, mx.array):
            return self._decode(x, st, pos, n_blocks)
        B, S, _ = x.shape
        L = pos
        if st.keys is None:
            self.allocate(st, max(DEFAULT_PART_MAX_LEN, L + S), B, x.dtype)
        if L + S > st.max_len:
            raise ValueError(f"cache full: {L} + {S} tokens > max_len {st.max_len}")
        proj = self._projections(x)
        q, k, v, gate = self._qkv(x, L, proj)
        beside = self._beside(st, k, v, L)
        if beside is None:
            st.keys = _write(st.keys, self._pack(k), L, axis=2)
            st.values = _write(st.values, self._pack(v), L, axis=2)
        kept_k, kept_v = st.keys[:, :, : L + S], st.values[:, :, : L + S]

        selection = self.indexer(x, st, L, proj[3])
        if beside is not None and selection is not None:
            kept_k, kept_v = st.keys, st.values  # whole, so gathering from them copies nothing else
        elif beside is not None:
            kept_k, kept_v = _put_beside(kept_k, kept_v, mx.arange(L + 1)[None, None], beside)
        if selection is None:
            k, v = self._unpack(kept_k), self._unpack(kept_v)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal" if S > 1 else None)
        elif S == 1:
            out = self._attend_selected(q, kept_k, kept_v, *selection, beside)
        elif self.kv_bits and B == 1 and S * selection[0].shape[-1] < L + S:
            # A few tokens pick fewer rows than the cache holds: unpack only those.
            out = self._attend_selected_rows(q, st.keys, st.values, *selection)
        else:
            out = self._attend_selections(q, st, self._unpack(kept_k), self._unpack(kept_v), *selection)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _beside(self, st: AttentionState, k: mx.array, v: mx.array, pos) -> tuple | None:
        """The new token's position and kept rows when they stay out of the cache (rows_beside), else None."""
        if not keeping_rows_beside():
            return None
        return pos, self._pack(k).astype(st.keys.dtype), self._pack(v).astype(st.values.dtype)

    def _attend_selections(self, q, st, k, v, tok, valid):
        if self.use_kernels and q.shape[0] == 1:
            idx = mx.where(valid, tok, -1)[0]  # the kernel skips -1
            # It reads bfloat16 rows: at kv_bits, the call's unpacked ones.
            keys, values = (k[0], v[0]) if self.kv_bits else (st.keys[0], st.values[0])
            out = indexed_attention(q[0], keys, values, idx, self.scale)
            if out is not None:
                return out[None]
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=_selection_mask(tok, valid, k.shape[2])
        )

    def _decode(self, x: mx.array, st: AttentionState, pos: mx.array, n_blocks: int) -> mx.array:
        B, S, _ = x.shape
        proj = self._projections(x)
        q, k, v, gate = self._qkv(x, pos, proj)
        beside = self._beside(st, k, v, pos)
        if beside is None:
            st.keys = mx.slice_update(st.keys, self._pack(k), pos, axes=(2,))
            st.values = mx.slice_update(st.values, self._pack(v), pos, axes=(2,))
        # Checking guesses, the indexer scores and picks per row as one-token calls do: near-tied
        # block scores rounded for a several-row call can pick other blocks.
        with rows_apart(keeping_steps() and S > 1):
            selection = self.indexer.decode(x, st, pos, n_blocks, proj[3])
        if selection is None:
            n = min(self.indexer.budget, st.max_len)
            mask = (index_range(n)[None] <= (pos + index_range(S))[:, None])[None, None]
            k, v = st.keys[:, :, :n], st.values[:, :, :n]
            if beside is not None:
                k, v = _put_beside(k, v, index_range(n)[None, None], beside)
            k, v = self._unpack(k), self._unpack(v)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        elif S == 1:
            out = self._attend_selected(q, st.keys, st.values, *selection, beside)
        elif B == 1:
            out = self._attend_selected_rows(q, st.keys, st.values, *selection)
        else:
            tok, valid = selection
            out = mx.concatenate(
                [
                    self._attend_selected(
                        q[:, :, i : i + 1], st.keys, st.values, tok[:, i : i + 1], valid[:, i : i + 1]
                    )
                    for i in range(S)
                ],
                axis=2,
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _attend_selected_rows(self, q, keys, values, tok, valid):
        """_attend_selected for S queries as S batch entries in one call. MLX picks its attention
        kernel by key count and head shape, not batch, so each row matches its own call bit for bit."""
        if self.use_kernels and sparse_attend.rows_fit(q, keys, tok):
            return sparse_attend.attend_rows(q, keys, values, tok, valid, self.scale)
        _, _, T, W = keys.shape
        first = index_range(0, self.n_kv * T, T).reshape(1, -1, 1)
        rows = first + tok[0][:, None, :]
        k = self._unpack(mx.take(keys.reshape(-1, W), rows, axis=0))
        v = self._unpack(mx.take(values.reshape(-1, W), rows, axis=0))
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(2, 1, 0, 3), k, v, scale=self.scale, mask=valid[0][:, None, None, :]
        )
        return out.transpose(2, 1, 0, 3)

    def _attend_selected(self, q, keys, values, tok, valid, beside: tuple | None = None):
        # The kernel reads rows from the cache alone; gathering gives its result bit for bit.
        if beside is None and self.use_kernels and sparse_attend.fits(q, keys, tok[:, :1]):
            return sparse_attend.attend(q, keys, values, tok[:, :1], valid[:, :1], self.scale)
        B, _, T, W = keys.shape
        first = index_range(0, B * self.n_kv * T, T).reshape(B, -1, 1)
        rows = first + tok[:, :1]
        k, v = mx.take(keys.reshape(-1, W), rows, axis=0), mx.take(values.reshape(-1, W), rows, axis=0)
        if beside is not None:
            k, v = _put_beside(k, v, tok[:, :1], beside)
        k, v = self._unpack(k), self._unpack(v)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=valid[:, None])


def _put_beside(k: mx.array, v: mx.array, at: mx.array, beside: tuple) -> tuple[mx.array, mx.array]:
    """Rows k and v (B, kv_heads, N, W) of the positions `at` (B or 1, 1, N), the one kept beside the cache filled in."""
    pos, new_k, new_v = beside
    here = (at == pos)[..., None]
    return mx.where(here, new_k, k), mx.where(here, new_v, v)


def _selection_mask(tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    B, S, _ = tok.shape
    tok = mx.where(valid, tok, kv_len)  # unselected slots go to a dropped column
    keep = mx.zeros((B, S, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, tok, mx.array(True), axis=-1)[:, None, :, :kv_len]


class SharedExpert(nn.Module):
    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        width = c.shared_expert_intermediate_size
        self.gate_proj = QLinear(c.hidden_size, width, *q)
        self.up_proj = QLinear(c.hidden_size, width, *q)
        self.down_proj = QLinear(width, c.hidden_size, *q)


class Experts(nn.Module):
    SORT_FROM = 64
    resident = True  # every expert in memory, expert e in row e
    a8 = on("a8-prefill")  # prompt chunks compute gate and up on INT8 activations where moe_a8 fits

    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        n, d, w = c.num_experts, c.hidden_size, c.moe_intermediate_size
        self.gate_proj = QExperts(n, d, w, *q)
        self.up_proj = QExperts(n, d, w, *q)
        self.down_proj = QExperts(n, w, d, *q)

    def stack_groups(self):
        """Gate and up in one buffer, so decoding reads both in one launch."""
        return [(self, "_gate_up", [self.gate_proj, self.up_proj])]

    def __call__(self, x: mx.array, idx: mx.array, both: mx.array | None = None) -> mx.array:
        """x: (B, S, 1, 1, d); idx: (B, S, k). Returns (B, S, k, 1, d). both: idx then idx + num_experts."""
        if idx.size >= self.SORT_FROM:
            out, order = self.by_expert(x, idx)
            return mx.unflatten(out[mx.argsort(order)], 0, idx.shape)
        stacked = self.__dict__.get("_gate_up")
        if stacked is not None:
            # Up's expert e is row num_experts + e of the stacked buffer.
            k = idx.shape[-1]
            both = mx.gather_qmm(
                x,
                *stacked,
                lhs_indices=row_ids(tuple(x.shape[:-2])),
                rhs_indices=both
                if both is not None
                else mx.concatenate([idx, idx + self.gate_proj.weight.shape[0]], axis=-1),
                transpose=True,
                group_size=self.gate_proj.group_size,
                bits=self.gate_proj.bits,
            )
            hidden = nn.silu(both[..., :k, :, :]) * both[..., k:, :, :]
        else:
            hidden = nn.silu(self.gate_proj(x, idx)) * self.up_proj(x, idx)
        return self.down_proj(hidden, idx)

    def by_expert(self, x: mx.array, idx: mx.array, in_place: bool = False) -> tuple[mx.array, mx.array]:
        """The outputs (n, 1, d) for the n picks in idx grouped by expert, and that order; in_place: one kernel."""
        # Grouped, each expert's matrix is read once for all its tokens.
        k = idx.shape[-1]
        flat = idx.flatten()
        order = mx.argsort(flat)
        x, ids = x.flatten(0, -3), flat[order]
        if in_place and self.a8 and moe_a8.fits(x, ids, self.gate_proj, self.up_proj):
            hidden = moe_a8.gate_up(x, order // k, ids, self.gate_proj, self.up_proj)
        elif in_place and moe_sorted.fits(x, ids, self.gate_proj, self.up_proj):
            hidden = moe_sorted.gate_up(x, order // k, ids, self.gate_proj, self.up_proj)
        else:
            x = x[order // k]
            hidden = nn.silu(self.gate_proj(x, ids, True)) * self.up_proj(x, ids, True)
        return self.down_proj(hidden, ids, True), order


class MoE(nn.Module):
    """Router picks experts_per_tok of num_experts; a gated shared expert always runs."""

    def __init__(self, c: Qwen4Config, use_kernels: bool = True):
        super().__init__()
        self.use_kernels = use_kernels
        self.gate = nn.Module()  # the router; kept in bf16, not quantized
        self.gate.weight = mx.zeros((c.num_experts, c.hidden_size), dtype=mx.bfloat16)
        self.switch_mlp = Experts(c)
        self.shared_expert = SharedExpert(c)
        self.shared_expert_gate = QLinear(c.hidden_size, 1, c.group_size, c.bits)
        self.top_k = c.num_experts_per_tok

    def _router_weight(self) -> mx.array:
        """The router weight in float32, transposed, converted once and kept outside the parameter tree."""
        w = self.__dict__.get("_router32")
        if w is None:
            w = self.gate.weight.astype(mx.float32).T
            mx.eval(w)
            object.__setattr__(self, "_router32", w)
        return w

    def __call__(self, x: mx.array) -> mx.array:
        if self.use_kernels and router.logits_fit(x, self.gate.weight) and (x.size == x.shape[-1] or keeping_steps()):
            # Each token's scores as its one-token call computes them. Other short calls keep
            # MLX's matmul, as the reference does.
            logits = router.logits(x, self.gate.weight)
        else:
            logits = _rowwise_matmul(x.astype(mx.float32), self._router_weight(), axis=1)
        fused = self._fused() if self.use_kernels else None
        rows = x.size // x.shape[-1]
        if (
            fused is not None
            and (rows == 1 or (one_row_at_a_time() and rows * self.top_k < Experts.SORT_FROM))
            and moe_fused.fits(x, logits, self.top_k, *fused)
        ):
            # Every product here is a one-row product, so two launches give the ops below bit for bit.
            return moe_fused.moe(x, logits, self.top_k, *fused)
        both = None
        if self.use_kernels and router.fits(logits, self.top_k):
            stacked = (
                "_gate_up" in self.switch_mlp.__dict__
                and logits.size // logits.shape[-1] * self.top_k < Experts.SORT_FROM
            )
            idx, weights, *rest = router.route(logits, self.top_k, stacked=stacked)
            both = rest[0] if rest else None
        else:
            idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
            weights = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)

        xe = mx.expand_dims(x, (-2, -3))
        inv = None
        if self.use_kernels and self.sorts_in_place(x, idx, weights):
            routed, order = self.switch_mlp.by_expert(xe, idx, in_place=True)
            # The tail reads the grouped rows where they are, so nothing is copied back into token order.
            inv = mx.put_along_axis(mx.zeros_like(order), order, mx.arange(order.size, dtype=order.dtype), axis=0)
        else:
            routed = self.switch_mlp(xe, idx, both).squeeze(-2)

        s = self.shared_expert
        sin = _stacked_product(self, "_shared_in", x, s.gate_proj)
        if sin is not None:
            w = s.gate_proj.weight.shape[0]
            g, u, gate, gate_src, gate_at = sin[..., :w], sin[..., w : 2 * w], sin[..., 2 * w :], sin, 2 * w
        else:
            g, u, gate = s.gate_proj(x), s.up_proj(x), self.shared_expert_gate(x)
            gate_src, gate_at = gate, 0
        shared = s.down_proj(nn.silu(g) * u)
        if inv is not None or (self.use_kernels and tail_fits(routed, weights, shared)):
            return moe_tail(routed, weights, gate_src, shared, gate_at, inv)
        routed = (routed * weights[..., None]).sum(axis=-2).astype(x.dtype)
        return routed + mx.sigmoid(gate) * shared

    def sorts_in_place(self, x: mx.array, idx: mx.array, weights: mx.array) -> bool:
        """Whether the tail reads grouped expert outputs in place: prompt-sized calls whose tail kernel fits."""
        # The floor is MLX's own for its grouped kernel, so compiled and verify calls keep today's path.
        return (
            not one_row_at_a_time()
            and idx.size // self.switch_mlp.gate_proj.weight.shape[0] >= 4
            and weights.dtype == mx.float32
            and x.dtype in (mx.bfloat16, mx.float16)
        )

    def _fused(self):
        """The four quantized matrices kernels.moe_fused reads, or None until both stacks are built."""
        gu, si = self.switch_mlp.__dict__.get("_gate_up"), self.__dict__.get("_shared_in")
        if gu is None or si is None or not self.switch_mlp.resident:
            return None
        m, s = self.switch_mlp, self.shared_expert
        q = lambda l: (l.group_size, l.bits)
        return (
            (gu, *q(m.gate_proj)),
            (si, *q(s.gate_proj)),
            ((m.down_proj.weight, m.down_proj.scales, m.down_proj.biases), *q(m.down_proj)),
            ((s.down_proj.weight, s.down_proj.scales, s.down_proj.biases), *q(s.down_proj)),
        )

    def stack_groups(self):
        s = self.shared_expert
        return self.switch_mlp.stack_groups() + [
            (self, "_shared_in", [s.gate_proj, s.up_proj, self.shared_expert_gate])
        ]


# Host-gathered n-gram rows for the current call: (weight, scales, biases), uint8, each
# (n_tables, B, S, bytes). MLX never wraps the tables: a wrapped buffer counts as active memory.
_HOST_ROWS: ContextVar = ContextVar("host_rows", default=None)
# Set while Qwen4.deferring builds: forward calls queue their gathers here.
_DEFER: ContextVar = ContextVar("defer_host_gather", default=None)


class NGramEmbedding(nn.Module):
    """Hashed bigram and trigram tables. Positions before the last EOS, or before the text, read as EOS."""

    def __init__(self, c: Qwen4Config, table_rows: list[int], ple_index: int):
        super().__init__()
        n_tables = (c.ngram_size - 1) * c.heads_per_ngram
        dims = c.ple_embed_dim // n_tables
        assert len(table_rows) == n_tables
        self.ngram_embedding = [QEmbedding(rows, dims, c.group_size, c.bits, host=True) for rows in table_rows]
        self.n, self.heads, self.eos = c.ngram_size, c.heads_per_ngram, c.eos_token_id
        seed = ngram.layer_seed(c.ngram_seed, ple_index)
        mults = ngram.multipliers(c.vocab_size, c.ngram_size, seed)
        self._mults = mx.array(mults, dtype=mx.int64)
        self._rows = mx.array(table_rows, dtype=mx.int64)
        self._np_mults = np.array(mults, dtype=np.int64)
        self._np_rows = np.array(table_rows, dtype=np.int64)

    def rows(self, ids: mx.array, st: PLEState) -> mx.array:
        """Row in each table for each new token: (B, S, n_tables)."""
        B, S = ids.shape
        past = st.history if st.history is not None else mx.full((B, self.n - 1), self.eos, ids.dtype)
        history = mx.concatenate([past, ids], axis=1)
        st.history = mx.contiguous(history[:, -(self.n - 1) :])
        if keeping_steps():
            record_steps(st, "history", window_steps(history, self.n - 1))
        h = history.astype(mx.int64)

        # tokens[s][t] = token s places back, or EOS if an EOS lies strictly between.
        tokens = [h[:, self.n - 1 :]]
        blocked = mx.zeros((B, S), dtype=mx.bool_)
        for s in range(1, self.n):
            back = h[:, self.n - 1 - s : self.n - 1 - s + S]
            tokens.append(mx.where(blocked, self.eos, back))
            blocked = blocked | (back == self.eos)

        mixed = tokens[0] * self._mults[0]
        out = []
        for s in range(1, self.n):
            mixed = mx.bitwise_xor(mixed, tokens[s] * self._mults[s])
            sizes = self._rows[(s - 1) * self.heads : s * self.heads]
            out.append(mixed[..., None] % sizes)
        return mx.concatenate(out, axis=-1)

    def __call__(self, ids: mx.array, st: PLEState) -> mx.array:
        rows = self.rows(ids, st)  # also advances st.history
        host = _HOST_ROWS.get()
        if host is not None:
            w, sc, b = host
            t0 = self.ngram_embedding[0]
            return mx.concatenate(
                [
                    mx.dequantize(
                        w[i].view(mx.uint32),
                        sc[i].view(mx.bfloat16),
                        b[i].view(mx.bfloat16),
                        group_size=t0.group_size,
                        bits=t0.bits,
                    )
                    for i in range(len(self.ngram_embedding))
                ],
                axis=-1,
            )
        return mx.concatenate([t(rows[..., i]) for i, t in enumerate(self.ngram_embedding)], axis=-1)

    def host_rows(self, ids: np.ndarray, past: np.ndarray) -> np.ndarray:
        """rows() on the host, numpy int64 (same wrapping multiply, xor, floor mod)."""
        B, S = ids.shape
        n, eos = self.n, self.eos
        h = np.concatenate([past, ids], axis=1).astype(np.int64)
        tokens = [h[:, n - 1 :]]
        blocked = np.zeros((B, S), dtype=bool)
        for s in range(1, n):
            back = h[:, n - 1 - s : n - 1 - s + S]
            tokens.append(np.where(blocked, eos, back))
            blocked = blocked | (back == eos)
        mults, sizes = self._np_mults, self._np_rows
        with np.errstate(over="ignore"):
            mixed = tokens[0] * mults[0]
            out = []
            for s in range(1, n):
                mixed = np.bitwise_xor(mixed, tokens[s] * mults[s])
                out.append(mixed[..., None] % sizes[(s - 1) * self.heads : s * self.heads])
        return np.concatenate(out, axis=-1)


class PLE(nn.Module):
    """Per-layer n-gram embedding, gated per stream against the hidden streams."""

    def __init__(self, c: Qwen4Config, table_rows: list[int], ple_index: int):
        super().__init__()
        hc_dim = c.hc_count * c.hidden_size
        q = (c.group_size, c.bits)
        self.ple_embedding = NGramEmbedding(c, table_rows, ple_index)
        self.key_proj = QLinear(c.ple_embed_dim, hc_dim, *q)
        self.value_proj = QLinear(c.ple_embed_dim, c.hidden_size, *q)
        self.norm_key = Norm(hc_dim, c.rms_norm_eps, group_size=c.hidden_size)
        self.norm_query = Norm(hc_dim, c.rms_norm_eps, group_size=c.hidden_size)
        self.norm_conv = Norm(hc_dim, c.rms_norm_eps, group_size=c.hidden_size)
        self.conv1d = nn.Module()
        self.conv1d.weight = mx.zeros((hc_dim, c.ple_conv_kernel_size, 1), dtype=mx.bfloat16)
        self.hc, self.d = c.hc_count, c.hidden_size
        self.dilation = c.ngram_size
        self.conv_state_len = (c.ple_conv_kernel_size - 1) * self.dilation

    def __call__(self, h: mx.array, ids: mx.array, st: PLEState) -> mx.array:
        emb = self.ple_embedding(ids, st)
        key = self.norm_key(self.key_proj(emb)).reshape(*emb.shape[:-1], self.hc, self.d)
        value = self.value_proj(emb)
        query = self.norm_query(h).reshape(*h.shape[:-1], self.hc, self.d)

        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*h.shape)

        x = self.norm_conv(gated)
        past = st.conv if st.conv is not None else mx.zeros((x.shape[0], self.conv_state_len, x.shape[-1]), x.dtype)
        full = mx.concatenate([past, x], axis=1)
        st.conv = mx.contiguous(full[:, -self.conv_state_len :])
        if keeping_steps():
            record_steps(st, "conv", window_steps(full, self.conv_state_len))
        conv = nn.silu(mx.conv1d(full, self.conv1d.weight, dilation=self.dilation, groups=x.shape[-1]))
        return gated + conv


class GatedResidual(nn.Module):
    """Reads the 4 streams into one input; with `inject`, also gives per-stream write weights."""

    def __init__(self, c: Qwen4Config, inject: bool = True, use_kernels: bool = True):
        super().__init__()
        self.use_kernels = use_kernels
        hc_dim = c.hc_count * c.hidden_size
        down = c.hc_lowrank + (c.hc_count if inject else 0)
        self.hc_norm = Norm(hc_dim, c.rms_norm_eps, group_size=c.hidden_size)
        self.input_mix_weight_down = QLinear(hc_dim, down, c.group_size, c.bits)
        self.input_mix_weight_up = QLinear(c.hc_lowrank, hc_dim, c.group_size, c.bits)
        self.hc, self.d, self.lowrank, self.inject = c.hc_count, c.hidden_size, c.hc_lowrank, inject

    def __call__(self, h: mx.array):
        """h: (..., hc * d). Returns the mixed input (..., d), and (..., hc) write weights."""
        return self.read(h)[1:] if self.inject else self.read(h)[1]

    def read(self, h: mx.array, residual: tuple | None = None):
        """As __call__, after adding a pending block output `residual` (x, inject) to the streams.
        Returns (h, mixed, inject); inject is None without `inject`."""
        if self.use_kernels and (h.size == h.shape[-1] or one_row_at_a_time()):
            dn, up = self.input_mix_weight_down, self.input_mix_weight_up
            down = ((dn.weight, dn.scales, dn.biases), dn.group_size, dn.bits)
            upq = ((up.weight, up.scales, up.biases), up.group_size, up.bits)
            if hc_read.fits(h, self.d, down, upq, self.lowrank):
                h, _, mixed, inject = hc_read.read(
                    h, self.hc_norm.weight, self.hc_norm.eps, self.d, down, upq, self.lowrank, *(residual or ())
                )
                return h, mixed, inject if self.inject else None
        fused = self.use_kernels and streams.fits(h, self.d)
        if fused:
            h, normed = streams.add_and_norm_streams(
                h, self.hc_norm.weight, self.hc_norm.eps, self.d, *(residual or ())
            )
        else:
            if residual is not None:
                h = _add_to_streams(h, *residual)
            normed = self.hc_norm(h)
        down = self.input_mix_weight_down(normed)
        w = nn.silu(down[..., : self.lowrank] / self.hc)
        inject = 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc) if self.inject else None
        gate = self.input_mix_weight_up(w)
        if fused:
            mixed = streams.mix_streams(gate, normed, self.d)
        else:
            w = mx.sigmoid(gate).reshape(*gate.shape[:-1], self.hc, self.d)
            mixed = (w * normed.reshape(*normed.shape[:-1], self.hc, self.d)).mean(axis=-2)
        return h, mixed, inject


class DecoderLayer(nn.Module):
    def __init__(self, c: Qwen4Config, index: int, table_rows: list[int] | None, options: Qwen4Options):
        super().__init__()
        self.kind = c.layer_types[index]
        if self.kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(c, options.use_kernels)
        else:
            self.self_attn = Attention(c, options.use_kernels, options.kv_bits)
        self.mlp = MoE(c, options.use_kernels)
        if table_rows is not None:
            self.ple = PLE(c, table_rows, c.ple_layer_ids.index(index + 1))
        self.attn_hyper_connection = GatedResidual(c, use_kernels=options.use_kernels)
        self.mlp_hyper_connection = GatedResidual(c, use_kernels=options.use_kernels)

    def __call__(self, h: mx.array, ids: mx.array, st: LayerState, pos, n_blocks: int = 0) -> mx.array:
        """pos: position of the first new token (int, or a (1,) array in the compiled step)."""
        h, residual = self.step(h, None, ids, st, pos, n_blocks)
        return _add_to_streams(h, *residual)

    def step(self, h: mx.array, residual, ids: mx.array, st: LayerState, pos, n_blocks: int = 0):
        """The layer on streams h with the previous layer's output `residual` still to add.
        Returns (h, residual): the next read adds it, fused with its norm."""
        if st.ple is not None:
            if residual is not None:
                h, residual = _add_to_streams(h, *residual), None
            h = h + self.ple(h, ids, st.ple)
        h, x, inject = self.attn_hyper_connection.read(h, residual)
        if self.kind == "linear_attention":
            out = self.linear_attn(x, st.mixer)
        else:
            out = self.self_attn(x, st.mixer, pos, n_blocks)
        h, x, inject2 = self.mlp_hyper_connection.read(h, (out, inject))
        return h, (self.mlp(x), inject2)


def _add_to_streams(h: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    """Add x to each of the hc streams, scaled by that stream's weight."""
    return h + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


class Body(nn.Module):
    def __init__(self, c: Qwen4Config, ple_table_rows: dict[int, list[int]], options: Qwen4Options):
        super().__init__()
        self.embed_tokens = QEmbedding(c.vocab_size, c.hidden_size, c.group_size, c.bits)
        self.layers = [DecoderLayer(c, i, ple_table_rows.get(i), options) for i in range(c.num_hidden_layers)]
        self.hyper_connection_mixer = GatedResidual(c, inject=False, use_kernels=options.use_kernels)
        self.hc = c.hc_count

    def __call__(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int = 0) -> mx.array:
        return self.finish(self.start(ids, cache[:1], pos, n_blocks), ids, cache[1:], pos, n_blocks)

    def start(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int = 0) -> tuple:
        """The embedding and layer 0 (cache: its state alone): the streams and layer 0's output still to add."""
        h = mx.tile(self.embed_tokens(ids), (1, 1, self.hc))
        h, residual = self.layers[0].step(h, None, ids, cache[0], pos, n_blocks)
        return (h, *residual)

    def finish(self, carry: tuple, ids: mx.array, cache: list[LayerState], pos, n_blocks: int = 0) -> mx.array:
        """Layers 1 on and the final mixer, from what start returned; cache: those layers' states."""
        h, *residual = carry
        for layer, st in zip(self.layers[1:], cache, strict=True):
            h, residual = layer.step(h, residual, ids, st, pos, n_blocks)
        h, mixed, _ = self.hyper_connection_mixer.read(h, residual)
        if returning_hidden():  # the MTP head reads the streams before the final mixer
            return mixed, h
        return mixed


def stack_groups_in_place(groups) -> None:
    """Hold each group's parts in one buffer at module.attr, their parameters made views of it."""
    for module, attr, parts in groups:
        if same_quantization(parts):
            object.__setattr__(module, attr, stack_in_place(parts))


def layer_stack_groups(layer) -> list:
    """Every stack of a decoder layer, in one fixed order."""
    mixer = layer.linear_attn if layer.kind == "linear_attention" else layer.self_attn
    return layer.mlp.stack_groups() + mixer.stack_groups()


class Qwen4(Runtime, nn.Module):
    def __init__(self, c: Qwen4Config, ple_table_rows: dict[int, list[int]], options: Qwen4Options | None = None):
        super().__init__()
        self.config = c
        self.options = options or Qwen4Options()
        self.model = Body(c, ple_table_rows, self.options)
        self.lm_head = QLinear(c.hidden_size, c.vocab_size, c.group_size, c.bits)

    split_at = 1  # start() runs layer 0, finish() the rest

    def __call__(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int | None = None, inputs=()) -> mx.array:
        """ids: (B, S) new tokens at positions pos.. Returns scores (B, S, vocab). Callers outside
        use forward(), which owns the position. inputs: host-gathered n-gram rows."""
        return self.finish(self.start(ids, cache[:1], pos, n_blocks), ids, cache[1:], pos, n_blocks, inputs)

    def start(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int | None = None) -> tuple:
        return self.model.start(ids, cache, pos, n_blocks or 0)

    def finish(self, carry, ids, cache: list[LayerState], pos, n_blocks: int | None = None, inputs=()) -> mx.array:
        mark = _HOST_ROWS.set(tuple(inputs) if inputs else None)
        try:
            out = self.model.finish(carry, ids, cache, pos, n_blocks or 0)
        finally:
            _HOST_ROWS.reset(mark)
        cut = (lambda x: x[:, -1:]) if last_logits_only() else (lambda x: x)
        if returning_hidden():
            return self.lm_head(cut(out[0])), out[1]
        return self.lm_head(cut(out))

    def detach_host_tables(self, path) -> int:
        """Serve the n-gram tables from numpy maps of the file at `path`; returns the bytes kept out of MLX."""
        from breakaway.tables import PageReader, mapped_shape, safetensors_index

        index = safetensors_index(path)
        freed = 0
        self._host_layers = []
        for li, layer in enumerate(self.model.layers):
            if not hasattr(layer, "ple"):
                continue
            e = layer.ple.ple_embedding
            maps = {}
            for f in ("weight", "scales", "biases"):
                tabs = []
                for i, q in enumerate(e.ngram_embedding):
                    suffix = f".ple.ple_embedding.ngram_embedding.{i}.{f}"
                    name = next((k for k in index if k.endswith(suffix) and f".layers.{li}." in k), None)
                    if name is None:
                        raise ValueError(f"parameters missing: layers.{li}{suffix}")
                    entry = index[name]
                    want = (*q[f].shape[:-1], q[f].shape[-1] * q[f].itemsize)
                    if mapped_shape(entry) != want:
                        raise ValueError(f"{name}: expected shape {want}, got {mapped_shape(entry)} ({entry['dtype']})")
                    tabs.append(
                        np.memmap(
                            entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"], shape=mapped_shape(entry)
                        )
                    )
                    freed += q[f].nbytes
                    q.pop(f)
                maps[f] = tabs
            object.__setattr__(e, "_maps", maps)
            object.__setattr__(e, "_pages", PageReader([(m, i) for tabs in maps.values() for i, m in enumerate(tabs)]))
            self._host_layers.append(li)
        if len(self._host_layers) != 1:
            raise ValueError(f"host gather handles one n-gram layer; this model has {len(self._host_layers)}")
        import gc

        gc.collect()
        return freed

    def forward(
        self,
        tokens,
        cache,
        keep_steps: bool = False,
        with_hidden: bool = False,
        inputs: tuple = (),
        last_logits: bool = False,
    ):
        if getattr(self, "_host_layers", None) and not inputs:
            jobs = _DEFER.get()
            inputs = self._host_inputs(tokens, cache) if jobs is None else self._placeholder_inputs(tokens, cache, jobs)
        return super().forward(
            tokens, cache, keep_steps=keep_steps, with_hidden=with_hidden, inputs=inputs, last_logits=last_logits
        )

    def finish_step(self, carry, tokens, cache, inputs: tuple = ()):
        if getattr(self, "_host_layers", None) and not inputs:
            jobs = _DEFER.get()
            inputs = self._host_inputs(tokens, cache) if jobs is None else self._placeholder_inputs(tokens, cache, jobs)
        return super().finish_step(carry, tokens, cache, inputs)

    @property
    def layer_major(self) -> bool:
        """Whether a prompt runs through prefill(), a layer at a time, as pooled experts need."""
        return bool(self.options.expert_slots)

    def prefill(self, tokens, cache, chunk: int, cancel=None, on_hidden=None):
        from .pool import prefill

        return prefill(self, tokens, cache, chunk, cancel, on_hidden)

    def pool_experts(self, path, weights: dict) -> dict:
        """Keep options.expert_slots routed experts a layer in memory; returns weights with the pools' slots."""
        from .pool import attach

        return attach(self, path, weights)

    def read_pages_ahead(self, ids: list, start: int, block: int, cancel=None) -> None:
        """Read in the background, block by block, the table pages that gathering ids[start:] will touch."""
        if not getattr(self, "_host_layers", None):
            return
        (li,) = self._host_layers
        e = self.model.layers[li].ple.ple_embedding
        past = ([e.eos] * (e.n - 1) + list(ids[max(0, start - e.n + 1) : start]))[-(e.n - 1) :]

        def blocks():
            rows = e.host_rows(np.array([ids[start:]], dtype=np.int64), np.array([past], dtype=np.int64))
            for a in range(0, rows.shape[1], block):
                yield rows[:, a : a + block]

        e._pages.read_ahead(blocks, cancel)

    def _host_inputs(self, tokens, cache):
        (li,) = self._host_layers
        st = cache.states[li].ple
        ids = np.array(tokens.astype(mx.int32)).astype(np.int64)
        past = np.array(st.history).astype(np.int64)
        e = self.model.layers[li].ple.ple_embedding
        rows = e.host_rows(ids, past)
        e._pages.read(rows)
        B, S, T = rows.shape
        out, t = [], time.perf_counter()
        for f in ("weight", "scales", "biases"):
            out.append(np.stack([e._maps[f][i][rows[..., i].reshape(-1)] for i in range(T)]))
        e._pages.copied(B * S, time.perf_counter() - t)
        return tuple(mx.array(g.reshape(T, B, S, -1)) for g in out)

    @property
    def gathers_on_host(self) -> bool:
        return bool(getattr(self, "_host_layers", None))

    def deferring(self, build):
        """build() with host gathers deferred to placeholder rows. Returns (result, fill); fill()
        gathers and writes the rows, and must run before anything that reads them is evaluated."""
        # Pooled experts read each layer's picks while the step is built, so its rows can't come later.
        if not getattr(self, "_host_layers", None) or self.options.expert_slots:
            return build(), lambda: None
        jobs = []
        mark = _DEFER.set(jobs)
        try:
            out = build()
        finally:
            _DEFER.reset(mark)
        return out, partial(self._fill_host_inputs, jobs)

    def _placeholder_inputs(self, tokens, cache, jobs):
        (li,) = self._host_layers
        e = self.model.layers[li].ple.ple_embedding
        B, S = tokens.shape
        bufs = [
            np.empty((len(e.ngram_embedding), B, S, e._maps[f][0].shape[1]), dtype=np.uint8)
            for f in ("weight", "scales", "biases")
        ]
        jobs.append((tokens, cache.states[li].ple.history, e, bufs))
        # A copy would leave fill() writing buffers the GPU never reads.
        return tuple(mx.from_dlpack(b, copy=False) for b in bufs)

    @staticmethod
    def _fill_host_inputs(jobs):
        """Write the deferred gathers in place; the jobs keep their buffers alive as long as fill is."""
        for tokens, history, e, bufs in jobs:
            # Converted on the host: an op on tokens would queue behind work already dispatched after it.
            ids = np.array(tokens).astype(np.int64)
            past = np.array(history).astype(np.int64)
            rows = e.host_rows(ids, past)
            e._pages.read(rows)
            for f, buf in zip(("weight", "scales", "biases"), bufs):
                for i in range(rows.shape[-1]):
                    buf[i] = e._maps[f][i][rows[..., i]]

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    @property
    def max_context(self) -> int:
        return self.config.max_position_embeddings

    # make_cache's cap when none is given: the longest context the quality tests cover.
    default_context = 65_536

    def stack(self) -> None:
        """Stack same-input projections after loading. Parameters become views of the stacked buffers."""
        if self.options.use_kernels and self.options.stack_projections:
            for layer in self.model.layers:
                stack_groups_in_place(layer_stack_groups(layer))
                # MLX would otherwise keep the replaced buffers in its cache.
                mx.clear_cache()

    def new_states(self, capacity: int) -> list[LayerState]:
        layers = []
        for layer in self.model.layers:
            if layer.kind == "linear_attention":
                la = layer.linear_attn
                mixer = DeltaNetState(
                    conv=mx.zeros((1, la.kernel - 1, la.conv_dim), dtype=mx.bfloat16),
                    state=mx.zeros((1, la.n_v, la.dv, la.dk), dtype=mx.float32),
                )
            else:
                mixer = AttentionState()
                layer.self_attn.allocate(mixer, capacity, 1, mx.bfloat16)
            ple = None
            if hasattr(layer, "ple"):
                p, e = layer.ple, layer.ple.ple_embedding
                ple = PLEState(
                    history=mx.full((1, e.n - 1), e.eos, dtype=mx.int32),
                    conv=mx.zeros((1, p.conv_state_len, p.hc * p.d), dtype=mx.bfloat16),
                )
            layers.append(LayerState(mixer, ple))
        return layers

    def compiles(self, position: int, S: int, capacity: int) -> bool:
        """Several tokens within the indexer budget stay on the prompt path, closer to float32."""
        return S == 1 or position + S > self.config.indexer_budget or self.options.exact_short_calls

    def decode_variant(self, position: int, capacity: int) -> int:
        """Key blocks the indexer scores in the one-token step at `position`: none within the budget."""
        if position + 1 <= self.config.indexer_budget:
            return 0
        size = self.options.decode_band
        band = min(-(-(position + 1) // size) * size, capacity)
        return band // self.config.indexer_compress_ratio
