"""Qwen4 (qwen4_moe, text) module tree.

Attribute names match the checkpoint's tensor names, so weights load by name
with no renaming. Layer by layer:

    h (4 streams of hidden_size)
      -> [layer 2 only] PLE: add a gated n-gram embedding
      -> attn_hyper_connection: mix the 4 streams into one input x
      -> linear_attn (Gated DeltaNet) or self_attn (QSA), on x
      -> add the result back to each stream with its own weight
      -> mlp_hyper_connection, mlp (mixture of experts), add back
    after the last layer: hyper_connection_mixer merges the 4 streams, lm_head scores the vocab.
"""

import math
import os
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from breakaway.nn import Norm, QEmbedding, QExperts, QLinear, _row_ids, qmatmul, same_quantization, stack_in_place

from breakaway.kernels import block_scores
from breakaway.kernels.norm_rope import norm_rope
from breakaway.kernels.delta_rule import delta_rule_kernel, delta_rule_steps_kernel
from breakaway.kernels import block_select, hc_read, moe_fused, router, sparse_attend, streams
from breakaway.kernels.moe_tail import fits as tail_fits, moe_tail
from breakaway.kernels.indexed_attention import indexed_attention
from breakaway.kernels.deltanet_prep import deltanet_prep, fits as prep_fits, norm_gate
from breakaway.kernels.deltanet_step import deltanet_step, fits as step_fits
from breakaway.runtime import (
    Runtime,
    index_range,
    keeping_steps,
    one_row_at_a_time,
    record_steps,
    rows_apart,
    last_logits_only,
    returning_hidden,
    window_steps,
)

from . import ngram
from .cache import DEFAULT_PART_MAX_LEN, AttentionState, DeltaNetState, LayerState, PLEState
from .config import Qwen4Config



@dataclass(frozen=True)
class Qwen4Options:
    """How one model instance runs. Fixed at construction."""

    # Our Metal kernels where we have them. Off: plain MLX ops only, the same ops as
    # the reference's plain path (tests/test_twin.py).
    use_kernels: bool = True
    # One-token calls through a compiled step with the position as data. Off: the
    # uncompiled path, the same ops as the prompt path.
    compile_decode: bool = True
    # Positions per compiled variant of the decode step above the indexer budget.
    decode_band: int = 8192
    # Calls of 2 to 4 tokens (checking guesses) give each token exactly what a
    # one-token call gives (breakaway.runtime.one_row_at_a_time): guesses checked
    # with them accept exactly the plain greedy output. Slower: several weights are
    # read once per row. Measured (test_short_calls_are_row_by_row): longer calls
    # are not exact at every position (5-7 and 9-15 differ; 8 and 16 only past the
    # indexer budget).
    exact_short_calls: bool = False
    # With use_kernels, projections that read the same input are stacked after
    # loading (MoE.stack): one launch instead of two or three, the same bits.
    stack_projections: bool = True
    # The n-gram tables' rows gathered on the host (Qwen4.detach_host_tables) instead
    # of by MLX from wrapped file maps: the 11.5 GB tables leave MLX's active memory
    # and its gc line. Measured (64x2 slots at 60K, 16 snapshots, 3 interleaved pairs):
    # 21.8 vs 22.9 ms a round, the same tokens. Needs a loaded file (load()).
    host_gather: bool = True


# Calls of up to this many rows use the stacked DeltaNet in-projections (GatedDeltaNet.stack).
# Measured on the real weights of all 30 layers (2,048 in; 8,192, 4,096, 32 and 32 out): one
# product over the stacked buffer equals the four separate ones bit for bit at 1 to 3 rows on
# the uniform 4-bit file and 1 to 5 on the unsloth file (8-bit); past that MLX picks another
# kernel for the wider product and the last bits move.
_DN_STACKED_ROWS = 3
# The same for attention's q, k, v and indexer projections (Attention.stack): up to this
# many rows the stacked product equals the four (test_attention_stack_is_the_four_products).
_ATT_STACKED_ROWS = 3


# Indexer scores through kernels/block_scores (not bit-identical: another sum order).
_SCORE_KERNEL = os.environ.get("BREAKAWAY_SCORE_KERNEL", "0") == "1"
# q/k norms + rope through kernels/norm_rope (same bits, one launch per tensor).
_NORM_ROPE = os.environ.get("BREAKAWAY_NORM_ROPE", "0") == "1"


class GatedDeltaNet(nn.Module):
    """Linear attention: a fixed-size state per head, updated once per token."""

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

    def stack(self) -> None:
        """qkv, z, b and a read the same input: one buffer, one product for short
        calls (_DN_STACKED_ROWS), same bits. Parameters become views of it."""
        parts = [self.in_proj_qkv, self.in_proj_z, self.in_proj_b, self.in_proj_a]
        if same_quantization(parts):
            object.__setattr__(self, "_in", stack_in_place(parts))

    def prep(self, src: mx.array, mixed: mx.array, past: mx.array):
        """From the in-projection's qkv part `mixed` (B, S, conv_dim) (src: the array
        it is the first columns of) and the window `past` (B, kernel - 1, conv_dim):
        the joined window, the next call's window, and q, k, v. With kernels, one
        launch (kernels.deltanet_prep), bit-identical to the ops below."""
        B, S, _ = mixed.shape
        # L2-normalize q and k; fold the 1/sqrt(dk) read-out scale into q.
        inv = self.dk**-0.5
        eps = 1e-6 * inv**2
        if self.use_kernels and self.dk == self.dv and prep_fits(self.conv_dim, self.key_dim, self.dk, self.kernel):
            return deltanet_prep(src, past, self.conv1d.weight, self.key_dim, self.dk, eps, inv**2, inv)

        # Short causal convolution over time, one filter per channel. It needs the
        # last (kernel - 1) inputs of the previous call.
        conv_in = mx.concatenate([past, mixed], axis=1)
        window = mx.contiguous(conv_in[:, -(self.kernel - 1):])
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
        stacked = self.__dict__.get("_in")
        if stacked is not None and x.size // x.shape[-1] <= _DN_STACKED_ROWS and not one_row_at_a_time():
            p = self.in_proj_qkv
            src = qmatmul(x, *stacked, p.group_size, p.bits)
            at = [self.conv_dim, self.conv_dim + self.n_v * self.dv, self.conv_dim + self.n_v * self.dv + self.n_v]
            mixed, z, b, a = mx.split(src, at, axis=-1)
            z_src, z_offset = src, self.conv_dim  # z read in place by the gate kernel
        else:
            mixed = self.in_proj_qkv(x)
            z = self.in_proj_z(x)
            b = self.in_proj_b(x)
            a = self.in_proj_a(x)
            src = mixed
            z_src, z_offset = z, 0

        past = state.conv
        if past is None:
            past = mx.zeros((B, self.kernel - 1, self.conv_dim), dtype=x.dtype)
        keep = keeping_steps()
        if (self.use_kernels and self.gate_act is mx.sigmoid and not (keep and S == 1)
                and step_fits(S, self.key_dim, self.n_k, self.n_v, self.dk, self.dv, self.kernel, x.dtype, state.state)):
            # A few tokens: everything between the two projections in one launch
            # (kernels.deltanet_step), bit for bit the ops below.
            if src is mixed:
                zba = ((z, 0), (b, 0), (a, 0))
            else:
                zv = self.conv_dim + self.n_v * self.dv
                zba = ((src, self.conv_dim), (src, zv), (src, zv + self.n_v))
            inv = self.dk**-0.5
            out, state.state, state.conv, conv_in, *steps = deltanet_step(
                src, past, self.conv1d.weight, self.key_dim, self.n_k, self.n_v, self.dk, 1e-6 * inv**2, inv**2, inv,
                *zba, self.A_log, self.dt_bias, state.state, self.norm.weight, self.norm.eps, steps=keep)
            if keep:
                record_steps(state, "conv", window_steps(conv_in, self.kernel - 1))
                record_steps(state, "state", steps[0])
            return self.out_proj(out)
        conv_in, state.conv, q, k, v = self.prep(src, mixed, past)
        if keeping_steps():
            record_steps(state, "conv", window_steps(conv_in, self.kernel - 1))

        beta = mx.sigmoid(b)  # how much of each new value to write, per head
        decay = mx.exp(-mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a + self.dt_bias))

        if keeping_steps():
            # Per row, the same arithmetic as one-token steps; also the state after each token.
            rule = delta_rule_steps_kernel if self.use_kernels else partial(delta_rule, steps=True)
            out, state.state, steps = rule(q, k, v, decay, beta, state.state)
            record_steps(state, "state", steps)
        else:
            rule = delta_rule_kernel if self.use_kernels else delta_rule
            out, state.state = rule(q, k, v, decay, beta, state.state)
        return self.out_proj(self.norm_gate(out, z, z_src, z_offset))

    def norm_gate(self, y: mx.array, z: mx.array, z_src: mx.array, z_offset: int) -> mx.array:
        """The output: each head of y (B, S, n_v, dv) normalized, gated by z (B, S, n_v * dv),
        which is z_src's columns from z_offset. With kernels, one launch reading z in
        place (kernels.deltanet_prep.norm_gate), bit-identical to the ops below."""
        B, S = y.shape[:2]
        if self.use_kernels and self.gate_act is mx.sigmoid and prep_fits(self.conv_dim, self.key_dim, self.dv, self.kernel):
            return norm_gate(y, self.norm.weight, self.norm.eps, z_src, z_offset)
        out = mx.fast.rms_norm(y, self.norm.weight, self.norm.eps)
        out = out * self.gate_act(z.reshape(B, S, self.n_v, self.dv).astype(mx.float32))
        return out.astype(y.dtype).reshape(B, S, -1)


def delta_rule(q, k, v, decay, beta, state, steps: bool = False):
    """Gated delta rule, one token at a time. steps: also return the state after
    each token but the last, (T - 1, B, n_v, dv, dk).

    Per value head, the state S is a (dv, dk) matrix. For each token:
        S = decay * S                       forget a little
        S = S + beta * (v - S k) k^T        move S's answer for key k toward v
        y = S q                             read with the query
    Key heads are shared: value head h uses key head h // (n_v / n_k).
    """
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
            # Left as one graph, a long prompt keeps every step's state alive
            # (2,304 tokens: 5.2 GB). Evaluating in pieces changes no value. Never
            # reached inside a compiled step (at most 16 tokens).
            mx.eval(state, ys)
        if steps and t + 1 < T:
            kept.append(state)
    if steps:
        return mx.stack(ys, axis=1), state, mx.stack(kept)
    return mx.stack(ys, axis=1), state


class Indexer(nn.Module):
    """Scores blocks of past tokens so QSA attends to the best ones only.

    Past tokens are grouped in blocks of r (compress ratio). Each block gets one
    key: the mean of its r indexer keys. A query scores every complete block
    (sum over indexer heads of relu(q . block_key)), keeps the top budget / r
    blocks, and attends to their tokens plus the tokens of its own unfinished block.
    """

    def __init__(self, c: Qwen4Config, use_kernels: bool = True):
        super().__init__()
        self.use_kernels = use_kernels
        out = (c.indexer_n_heads + c.indexer_kv_heads) * c.indexer_head_dim
        self.index_qk_proj = QLinear(c.hidden_size, out, c.group_size, c.bits)
        self.q_layernorm = Norm(c.indexer_head_dim, c.rms_norm_eps)
        self.k_layernorm = Norm(c.indexer_head_dim, c.rms_norm_eps)
        self.n_heads, self.dim = c.indexer_n_heads, c.indexer_head_dim
        self.budget, self.r = c.indexer_budget, c.indexer_compress_ratio
        self.rope_dims, self.theta = int(c.head_dim * c.partial_rotary_factor), c.rope_theta

    def rope(self, x: mx.array, offset: int) -> mx.array:
        return mx.fast.rope(x, self.rope_dims, traditional=False, base=self.theta, scale=1.0, offset=offset)

    def _add_keys(self, raw_k: mx.array, st: AttentionState, L: int) -> mx.array:
        """Write this call's indexer keys at position L; store, at every new row t, the
        pooled key of the block of r rows ending at t. Only rows that end a complete
        block are read. Returns all keys so far."""
        S, r = raw_k.shape[1], self.r
        st.index_keys = _write(st.index_keys, raw_k, L, axis=1)
        keys = st.index_keys[:, : L + S]
        start = L - (r - 1)
        rows = keys[:, max(start, 0):]
        if start < 0:  # before the first token: zeros
            rows = mx.pad(rows, [(0, 0), (-start, 0), (0, 0)])
        rows = mx.contiguous(rows)
        B, m, d = rows.shape
        windows = mx.as_strided(rows, (B, S, r, d), (m * d, d, d, 1))
        pooled = windows.astype(mx.float32).mean(axis=2).astype(keys.dtype)
        # A block's key gets the rotary position of the block's first token.
        new_blocks = self.rope(self.k_layernorm(pooled), offset=start)
        st.block_keys = _write(st.block_keys, new_blocks, L, axis=1)
        return keys

    def __call__(self, x: mx.array, st: AttentionState, offset: int, qk: mx.array | None = None):
        """New tokens at positions offset.. . Returns (positions, valid) of shape
        (B, S, (k + 1) * r), or None when every past token fits in the budget (plain
        causal attention)."""
        B, S, _ = x.shape
        r = self.r
        qk = self.index_qk_proj(x) if qk is None else qk  # qk: from Attention's stacked product
        split = self.n_heads * self.dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.dim)
        keys = self._add_keys(qk[..., split:].reshape(B, S, self.dim), st, offset)
        kv_len = keys.shape[1]
        if kv_len <= self.budget:
            return None

        n_blocks = kv_len // r
        block_keys = st.block_keys[:, r - 1 : n_blocks * r : r]
        q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), offset).astype(mx.float32)

        # A query at position p sees only blocks that are complete at p.
        n_complete = mx.broadcast_to((offset + 1 + mx.arange(S)) // r, (B, S))
        all_visible = offset + 1 >= n_blocks * r
        scores = self._block_scores(q, block_keys)  # (B, S, n_blocks)
        cols = mx.arange(n_blocks)
        if not all_visible:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        return self._select(scores, cols, n_complete, kv_len - S + mx.arange(S)[:, None], kv_len - 1)

    def _select(self, scores, cols, n_complete, last_visible, last_row):
        """Top budget / r blocks, then the query's own unfinished block, as token positions."""
        B, S, n_blocks = scores.shape
        r = self.r
        k = min(self.budget // r, n_blocks)
        if self.use_kernels and block_select.fits(n_blocks, k) and cols.size == n_blocks:
            # cols is 0..n_blocks-1 at both callers: the kernel's block ids are the columns.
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
        """q (B, heads, S, dim) float32 against block keys (B, n, dim): the sum over
        heads of relu(q . key), scaled. (B, S, n). In a short call that must match
        one-token calls, per row: the matmul's and the head sum's rounding both
        depend on the row count (measured: same blocks picked, in another order)."""
        keys_t = block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
        score = lambda qi: mx.maximum(qi @ keys_t, 0).sum(axis=1) / math.sqrt(self.dim)  # noqa: E731
        S = q.shape[2]
        if S == 1 or not one_row_at_a_time():
            return score(q)
        # Each row contiguous, as a one-token call's q is: a strided row takes
        # another matmul path, rounded differently (measured).
        return mx.concatenate([score(mx.contiguous(q[:, :, i : i + 1])) for i in range(S)], axis=1)

    def decode(self, x: mx.array, st: AttentionState, pos: mx.array, nb: int, qk: mx.array | None = None):
        """S new tokens at positions pos.. (pos an array), fixed shapes for the compiled
        step. Scores the first nb key blocks. Returns the selection, or None when
        nb == 0 (the step covers only positions within the budget: plain attention)."""
        B, S, _ = x.shape
        r = self.r
        qk = self.index_qk_proj(x) if qk is None else qk  # qk: from Attention's stacked product
        split = self.n_heads * self.dim
        q = qk[..., :split].reshape(B, S, self.n_heads, self.dim)
        raw_k = qk[..., split:].reshape(B, S, self.dim)
        st.index_keys = mx.slice_update(st.index_keys, raw_k, pos, axes=(1,))

        # Pooled key of the block of r rows ending at each new row (rows before 0 are zeros).
        at = pos + index_range(S)  # positions of the new tokens
        rows = at[:, None] + index_range(1 - r, 1)  # (S, r)
        window = mx.take(st.index_keys, mx.maximum(rows, 0).flatten(), axis=1).reshape(B, S, r, -1)
        window = mx.where((rows >= 0)[None, :, :, None], window, mx.zeros_like(window))
        pooled = window.astype(mx.float32).mean(axis=2).astype(raw_k.dtype)
        if self.use_kernels and _NORM_ROPE and B == 1:
            n = self.k_layernorm
            block_key = norm_rope(pooled, n.weight, n.eps, pos - (r - 1), self.rope_dims, self.theta, 1, self.dim, self.dim)
            block_key = block_key.reshape(B, S, self.dim)
        else:
            block_key = self.rope(self.k_layernorm(pooled), offset=pos - (r - 1))
        st.block_keys = mx.slice_update(st.block_keys, block_key, pos, axes=(1,))
        if nb == 0:
            return None

        # Score the first nb blocks (a band that covers the positions); later ones are masked.
        if self.use_kernels and _NORM_ROPE and B == 1:
            n = self.q_layernorm
            q = norm_rope(qk, n.weight, n.eps, pos, self.rope_dims, self.theta, self.n_heads, self.dim, self.dim)
            q = q.astype(mx.float32)
        else:
            q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), pos).astype(mx.float32)
        n_complete = mx.broadcast_to(((at + 1) // r)[None], (B, S))
        cols = index_range(nb)
        if self.use_kernels and _SCORE_KERNEL and block_scores.fits(q, st.block_keys, nb, r):
            # One launch, only the blocks that exist, keys read in place (kernels/block_scores.py).
            scores = block_scores.scores(mx.contiguous(q), st.block_keys, n_complete, nb, r, math.sqrt(self.dim))
        else:
            block_keys = st.block_keys[:, r - 1 : nb * r : r]
            scores = self._block_scores(q, block_keys)  # (B, S, nb)
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        # One selection for all rows. The scores above are per row where the call
        # must match one-token calls (_block_scores); the selection then is too:
        # MLX's argpartition is a merge sort whose blocks and merges depend only on
        # the sorted axis, each row its own threadgroups (sort.cpp, MLX v0.32.5),
        # and the rest is elementwise (test_indexer_select_rows_are_one_call_per_row).
        return self._select(scores, cols, n_complete, at[:, None], st.max_len - 1)


def _rowwise_matmul(a: mx.array, b: mx.array, axis: int) -> mx.array:
    """a @ b; per row of `axis` in a short call that must match one-token calls
    (a float32 product's rounding depends on the row count)."""
    if not one_row_at_a_time() or a.shape[axis] == 1:
        return a @ b
    idx = [slice(None)] * a.ndim
    rows = []
    for i in range(a.shape[axis]):
        idx[axis] = slice(i, i + 1)
        rows.append(mx.contiguous(a[tuple(idx)]) @ b)
    return mx.concatenate(rows, axis=axis)


def _write(buf: mx.array, x: mx.array, start: int, axis: int) -> mx.array:
    """buf with x written at `start` along `axis` (in place when buf has no other user)."""
    return mx.slice_update(buf, x, mx.array([start], dtype=mx.int32), axes=(axis,))


class Attention(nn.Module):
    """QSA: grouped-query attention over the positions the indexer picks."""

    def __init__(self, c: Qwen4Config, use_kernels: bool = True):
        super().__init__()
        self.use_kernels = use_kernels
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

    def rope(self, x: mx.array, offset: int) -> mx.array:
        return mx.fast.rope(x, self.rope_dims, traditional=False, base=self.theta, scale=1.0, offset=offset)

    def allocate(self, st: AttentionState, capacity: int, batch: int, dtype) -> None:
        """Every buffer for `capacity` positions (the runtime grows them later)."""
        T = capacity
        st.keys = mx.zeros((batch, self.n_kv, T, self.head_dim), dtype=dtype)
        st.values = mx.zeros((batch, self.n_kv, T, self.head_dim), dtype=dtype)
        st.index_keys = mx.zeros((batch, T, self.indexer.dim), dtype=dtype)
        st.block_keys = mx.zeros((batch, T, self.indexer.dim), dtype=dtype)

    def stack(self) -> None:
        """q, k, v and the indexer's projection read the same input: one buffer, one
        product for short calls (_ATT_STACKED_ROWS), same bits. Parameters become views of it."""
        parts = [self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj]
        if same_quantization(parts):
            object.__setattr__(self, "_in", stack_in_place(parts))

    def _projections(self, x):
        """(q with its gate, k, v, the indexer's qk or None): one stacked product where
        it is bit for bit the four (stack), else three (the indexer makes its own)."""
        stacked = self.__dict__.get("_in")
        if stacked is not None and x.size // x.shape[-1] <= _ATT_STACKED_ROWS and not one_row_at_a_time():
            p = self.q_proj
            out = qmatmul(x, *stacked, p.group_size, p.bits)
            nq, nk = self.q_proj.weight.shape[0], self.k_proj.weight.shape[0]
            q, k, v, qk = mx.split(out, [nq, nq + nk, nq + 2 * nk], axis=-1)
            # Checking guesses, the indexer computes its product per row (_decode: rows_apart),
            # which a several-row product does not give bit for bit (measured: other tokens).
            return q, k, v, (None if keeping_steps() and x.size > x.shape[-1] else qk)
        return self.q_proj(x), self.k_proj(x), self.v_proj(x), None

    def _qkv(self, x, offset, proj=None):
        B, S, _ = x.shape
        qf, kf, vf, _ = proj if proj is not None else self._projections(x)
        # Each head's q_proj output is [query (head_dim), output gate (head_dim)].
        q, gate = mx.split(qf.reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        if self.use_kernels and _NORM_ROPE and B == 1:
            # norm + rope + transpose in one launch per tensor, q and k read in place.
            off = offset if isinstance(offset, mx.array) else mx.array([offset], mx.int32)
            D = self.head_dim
            q = norm_rope(qf, self.q_norm.weight, self.q_norm.eps, off, self.rope_dims, self.theta, self.n_heads, D, 2 * D)
            k = norm_rope(kf, self.k_norm.weight, self.k_norm.eps, off, self.rope_dims, self.theta, self.n_kv, D, D)
            v = vf.reshape(B, S, self.n_kv, -1).transpose(0, 2, 1, 3)
            return q, k, v, gate
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(kf.reshape(B, S, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = vf.reshape(B, S, self.n_kv, -1).transpose(0, 2, 1, 3)
        return self.rope(q, offset), self.rope(k, offset), v, gate

    def __call__(self, x: mx.array, st: AttentionState, pos, n_blocks: int = 0) -> mx.array:
        """New tokens x at position `pos`: a Python int on the prompt path, a (1,)
        array inside a compiled short step (which scores n_blocks key blocks)."""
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
        st.keys = _write(st.keys, k, L, axis=2)
        st.values = _write(st.values, v, L, axis=2)
        k, v = st.keys[:, :, : L + S], st.values[:, :, : L + S]

        selection = self.indexer(x, st, L, proj[3])
        if selection is None:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask="causal" if S > 1 else None
            )
        elif S == 1:
            out = self._attend_selected(q, k, v, *selection)
        else:
            out = self._attend_selections(q, st, k, v, *selection)
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _attend_selections(self, q, st, k, v, tok, valid):
        """Several queries, each over its own selection. With kernels: one kernel that
        reads only the selected rows of the cache buffers (indexed_attention), so cost
        follows the selection, not the context. Otherwise (or where the kernel does
        not apply): attention over every row with the selection as a dense mask."""
        if self.use_kernels and q.shape[0] == 1:
            idx = mx.where(valid, tok, -1)[0]  # the kernel skips -1
            out = indexed_attention(q[0], st.keys[0], st.values[0], idx, self.scale)
            if out is not None:
                return out[None]
        return mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=_selection_mask(tok, valid, k.shape[2])
        )

    def _decode(self, x: mx.array, st: AttentionState, pos: mx.array, n_blocks: int) -> mx.array:
        """S tokens at positions pos.. (pos an array; S is small: one token, or a few
        guesses to check): write k, v in place, attend to the indexer's selection."""
        B, S, _ = x.shape
        proj = self._projections(x)
        q, k, v, gate = self._qkv(x, pos, proj)
        st.keys = mx.slice_update(st.keys, k, pos, axes=(2,))
        st.values = mx.slice_update(st.values, v, pos, axes=(2,))
        # Checking guesses (keeping steps), the indexer scores and picks per row, as
        # one-token calls do: picking blocks is a discrete choice, and near-tied
        # block scores rounded for a two-row call can pick other blocks (measured:
        # the largest flipped margin in checking calls, 1.625 at 33,448).
        with rows_apart(keeping_steps() and S > 1):
            selection = self.indexer.decode(x, st, pos, n_blocks, proj[3])
        if selection is None:
            # Within the budget: every past token, as plain attention over the first
            # `budget` rows with the rest masked (causally for several tokens).
            n = min(self.indexer.budget, st.max_len)
            mask = (index_range(n)[None] <= (pos + index_range(S))[:, None])[None, None]
            out = mx.fast.scaled_dot_product_attention(
                q, st.keys[:, :, :n], st.values[:, :, :n], scale=self.scale, mask=mask
            )
        elif S == 1:
            out = self._attend_selected(q, st.keys, st.values, *selection)
        elif B == 1:  # each token gathers its own selection: the tokens as batch entries, one gather and one attention
            out = self._attend_selected_rows(q, st.keys, st.values, *selection)
        else:
            tok, valid = selection
            out = mx.concatenate(
                [self._attend_selected(q[:, :, i : i + 1], st.keys, st.values, tok[:, i : i + 1], valid[:, i : i + 1])
                 for i in range(S)],
                axis=2,
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _attend_selected_rows(self, q, keys, values, tok, valid):
        """_attend_selected for each of S queries (batch 1), each over its own
        selection, in one gather and one attention call: the S queries become S
        batch entries. MLX's attention kernels work per (batch entry, kv head), and
        which kernel and block count it picks depends on the key count, head counts
        and head size, not the batch (scaled_dot_product_attention.cpp, MLX
        v0.32.5), so each row is what its own call gives, bit for bit."""
        if self.use_kernels and sparse_attend.rows_fit(q, keys, tok):
            return sparse_attend.attend_rows(q, keys, values, tok, valid, self.scale)
        _, _, T, D = keys.shape
        first = index_range(0, self.n_kv * T, T).reshape(1, -1, 1)
        rows = first + tok[0][:, None, :]  # (S, n_kv, n_sel)
        k = mx.take(keys.reshape(-1, D), rows, axis=0)
        v = mx.take(values.reshape(-1, D), rows, axis=0)
        out = mx.fast.scaled_dot_product_attention(
            q.transpose(2, 1, 0, 3), k, v, scale=self.scale, mask=valid[0][:, None, None, :]
        )
        return out.transpose(2, 1, 0, 3)  # (1, heads, S, head_dim)

    def _attend_selected(self, q, keys, values, tok, valid):
        """One query: gather only the selected positions' keys and values. With kernels,
        MLX's attention reading them in place (kernels.sparse_attend), bit for bit."""
        if self.use_kernels and sparse_attend.fits(q, keys, tok[:, :1]):
            return sparse_attend.attend(q, keys, values, tok[:, :1], valid[:, :1], self.scale)
        B, _, T, D = keys.shape
        first = index_range(0, B * self.n_kv * T, T).reshape(B, -1, 1)
        rows = first + tok[:, :1]
        k = mx.take(keys.reshape(-1, D), rows, axis=0)
        v = mx.take(values.reshape(-1, D), rows, axis=0)
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=valid[:, None])


def _selection_mask(tok: mx.array, valid: mx.array, kv_len: int) -> mx.array:
    """The selection as a dense boolean mask (B, 1, S, kv_len)."""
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


# Calls of up to this many rows (tokens, over the whole batch) use the stacked shared-expert product
# (MoE.stack). Measured at Qwen4's shapes (2,048 in; 512, 512 and 1 out): stacked
# equals separate bit for bit at 1 to 3 rows; from 4 to 16 (and 32 on) MLX's
# kernel choice for the 1,025-wide product gives other last bits.
_STACKED_ROWS = 3


class Experts(nn.Module):
    # From this many (token, expert) pairs on, rows are sorted by expert first.
    SORT_FROM = 64

    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        n, d, w = c.num_experts, c.hidden_size, c.moe_intermediate_size
        self.gate_proj = QExperts(n, d, w, *q)
        self.up_proj = QExperts(n, d, w, *q)
        self.down_proj = QExperts(n, w, d, *q)

    def stack(self) -> None:
        """Hold gate and up in one buffer (their parameters become views of it), so
        decoding reads both in one launch. Bit for bit the same products."""
        if same_quantization([self.gate_proj, self.up_proj]):
            object.__setattr__(self, "_gate_up", stack_in_place([self.gate_proj, self.up_proj]))

    def __call__(self, x: mx.array, idx: mx.array, both: mx.array | None = None) -> mx.array:
        """x: (B, S, 1, 1, d); idx: (B, S, k). Returns (B, S, k, 1, d). both: (B, S, 2k),
        idx then idx + num_experts, if the router made it (stacked gate and up)."""
        sort = idx.size >= self.SORT_FROM
        ids = idx
        if sort:
            # Group rows by expert so each expert's matrix is read once for all its tokens.
            k = idx.shape[-1]
            flat = idx.flatten()
            order = mx.argsort(flat)
            x, ids = x.flatten(0, -3)[order // k], flat[order]
        stacked = self.__dict__.get("_gate_up")
        if stacked is not None and not sort:
            # One launch for both: gate experts then up experts, end to end in one
            # buffer (stack), so up's expert e is row num_experts + e.
            k = ids.shape[-1]
            both = mx.gather_qmm(
                x, *stacked, lhs_indices=_row_ids(tuple(x.shape[:-2])),
                rhs_indices=both if both is not None else mx.concatenate([ids, ids + self.gate_proj.weight.shape[0]], axis=-1),
                transpose=True, group_size=self.gate_proj.group_size, bits=self.gate_proj.bits,
            )
            hidden = nn.silu(both[..., :k, :, :]) * both[..., k:, :, :]
        else:
            hidden = nn.silu(self.gate_proj(x, ids, sort)) * self.up_proj(x, ids, sort)
        out = self.down_proj(hidden, ids, sort)
        if sort:
            out = mx.unflatten(out[mx.argsort(order)], 0, idx.shape)
        return out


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
        """The router weight in float32, transposed, converted once (not per token).
        Kept outside the parameter tree; weights never change after loading."""
        w = self.__dict__.get("_router32")
        if w is None:
            w = self.gate.weight.astype(mx.float32).T
            mx.eval(w)
            object.__setattr__(self, "_router32", w)
        return w

    def __call__(self, x: mx.array) -> mx.array:
        # Router in float32: score all experts, keep the top k, softmax over those k only.
        if self.use_kernels and router.logits_fit(x, self.gate.weight) and (x.size == x.shape[-1] or keeping_steps()):
            # One token, or a checking call (keep_steps) of up to router.LOGITS_ROWS:
            # one launch from the stored weight, each token's scores as its
            # one-token call computes them. Other short calls (a prompt's last
            # chunk) keep MLX's matmul, as the reference computes them.
            logits = router.logits(x, self.gate.weight)
        else:
            logits = _rowwise_matmul(x.astype(mx.float32), self._router_weight(), axis=1)
        fused = self._fused() if self.use_kernels else None
        rows = x.size // x.shape[-1]
        if fused is not None and (rows == 1 or (one_row_at_a_time() and rows * self.top_k < Experts.SORT_FROM)) \
                and moe_fused.fits(x, logits, self.top_k, *fused):
            # Calls whose every product is a one-row product (decode steps, checking
            # calls built a row at a time): routing, both experts and the tail in two
            # launches (kernels.moe_fused), bit for bit the ops below.
            return moe_fused.moe(x, logits, self.top_k, *fused)
        both = None
        if self.use_kernels and router.fits(logits, self.top_k):
            # The same, one launch (kernels.router); stacked experts also take
            # the picks into the up half.
            stacked = "_gate_up" in self.switch_mlp.__dict__ and logits.size // logits.shape[-1] * self.top_k < Experts.SORT_FROM
            idx, weights, *rest = router.route(logits, self.top_k, stacked=stacked)
            both = rest[0] if rest else None
        else:
            idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
            weights = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)

        # Each token visits its k experts: (B, S, 1, 1, d) against k expert matrices.
        xe = mx.expand_dims(x, (-2, -3))
        routed = self.switch_mlp(xe, idx, both).squeeze(-2)  # (B, S, k, d)

        s = self.shared_expert
        stacked = self.__dict__.get("_shared_in")
        if stacked is not None and x.size // x.shape[-1] <= _STACKED_ROWS and not one_row_at_a_time():
            # gate, up and the shared expert's gate row in one product (stack).
            # Up to _STACKED_ROWS rows, where it is bit for bit the separate products.
            w = s.gate_proj.weight.shape[0]
            sin = mx.quantized_matmul(x, *stacked, transpose=True, group_size=s.gate_proj.group_size, bits=s.gate_proj.bits)
            g, u, gate, gate_src, gate_at = sin[..., :w], sin[..., w : 2 * w], sin[..., 2 * w :], sin, 2 * w
        else:
            g, u, gate = s.gate_proj(x), s.up_proj(x), self.shared_expert_gate(x)
            gate_src, gate_at = gate, 0
        shared = s.down_proj(nn.silu(g) * u)
        if self.use_kernels and tail_fits(routed, weights, shared):
            # The same, one launch (kernels.moe_tail); the gate logit read in place.
            return moe_tail(routed, weights, gate_src, shared, gate_at)
        routed = (routed * weights[..., None]).sum(axis=-2).astype(x.dtype)
        return routed + mx.sigmoid(gate) * shared

    def _fused(self):
        """The four quantized matrices kernels.moe_fused reads, each ((w, scales, biases),
        group_size, bits), once both stacks are built (stack); else None."""
        gu, si = self.switch_mlp.__dict__.get("_gate_up"), self.__dict__.get("_shared_in")
        if gu is None or si is None:
            return None
        m, s = self.switch_mlp, self.shared_expert
        q = lambda l: (l.group_size, l.bits)  # noqa: E731
        return (
            (gu, *q(m.gate_proj)), (si, *q(s.gate_proj)),
            ((m.down_proj.weight, m.down_proj.scales, m.down_proj.biases), *q(m.down_proj)),
            ((s.down_proj.weight, s.down_proj.scales, s.down_proj.biases), *q(s.down_proj)),
        )

    def stack(self) -> None:
        """Stack the projections that read the same input (Experts.stack; the shared
        expert's gate, up and gate row): fewer launches per token, same bits."""
        self.switch_mlp.stack()
        s = self.shared_expert
        if same_quantization([s.gate_proj, s.up_proj, self.shared_expert_gate]):
            object.__setattr__(self, "_shared_in", stack_in_place([s.gate_proj, s.up_proj, self.shared_expert_gate]))


# Host gather (Qwen4Options.host_gather): rows of the n-gram tables gathered on the host
# from numpy maps of the file and passed into the call as inputs, so MLX never wraps
# the 11.5 GB tables (a wrapped buffer counts in MLX's active memory and against its
# gc line: allocator.cpp make_buffer). (weight, scales, biases) uint8, each
# (n_tables, B, S, bytes).
_HOST_ROWS: ContextVar = ContextVar("host_rows", default=None)
# Set while Qwen4.deferring builds: forward calls take placeholder rows and append
# their gather jobs here instead of waiting for their tokens.
_DEFER: ContextVar = ContextVar("defer_host_gather", default=None)


class NGramEmbedding(nn.Module):
    """Hashed bigram and trigram tables: (ngram_size - 1) * heads_per_ngram tables.

    For token t, the bigram is (t, t-1) and the trigram is (t, t-1, t-2). Earlier
    tokens never cross an end-of-sequence token: a position before the last EOS
    reads as EOS, and so does anything before the start of the text.
    """

    def __init__(self, c: Qwen4Config, table_rows: list[int], ple_index: int):
        super().__init__()
        n_tables = (c.ngram_size - 1) * c.heads_per_ngram
        dims = c.ple_embed_dim // n_tables
        assert len(table_rows) == n_tables
        # 11.5 GB over 16 tables, 16 rows read per token: host tables (breakaway.tables).
        self.ngram_embedding = [QEmbedding(rows, dims, c.group_size, c.bits, host=True) for rows in table_rows]
        self.n, self.heads, self.eos = c.ngram_size, c.heads_per_ngram, c.eos_token_id
        seed = ngram.layer_seed(c.ngram_seed, ple_index)
        self._mults = mx.array(ngram.multipliers(c.vocab_size, c.ngram_size, seed), dtype=mx.int64)
        self._rows = mx.array(table_rows, dtype=mx.int64)
        self._np_mults = np.array(ngram.multipliers(c.vocab_size, c.ngram_size, seed), dtype=np.int64)
        self._np_rows = np.array(table_rows, dtype=np.int64)

    def rows(self, ids: mx.array, st: PLEState) -> mx.array:
        """Row in each table for each new token: (B, S, n_tables)."""
        B, S = ids.shape
        past = st.history if st.history is not None else mx.full((B, self.n - 1), self.eos, ids.dtype)
        history = mx.concatenate([past, ids], axis=1)
        st.history = mx.contiguous(history[:, -(self.n - 1):])
        if keeping_steps():
            record_steps(st, "history", window_steps(history, self.n - 1))
        h = history.astype(mx.int64)

        # tokens[s][t] = token s places back, or EOS if an EOS lies strictly between.
        tokens = [h[:, self.n - 1:]]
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
                [mx.dequantize(w[i].view(mx.uint32), sc[i].view(mx.bfloat16), b[i].view(mx.bfloat16),
                               group_size=t0.group_size, bits=t0.bits) for i in range(len(self.ngram_embedding))],
                axis=-1)
        return mx.concatenate([t(rows[..., i]) for i, t in enumerate(self.ngram_embedding)], axis=-1)

    def host_rows(self, ids: np.ndarray, past: np.ndarray) -> np.ndarray:
        """rows() on the host, numpy int64 (same wrapping multiply, xor, floor mod)."""
        B, S = ids.shape
        n, eos = self.n, self.eos
        h = np.concatenate([past, ids], axis=1).astype(np.int64)
        tokens = [h[:, n - 1:]]
        blocked = np.zeros((B, S), dtype=bool)
        for s in range(1, n):
            back = h[:, n - 1 - s: n - 1 - s + S]
            tokens.append(np.where(blocked, eos, back))
            blocked = blocked | (back == eos)
        mults, sizes = self._np_mults, self._np_rows
        with np.errstate(over="ignore"):
            mixed = tokens[0] * mults[0]
            out = []
            for s in range(1, n):
                mixed = np.bitwise_xor(mixed, tokens[s] * mults[s])
                out.append(mixed[..., None] % sizes[(s - 1) * self.heads: s * self.heads])
        return np.concatenate(out, axis=-1)


class PLE(nn.Module):
    """Per-layer n-gram embedding, gated against the current hidden streams.

    The n-gram embedding gives one value (added to every stream) and one key per
    stream. Each stream's gate is how well its normalized activations match its
    key. A dilated causal convolution then mixes in the last few positions.
    """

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
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)  # signed square root
        gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*h.shape)

        x = self.norm_conv(gated)
        past = st.conv if st.conv is not None else mx.zeros((x.shape[0], self.conv_state_len, x.shape[-1]), x.dtype)
        full = mx.concatenate([past, x], axis=1)
        st.conv = mx.contiguous(full[:, -self.conv_state_len:])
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
        """As __call__, after first adding a pending block output to the streams
        (residual: (x, inject), as _add_to_streams). Returns (h, mixed, inject),
        h being the streams after the add; inject is None without `inject`. With
        kernels the add and the norm are one fused pass, and so is the mix
        (kernels.streams); both bit-identical to the separate ops."""
        if self.use_kernels and (h.size == h.shape[-1] or one_row_at_a_time()):
            dn, up = self.input_mix_weight_down, self.input_mix_weight_up
            down = ((dn.weight, dn.scales, dn.biases), dn.group_size, dn.bits)
            upq = ((up.weight, up.scales, up.biases), up.group_size, up.bits)
            if hc_read.fits(h, self.d, down, upq, self.lowrank):
                # Every product one row at a time (decode steps, checking calls built a
                # row at a time): the whole read in two launches (kernels.hc_read), bit
                # for bit the ops below.
                h, _, mixed, inject = hc_read.read(h, self.hc_norm.weight, self.hc_norm.eps, self.d, down, upq,
                                                   self.lowrank, *(residual or ()))
                return h, mixed, inject if self.inject else None
        fused = self.use_kernels and streams.fits(h, self.d)
        if fused:
            h, normed = streams.add_and_norm_streams(h, self.hc_norm.weight, self.hc_norm.eps, self.d, *(residual or ()))
        else:
            if residual is not None:
                h = _add_to_streams(h, *residual)
            normed = self.hc_norm(h)
        down = self.input_mix_weight_down(normed)
        # Low-rank gate: one weight per stream per channel, in (0, 1). The last hc
        # outputs of the down projection: how strongly each stream takes the
        # result, in (0, 2).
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
            self.self_attn = Attention(c, options.use_kernels)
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
        """The layer on streams h with the previous layer's last block output still
        to add (residual: (x, inject), or None). Returns (h, residual): this layer's
        last output is left for the next read to add, which fuses the add with
        that read's norm."""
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
        self.layers = [
            DecoderLayer(c, i, ple_table_rows.get(i), options) for i in range(c.num_hidden_layers)
        ]
        self.hyper_connection_mixer = GatedResidual(c, inject=False, use_kernels=options.use_kernels)
        self.hc = c.hc_count

    def __call__(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int = 0) -> mx.array:
        h = self.embed_tokens(ids)
        h = mx.tile(h, (1, 1, self.hc))  # every stream starts as the token embedding
        residual = None
        for layer, st in zip(self.layers, cache, strict=True):
            h, residual = layer.step(h, residual, ids, st, pos, n_blocks)
        h, mixed, _ = self.hyper_connection_mixer.read(h, residual)
        if returning_hidden():  # the MTP head reads the streams before the final mixer
            return mixed, h
        return mixed


class Qwen4(Runtime, nn.Module):
    def __init__(self, c: Qwen4Config, ple_table_rows: dict[int, list[int]], options: Qwen4Options | None = None):
        super().__init__()
        self.config = c
        self.options = options or Qwen4Options()
        self.model = Body(c, ple_table_rows, self.options)
        self.lm_head = QLinear(c.hidden_size, c.vocab_size, c.group_size, c.bits)

    def __call__(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int | None = None, inputs=()) -> mx.array:
        """ids: (B, S) new tokens at positions pos.. pos + S - 1. Returns next-token
        scores (B, S, vocab). n_blocks: the compiled step's variant (decode_variant).
        Callers outside this class use forward(), which owns the position.
        inputs: host-gathered n-gram rows (detach_host_tables)."""
        mark = _HOST_ROWS.set(tuple(inputs) if inputs else None)
        try:
            out = self.model(ids, cache, pos, n_blocks or 0)
        finally:
            _HOST_ROWS.reset(mark)
        cut = (lambda x: x[:, -1:]) if last_logits_only() else (lambda x: x)  # Runtime.forward(last_logits=True)
        if returning_hidden():
            return self.lm_head(cut(out[0])), out[1]
        return self.lm_head(cut(out))

    def detach_host_tables(self, path) -> int:
        """Hand the n-gram tables to numpy maps of the file at `path` and drop the MLX
        arrays that wrapped them (load() does it with Qwen4Options.host_gather).
        Every later call gathers its rows on the host (forward). Returns the bytes
        MLX no longer holds."""
        from breakaway.tables import mapped_shape, safetensors_index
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
                    name = next(k for k in index if k.endswith(f".ple.ple_embedding.ngram_embedding.{i}.{f}")
                                and f".layers.{li}." in k)
                    entry = index[name]
                    tabs.append(np.memmap(entry["file"], dtype=np.uint8, mode="r", offset=entry["offset"],
                                          shape=mapped_shape(entry)))
                    freed += q[f].nbytes
                    q.pop(f)
                maps[f] = tabs
            object.__setattr__(e, "_maps", maps)
            self._host_layers.append(li)
        if len(self._host_layers) != 1:
            raise ValueError(f"host gather handles one n-gram layer; this model has {len(self._host_layers)}")
        import gc

        gc.collect()
        return freed

    def forward(self, tokens, cache, keep_steps: bool = False, with_hidden: bool = False, inputs: tuple = (),
                last_logits: bool = False):
        if getattr(self, "_host_layers", None) and not inputs:
            jobs = _DEFER.get()
            inputs = self._host_inputs(tokens, cache) if jobs is None else self._placeholder_inputs(tokens, cache, jobs)
        return super().forward(tokens, cache, keep_steps=keep_steps, with_hidden=with_hidden, inputs=inputs,
                               last_logits=last_logits)

    def _host_inputs(self, tokens, cache):
        """Waits for the tokens and the n-gram history (a host sync), then gathers."""
        (li,) = self._host_layers
        st = cache.states[li].ple
        ids = np.array(tokens.astype(mx.int32)).astype(np.int64)
        past = np.array(st.history).astype(np.int64)
        e = self.model.layers[li].ple.ple_embedding
        rows = e.host_rows(ids, past)  # (B, S, n_tables)
        B, S, T = rows.shape
        out = []
        for f in ("weight", "scales", "biases"):
            g = np.stack([e._maps[f][i][rows[..., i].reshape(-1)] for i in range(T)])
            out.append(mx.array(g.reshape(T, B, S, -1)))
        return tuple(out)

    def deferring(self, build):
        """build() with this model's host gathers deferred: each forward call it makes
        takes placeholder rows (numpy buffers wrapped without a copy, mx.from_dlpack)
        instead of waiting for its tokens. Returns (build's result, fill): fill() waits
        for those tokens, gathers on the host and writes the rows into the placeholders.
        It must run before anything that reads them is evaluated. A caller can then
        build a call whose tokens are still being computed and pay for the wait and
        the gather only if it dispatches the call (speculative._speculate: the round
        after an accepted guess is built before the guess is judged). Without host
        gather, fill does nothing."""
        if not getattr(self, "_host_layers", None):
            return build(), lambda: None
        jobs = []
        mark = _DEFER.set(jobs)
        try:
            out = build()
        finally:
            _DEFER.reset(mark)
        return out, partial(self._fill_host_inputs, jobs)

    def _placeholder_inputs(self, tokens, cache, jobs):
        """Rows to be written by _fill_host_inputs: the tokens and the n-gram history
        as they stand now (the history before this call advances it)."""
        (li,) = self._host_layers
        e = self.model.layers[li].ple.ple_embedding
        B, S = tokens.shape
        bufs = [np.empty((len(e.ngram_embedding), B, S, e._maps[f][0].shape[1]), dtype=np.uint8)
                for f in ("weight", "scales", "biases")]
        jobs.append((tokens, cache.states[li].ple.history, e, bufs))
        return tuple(mx.from_dlpack(b) for b in bufs)

    @staticmethod
    def _fill_host_inputs(jobs):
        """The deferred gathers: _host_inputs' rows, written in place. The jobs keep
        their buffers referenced for as long as fill is (the round holding it)."""
        for tokens, history, e, bufs in jobs:
            ids = np.array(tokens.astype(mx.int32)).astype(np.int64)
            past = np.array(history).astype(np.int64)
            rows = e.host_rows(ids, past)  # (B, S, n_tables)
            for f, buf in zip(("weight", "scales", "biases"), bufs):
                for i in range(rows.shape[-1]):
                    buf[i] = e._maps[f][i][rows[..., i]]

    # Engine machinery (forward, compiled one-token step, snapshots) is shared:
    # breakaway.runtime.Runtime. Qwen4 provides its states and its decode variants.

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    @property
    def max_context(self) -> int:
        return self.config.max_position_embeddings

    # make_cache's cap when none is given: the longest length the quality bar checks
    # (tests/test_quality.py::test_long_context_within_noise_floor, windows to 64K).
    default_context = 65_536

    def stack(self) -> None:
        """After the weights are read in: stack same-input projections (MoE.stack),
        if the options ask for it. Their parameters become views of the stacked
        buffers: names, shapes and values unchanged."""
        if self.options.use_kernels and self.options.stack_projections:
            for layer in self.model.layers:
                layer.mlp.stack()
                if layer.kind == "linear_attention":
                    layer.linear_attn.stack()
                else:
                    layer.self_attn.stack()
                # The originals are free now; MLX would keep them in its buffer
                # cache (measured: 6.8 GB held after loading).
                mx.clear_cache()

    def share_stacks(self, other: "Qwen4") -> None:
        """Run stacked on another instance's stacked buffers (MoE.stack), when this
        one was loaded on that one's parameters (load(..., weights=...) does not
        stack shared weights; stacking them would copy them a second time). Checks
        that every parameter it reads stacked is a view of them."""
        if not (self.options.use_kernels and self.options.stack_projections):
            return
        for mine, theirs in zip(self.model.layers, other.model.layers):
            a, b = mine.mlp, theirs.mlp
            for dst, src, attr, parts in (
                (a.switch_mlp, b.switch_mlp, "_gate_up", [b.switch_mlp.gate_proj, b.switch_mlp.up_proj]),
                (a, b, "_shared_in", [b.shared_expert.gate_proj, b.shared_expert.up_proj, b.shared_expert_gate]),
            ):
                stacked = src.__dict__.get(attr)
                if stacked is None and not same_quantization(parts):
                    continue  # never stacked: the layers differ in bits (MoE.stack)
                if stacked is None:
                    raise ValueError(f"the other instance is not stacked ({attr})")
                mine_parts = [dst.gate_proj, dst.up_proj] if attr == "_gate_up" else [
                    dst.shared_expert.gate_proj, dst.shared_expert.up_proj, dst.shared_expert_gate]
                for m, o in zip(mine_parts, parts):
                    if any(getattr(m, n) is not getattr(o, n) for n in ("weight", "scales", "biases")):
                        raise ValueError(f"not loaded on the other instance's parameters ({attr})")
                object.__setattr__(dst, attr, stacked)
            if mine.kind == "linear_attention":
                a, b = mine.linear_attn, theirs.linear_attn
                parts = [b.in_proj_qkv, b.in_proj_z, b.in_proj_b, b.in_proj_a]
                stacked = b.__dict__.get("_in")
                if stacked is None and not same_quantization(parts):
                    continue
                if stacked is None:
                    raise ValueError("the other instance is not stacked (_in)")
                for m, o in zip([a.in_proj_qkv, a.in_proj_z, a.in_proj_b, a.in_proj_a], parts):
                    if any(getattr(m, n) is not getattr(o, n) for n in ("weight", "scales", "biases")):
                        raise ValueError("not loaded on the other instance's parameters (_in)")
                object.__setattr__(a, "_in", stacked)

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
        """Several tokens within the indexer budget stay on the prompt path: the
        compiled form attends over a fixed, masked row count, and with 8 tokens its
        rounding measured 1.32x the prompt path's against float32 (bar 1.25x)."""
        return S == 1 or position + S > self.config.indexer_budget or self.options.exact_short_calls

    def decode_variant(self, position: int, capacity: int) -> int:
        """How many key blocks the indexer scores in the one-token step at `position`.
        Within the budget, none (plain attention). Above it, the blocks up to the end
        of the options.decode_band-sized band holding the position."""
        if position + 1 <= self.config.indexer_budget:
            return 0
        size = self.options.decode_band
        band = min(-(-(position + 1) // size) * size, capacity)
        return band // self.config.indexer_compress_ratio
