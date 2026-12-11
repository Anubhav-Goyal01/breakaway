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
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from breakaway.nn import Norm, QEmbedding, QExperts, QLinear

from breakaway.kernels.delta_rule import delta_rule_kernel
from . import ngram
from .cache import DEFAULT_PART_MAX_LEN, AttentionState, DeltaNetState, LayerState, PLEState, Qwen4Cache, Qwen4Snapshot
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

    def __call__(self, x: mx.array, state: DeltaNetState) -> mx.array:
        B, S, _ = x.shape
        mixed = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.n_v, self.dv)
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        # Short causal convolution over time, one filter per channel. It needs the
        # last (kernel - 1) inputs of the previous call.
        past = state.conv
        if past is None:
            past = mx.zeros((B, self.kernel - 1, self.conv_dim), dtype=x.dtype)
        conv_in = mx.concatenate([past, mixed], axis=1)
        state.conv = mx.contiguous(conv_in[:, -(self.kernel - 1):])
        conv_out = nn.silu(mx.conv1d(conv_in, self.conv1d.weight, groups=self.conv_dim))

        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.n_k, self.dk)
        k = k.reshape(B, S, self.n_k, self.dk)
        v = v.reshape(B, S, self.n_v, self.dv)

        # L2-normalize q and k; fold the 1/sqrt(dk) read-out scale into q.
        inv = self.dk**-0.5
        eps = 1e-6 * inv**2
        q = inv**2 * mx.fast.rms_norm(q, None, eps)
        k = inv * mx.fast.rms_norm(k, None, eps)

        beta = mx.sigmoid(b)  # how much of each new value to write, per head
        decay = mx.exp(-mx.exp(self.A_log.astype(mx.float32)) * nn.softplus(a + self.dt_bias))

        rule = delta_rule_kernel if self.use_kernels else delta_rule
        out, state.state = rule(q, k, v, decay, beta, state.state)
        out = mx.fast.rms_norm(out, self.norm.weight, self.norm.eps)
        out = (out * self.gate_act(z.astype(mx.float32))).astype(x.dtype)
        return self.out_proj(out.reshape(B, S, -1))


def delta_rule(q, k, v, decay, beta, state):
    """Gated delta rule, one token at a time.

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
    ys = []
    for t in range(T):
        state = state * decay[:, t, :, None, None]
        kt = k[:, t, :, None, :]
        delta = (v[:, t] - (state * kt).sum(axis=-1)) * beta[:, t, :, None]
        state = state + kt * delta[..., None]
        ys.append((state * q[:, t, :, None, :]).sum(axis=-1).astype(q.dtype))
    return mx.stack(ys, axis=1), state


class Indexer(nn.Module):
    """Scores blocks of past tokens so QSA attends to the best ones only.

    Past tokens are grouped in blocks of r (compress ratio). Each block gets one
    key: the mean of its r indexer keys. A query scores every complete block
    (sum over indexer heads of relu(q . block_key)), keeps the top budget / r
    blocks, and attends to their tokens plus the tokens of its own unfinished block.
    """

    def __init__(self, c: Qwen4Config):
        super().__init__()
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

    def __call__(self, x: mx.array, st: AttentionState, offset: int):
        """New tokens at positions offset.. . Returns (positions, valid) of shape
        (B, S, (k + 1) * r), or None when every past token fits in the budget (plain
        causal attention)."""
        B, S, _ = x.shape
        r = self.r
        qk = self.index_qk_proj(x)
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
        scores = q @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.dim)  # (B, S, n_blocks)
        cols = mx.arange(n_blocks)
        if not all_visible:
            scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        return self._select(scores, cols, n_complete, kv_len - S + mx.arange(S)[:, None], kv_len - 1)

    def _select(self, scores, cols, n_complete, last_visible, last_row):
        """Top budget / r blocks, then the query's own unfinished block, as token positions."""
        B, S, n_blocks = scores.shape
        r = self.r
        k = min(self.budget // r, n_blocks)
        top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
        best = mx.take_along_axis(scores, top, axis=-1)
        ids = mx.take_along_axis(mx.broadcast_to(cols, scores.shape), top, axis=-1)
        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r)).reshape(B, S, -1)
        picked = mx.concatenate([best > -mx.inf, mx.ones((B, S, 1), mx.bool_)], axis=-1)
        valid = mx.repeat(picked, r, axis=-1) & (tok <= last_visible)
        return mx.minimum(tok, last_row), valid

    def decode(self, x: mx.array, st: AttentionState, pos: mx.array, nb: int):
        """One token at position `pos` (an array), fixed shapes for the compiled step.
        Scores the first nb key blocks. Returns the selection, or None when nb == 0
        (the step covers only positions within the budget: plain attention)."""
        B = x.shape[0]
        r = self.r
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.dim
        q = qk[..., :split].reshape(B, 1, self.n_heads, self.dim)
        raw_k = qk[..., split:].reshape(B, 1, self.dim)
        st.index_keys = mx.slice_update(st.index_keys, raw_k, pos, axes=(1,))

        # Pooled key of the block of r rows ending here (rows before 0 count as zeros).
        rows = pos + mx.arange(1 - r, 1)
        window = mx.take(st.index_keys, mx.maximum(rows, 0), axis=1)
        window = mx.where((rows >= 0)[None, :, None], window, mx.zeros_like(window))
        pooled = window.astype(mx.float32).mean(axis=1, keepdims=True).astype(raw_k.dtype)
        block_key = self.rope(self.k_layernorm(pooled), offset=pos - (r - 1))
        st.block_keys = mx.slice_update(st.block_keys, block_key, pos, axes=(1,))
        if nb == 0:
            return None

        # Score the first nb blocks (a band that covers the position); later ones are masked.
        block_keys = st.block_keys[:, r - 1 : nb * r : r]
        q = self.rope(self.q_layernorm(q).transpose(0, 2, 1, 3), pos).astype(mx.float32)
        n_complete = mx.broadcast_to(((pos + 1) // r).reshape(1, 1), (B, 1))
        scores = q @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
        scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(self.dim)  # (B, 1, nb)
        cols = mx.arange(nb)
        scores = mx.where(cols < n_complete[..., None], scores, -mx.inf)
        return self._select(scores, cols, n_complete, pos, st.max_len - 1)


def _write(buf: mx.array, x: mx.array, start: int, axis: int) -> mx.array:
    """buf with x written at `start` along `axis` (in place when buf has no other user)."""
    return mx.slice_update(buf, x, mx.array([start], dtype=mx.int32), axes=(axis,))


class Attention(nn.Module):
    """QSA: grouped-query attention over the positions the indexer picks."""

    def __init__(self, c: Qwen4Config):
        super().__init__()
        q = (c.group_size, c.bits)
        # q_proj also carries the output gate, hence the factor 2.
        self.q_proj = QLinear(c.hidden_size, 2 * c.num_attention_heads * c.head_dim, *q)
        self.k_proj = QLinear(c.hidden_size, c.num_key_value_heads * c.head_dim, *q)
        self.v_proj = QLinear(c.hidden_size, c.num_key_value_heads * c.head_dim, *q)
        self.o_proj = QLinear(c.num_attention_heads * c.head_dim, c.hidden_size, *q)
        self.q_norm = Norm(c.head_dim, c.rms_norm_eps)
        self.k_norm = Norm(c.head_dim, c.rms_norm_eps)
        self.indexer = Indexer(c)
        self.n_heads, self.n_kv, self.head_dim = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        self.scale = c.head_dim**-0.5
        self.rope_dims, self.theta = int(c.head_dim * c.partial_rotary_factor), c.rope_theta

    def rope(self, x: mx.array, offset: int) -> mx.array:
        return mx.fast.rope(x, self.rope_dims, traditional=False, base=self.theta, scale=1.0, offset=offset)

    def allocate(self, st: AttentionState, max_len: int, batch: int, dtype) -> None:
        """Every buffer at max_len, once."""
        T = max_len
        st.keys = mx.zeros((batch, self.n_kv, T, self.head_dim), dtype=dtype)
        st.values = mx.zeros((batch, self.n_kv, T, self.head_dim), dtype=dtype)
        st.index_keys = mx.zeros((batch, T, self.indexer.dim), dtype=dtype)
        st.block_keys = mx.zeros((batch, T, self.indexer.dim), dtype=dtype)

    def _qkv(self, x, offset):
        B, S, _ = x.shape
        # Each head's q_proj output is [query (head_dim), output gate (head_dim)].
        q, gate = mx.split(self.q_proj(x).reshape(B, S, self.n_heads, -1), 2, axis=-1)
        gate = gate.reshape(B, S, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, S, self.n_kv, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, S, self.n_kv, -1).transpose(0, 2, 1, 3)
        return self.rope(q, offset), self.rope(k, offset), v, gate

    def __call__(self, x: mx.array, st: AttentionState, pos, n_blocks: int = 0) -> mx.array:
        """New tokens x at position `pos`: a Python int on the prompt path, a (1,)
        array inside the compiled one-token step (which scores n_blocks key blocks)."""
        if isinstance(pos, mx.array):
            return self._decode(x, st, pos, n_blocks)
        B, S, _ = x.shape
        L = pos
        if st.keys is None:
            self.allocate(st, max(DEFAULT_PART_MAX_LEN, L + S), B, x.dtype)
        if L + S > st.max_len:
            raise ValueError(f"cache full: {L} + {S} tokens > max_len {st.max_len}")
        q, k, v, gate = self._qkv(x, L)
        st.keys = _write(st.keys, k, L, axis=2)
        st.values = _write(st.values, v, L, axis=2)
        k, v = st.keys[:, :, : L + S], st.values[:, :, : L + S]

        selection = self.indexer(x, st, L)
        if selection is None:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask="causal" if S > 1 else None
            )
        elif S == 1:
            out = self._attend_selected(q, k, v, *selection)
        else:
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=self.scale, mask=_selection_mask(*selection, k.shape[2])
            )
        out = out.transpose(0, 2, 1, 3).reshape(B, S, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _decode(self, x: mx.array, st: AttentionState, pos: mx.array, n_blocks: int) -> mx.array:
        """One token at position `pos` (an array): write k, v in place, attend to the
        indexer's selection."""
        B = x.shape[0]
        q, k, v, gate = self._qkv(x, pos)
        st.keys = mx.slice_update(st.keys, k, pos, axes=(2,))
        st.values = mx.slice_update(st.values, v, pos, axes=(2,))
        selection = self.indexer.decode(x, st, pos, n_blocks)
        if selection is None:
            # Within the budget: every past token, as plain attention over the first
            # `budget` rows with the rest masked.
            n = min(self.indexer.budget, st.max_len)
            mask = (mx.arange(n) <= pos)[None, None, None]
            out = mx.fast.scaled_dot_product_attention(
                q, st.keys[:, :, :n], st.values[:, :, :n], scale=self.scale, mask=mask
            )
        else:
            out = self._attend_selected(q, st.keys, st.values, *selection)
        out = out.transpose(0, 2, 1, 3).reshape(B, 1, -1)
        return self.o_proj(out * mx.sigmoid(gate))

    def _attend_selected(self, q, keys, values, tok, valid):
        """One query: gather only the selected positions' keys and values."""
        B, _, T, D = keys.shape
        first = mx.arange(0, B * self.n_kv * T, T).reshape(B, -1, 1)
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

    def __call__(self, x: mx.array, idx: mx.array) -> mx.array:
        """x: (B, S, 1, 1, d); idx: (B, S, k). Returns (B, S, k, 1, d)."""
        sort = idx.size >= self.SORT_FROM
        ids = idx
        if sort:
            # Group rows by expert so each expert's matrix is read once for all its tokens.
            k = idx.shape[-1]
            flat = idx.flatten()
            order = mx.argsort(flat)
            x, ids = x.flatten(0, -3)[order // k], flat[order]
        hidden = nn.silu(self.gate_proj(x, ids, sort)) * self.up_proj(x, ids, sort)
        out = self.down_proj(hidden, ids, sort)
        if sort:
            out = mx.unflatten(out[mx.argsort(order)], 0, idx.shape)
        return out


class MoE(nn.Module):
    """Router picks experts_per_tok of num_experts; a gated shared expert always runs."""

    def __init__(self, c: Qwen4Config):
        super().__init__()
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
        logits = x.astype(mx.float32) @ self._router_weight()
        idx = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        weights = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)

        # Each token visits its k experts: (B, S, 1, 1, d) against k expert matrices.
        xe = mx.expand_dims(x, (-2, -3))
        routed = self.switch_mlp(xe, idx).squeeze(-2)  # (B, S, k, d)
        routed = (routed * weights[..., None]).sum(axis=-2).astype(x.dtype)

        s = self.shared_expert
        shared = s.down_proj(nn.silu(s.gate_proj(x)) * s.up_proj(x))
        return routed + mx.sigmoid(self.shared_expert_gate(x)) * shared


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
        self.ngram_embedding = [QEmbedding(rows, dims, c.group_size, c.bits) for rows in table_rows]
        self.n, self.heads, self.eos = c.ngram_size, c.heads_per_ngram, c.eos_token_id
        seed = ngram.layer_seed(c.ngram_seed, ple_index)
        self._mults = mx.array(ngram.multipliers(c.vocab_size, c.ngram_size, seed), dtype=mx.int64)
        self._rows = mx.array(table_rows, dtype=mx.int64)

    def rows(self, ids: mx.array, st: PLEState) -> mx.array:
        """Row in each table for each new token: (B, S, n_tables)."""
        B, S = ids.shape
        past = st.history if st.history is not None else mx.full((B, self.n - 1), self.eos, ids.dtype)
        history = mx.concatenate([past, ids], axis=1)
        st.history = mx.contiguous(history[:, -(self.n - 1):])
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
        rows = self.rows(ids, st)
        return mx.concatenate([t(rows[..., i]) for i, t in enumerate(self.ngram_embedding)], axis=-1)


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
        conv = nn.silu(mx.conv1d(full, self.conv1d.weight, dilation=self.dilation, groups=x.shape[-1]))
        return gated + conv


class GatedResidual(nn.Module):
    """Reads the 4 streams into one input; with `inject`, also gives per-stream write weights."""

    def __init__(self, c: Qwen4Config, inject: bool = True):
        super().__init__()
        hc_dim = c.hc_count * c.hidden_size
        down = c.hc_lowrank + (c.hc_count if inject else 0)
        self.hc_norm = Norm(hc_dim, c.rms_norm_eps, group_size=c.hidden_size)
        self.input_mix_weight_down = QLinear(hc_dim, down, c.group_size, c.bits)
        self.input_mix_weight_up = QLinear(c.hc_lowrank, hc_dim, c.group_size, c.bits)
        self.hc, self.d, self.lowrank, self.inject = c.hc_count, c.hidden_size, c.hc_lowrank, inject

    def __call__(self, h: mx.array):
        """h: (..., hc * d). Returns the mixed input (..., d), and (..., hc) write weights."""
        normed = self.hc_norm(h)
        down = self.input_mix_weight_down(normed)
        # Low-rank gate: one weight per stream per channel, in (0, 1).
        w = nn.silu(down[..., : self.lowrank] / self.hc)
        w = mx.sigmoid(self.input_mix_weight_up(w))
        w = w.reshape(*w.shape[:-1], self.hc, self.d)
        streams = normed.reshape(*normed.shape[:-1], self.hc, self.d)
        mixed = (w * streams).mean(axis=-2)
        if not self.inject:
            return mixed
        # The last hc outputs of the down projection: how strongly each stream takes the result, in (0, 2).
        inject = 2 * mx.sigmoid(down[..., self.lowrank :] / self.hc)
        return mixed, inject


class DecoderLayer(nn.Module):
    def __init__(self, c: Qwen4Config, index: int, table_rows: list[int] | None, options: Qwen4Options):
        super().__init__()
        self.kind = c.layer_types[index]
        if self.kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(c, options.use_kernels)
        else:
            self.self_attn = Attention(c)
        self.mlp = MoE(c)
        if table_rows is not None:
            self.ple = PLE(c, table_rows, c.ple_layer_ids.index(index + 1))
        self.attn_hyper_connection = GatedResidual(c)
        self.mlp_hyper_connection = GatedResidual(c)

    def __call__(self, h: mx.array, ids: mx.array, st: LayerState, pos, n_blocks: int = 0) -> mx.array:
        """pos: position of the first new token (int, or a (1,) array in the compiled step)."""
        if st.ple is not None:
            h = h + self.ple(h, ids, st.ple)
        x, inject = self.attn_hyper_connection(h)
        if self.kind == "linear_attention":
            out = self.linear_attn(x, st.mixer)
        else:
            out = self.self_attn(x, st.mixer, pos, n_blocks)
        h = _add_to_streams(h, out, inject)
        x, inject = self.mlp_hyper_connection(h)
        return _add_to_streams(h, self.mlp(x), inject)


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
        self.hyper_connection_mixer = GatedResidual(c, inject=False)
        self.hc = c.hc_count

    def __call__(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int = 0) -> mx.array:
        h = self.embed_tokens(ids)
        h = mx.tile(h, (1, 1, self.hc))  # every stream starts as the token embedding
        for layer, st in zip(self.layers, cache, strict=True):
            h = layer(h, ids, st, pos, n_blocks)
        return self.hyper_connection_mixer(h)


class Qwen4(nn.Module):
    def __init__(self, c: Qwen4Config, ple_table_rows: dict[int, list[int]], options: Qwen4Options | None = None):
        super().__init__()
        self.config = c
        self.options = options or Qwen4Options()
        self.model = Body(c, ple_table_rows, self.options)
        self.lm_head = QLinear(c.hidden_size, c.vocab_size, c.group_size, c.bits)

    def __call__(self, ids: mx.array, cache: list[LayerState], pos, n_blocks: int = 0) -> mx.array:
        """ids: (B, S) new tokens at positions pos.. pos + S - 1. Returns next-token
        scores (B, S, vocab). Callers outside this class use forward(), which owns
        the position."""
        return self.lm_head(self.model(ids, cache, pos, n_blocks))

    # The engine interface (breakaway.engine.LanguageModel).

    @property
    def vocab_size(self) -> int:
        return self.config.vocab_size

    def make_cache(self, max_len: int) -> Qwen4Cache:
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
                layer.self_attn.allocate(mixer, max_len, 1, mx.bfloat16)
            ple = None
            if hasattr(layer, "ple"):
                p, e = layer.ple, layer.ple.ple_embedding
                ple = PLEState(
                    history=mx.full((1, e.n - 1), e.eos, dtype=mx.int32),
                    conv=mx.zeros((1, p.conv_state_len, p.hc * p.d), dtype=mx.bfloat16),
                )
            layers.append(LayerState(mixer, ple))
        cache = Qwen4Cache(max_len, layers)
        mx.eval(cache.arrays())
        return cache

    def forward(self, tokens: mx.array, cache: Qwen4Cache) -> mx.array:
        tokens = tokens.astype(mx.int32)
        S = tokens.shape[1]
        if cache.position + S > cache.max_len:
            raise ValueError(f"cache full: {cache.position} + {S} tokens > max_len {cache.max_len}")
        if S == 1 and self.options.compile_decode:
            logits = self._decode_step(tokens, cache)
        else:
            logits = self(tokens, cache.layers, cache.position)
        cache.position += S
        # Make the logits depend on the whole new state, so whatever evaluates the
        # logits also computes the state. Some of it is not read by the logits
        # (below the indexer budget nothing reads the block keys): left lazy, each
        # step would keep its own version of those buffers queued until something
        # finally read them.
        return mx.depends(logits, cache.arrays())

    def snapshot(self, cache: Qwen4Cache) -> Qwen4Snapshot:
        return Qwen4Snapshot(cache.position, tuple(cache.recurrent_arrays()), len(cache.restores))

    def restore(self, cache: Qwen4Cache, snapshot: Qwen4Snapshot) -> None:
        # Attention entries before the snapshot's position must be the ones it saw:
        # the cache must not have gone back further than it since it was taken.
        lowest = min([cache.position, *cache.restores[snapshot.restores_seen:]])
        if snapshot.position > lowest:
            raise ValueError(
                f"snapshot at {snapshot.position} is stale: the cache has since been at {lowest} and rewritten"
            )
        cache.set_recurrent_arrays(snapshot.arrays)
        cache.position = snapshot.position
        cache.restores.append(snapshot.position)

    def clear_compiled(self) -> None:
        """Drop compiled decode steps, e.g. after swapping a part's code."""
        self.__dict__.pop("_compiled_steps", None)

    def _decode_step(self, tokens: mx.array, cache: Qwen4Cache) -> mx.array:
        """One token through a compiled step. The position is an input array, so one
        compiled function serves a whole band of options.decode_band positions; the band only
        sets how many key blocks the indexer scores. Positions within the indexer
        budget get their own variant (plain attention, no scoring)."""
        if cache.position + 1 <= self.config.indexer_budget:
            n_blocks = 0  # every past token fits the budget: no block scoring
        else:
            size = self.options.decode_band
            band = min(-(-(cache.position + 1) // size) * size, cache.max_len)
            n_blocks = band // self.config.indexer_compress_ratio
        steps = self.__dict__.setdefault("_compiled_steps", {})
        key = (cache.max_len, n_blocks)
        if key not in steps:
            shape = [(isinstance(st.mixer, AttentionState), st.ple is not None) for st in cache.layers]
            max_len = cache.max_len

            def step(tokens, pos, *arrays):
                layers = [
                    LayerState(AttentionState() if attn else DeltaNetState(), PLEState() if ple else None)
                    for attn, ple in shape
                ]
                view = Qwen4Cache(max_len, layers)
                view.set_arrays(arrays)
                logits = self(tokens, layers, pos, n_blocks)
                return (logits, *view.arrays())

            steps[key] = mx.compile(step)
        pos = mx.array([cache.position], dtype=mx.int32)
        logits, *arrays = steps[key](tokens, pos, *cache.arrays())
        cache.set_arrays(arrays)
        return logits
