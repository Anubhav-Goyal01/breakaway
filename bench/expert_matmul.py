"""Time 4-bit expert matmuls at real MoE sizes: one job per expert vs one grouped job.

Shapes default to Qwen4-35B-A3B: hidden 2048, expert width 512, 256 experts,
8 active per token, 4-bit affine, group size 64. One token, decode-style.

Weights for many layers are allocated so the reads come from memory, not cache.
For each layer, 8 random experts run the gate projection (hidden -> width):

- separate: 8 quantized_matmul jobs, one per expert
- grouped:  1 gather_qmm job covering all 8

All results are medians. Bytes counted are the 4-bit weights plus scales and biases.
"""

import argparse
import statistics
import time

import mlx.core as mx


def make_layers(layers, experts, width, hidden, group_size, bits):
    out = []
    for _ in range(layers):
        w = mx.random.normal((experts, width, hidden), dtype=mx.float16)
        out.append(mx.quantize(w, group_size=group_size, bits=bits))
        mx.eval(out[-1])
    return out


def expert_bytes(width, hidden, group_size, bits):
    groups = width * hidden // group_size
    return width * hidden * bits // 8 + groups * 2 * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--layers", type=int, default=40)
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--active", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=2048)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()

    gs, bits = args.group_size, args.bits
    layers = make_layers(args.layers, args.experts, args.width, args.hidden, gs, bits)
    x = mx.random.normal((1, args.hidden), dtype=mx.float16)
    mx.eval(x)

    def pick():
        return [mx.random.randint(0, args.experts, (args.active,)) for _ in layers]

    def separate(idx):
        outs = []
        for (w, s, b), ids in zip(layers, idx):
            for e in ids.tolist():
                outs.append(mx.quantized_matmul(x, w[e], s[e], b[e], True, gs, bits))
        return outs

    def grouped(idx):
        outs = []
        for (w, s, b), ids in zip(layers, idx):
            xi = mx.broadcast_to(x[None], (args.active, 1, args.hidden))
            outs.append(mx.gather_qmm(xi, w, s, b, rhs_indices=ids, transpose=True,
                                      group_size=gs, bits=bits))
        return outs

    def one(idx):
        outs = []
        for (w, s, b), ids in zip(layers, idx):
            e = ids[0].item()
            outs.append(mx.quantized_matmul(x, w[e], s[e], b[e], True, gs, bits))
        return outs

    results = {}
    for name, fn, per_layer in (("one expert", one, 1), ("separate x8", separate, args.active),
                                ("grouped x8", grouped, args.active)):
        idx = pick()
        mx.eval(idx)
        mx.eval(fn(idx))
        times = []
        for _ in range(args.runs):
            idx = pick()
            mx.eval(idx)
            outs = fn(idx)
            start = time.perf_counter()
            mx.eval(outs)
            times.append(time.perf_counter() - start)
        t = statistics.median(times)
        jobs = args.layers * per_layer if name != "grouped x8" else args.layers
        nbytes = args.layers * per_layer * expert_bytes(args.width, args.hidden, gs, bits)
        results[name] = (t, jobs, nbytes)

    eb = expert_bytes(args.width, args.hidden, gs, bits)
    print(f"expert matrix: {args.width}x{args.hidden} {bits}-bit, {eb / 1e3:.0f} KB, "
          f"{args.layers} layers, median of {args.runs}")
    for name, (t, jobs, nbytes) in results.items():
        print(f"{name:>12}: {t * 1e3:6.2f} ms, {jobs:4d} jobs, "
              f"{t / jobs * 1e6:6.2f} us/job, {nbytes / t / 1e9:5.0f} GB/s")


if __name__ == "__main__":
    main()
