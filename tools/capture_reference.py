"""Record real inputs and outputs of Qwen4's parts from the reference (mlx-lm).

Runs the reference on a real prompt (this repository's own source code), records
what selected modules receive and return during the prefill call and a few
greedy decode steps, and saves everything to one safetensors file. Parity tests
feed the same inputs to our modules and compare outputs.

usage: python tools/capture_reference.py MODEL_DIR OUT.safetensors [--tokens N] [--decode-steps K]
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.qwen4_exp import layers as L
from mlx_lm.models.qwen4_exp import model as M

REPO = Path(__file__).resolve().parent.parent
# Layers whose parts are recorded: GDN, GDN + PLE, first QSA, a middle GDN, last QSA.
PART_LAYERS = {0, 1, 3, 20, 39}
# Layers whose outputs are recorded, to see whether error grows with depth.
DEPTH_LAYERS = {0, 9, 19, 39}

records: dict[str, mx.array] = {}
phase = ["prefill"]


def save(name: str, value) -> None:
    if isinstance(value, mx.array):
        records[f"{phase[0]}/{name}"] = value
    elif isinstance(value, (tuple, list)):
        for i, v in enumerate(value):
            save(f"{name}.{i}", v)


def wrap(cls, part: str, keep_inputs):
    original = cls.__call__

    def call(self, *args, **kwargs):
        out = original(self, *args, **kwargs)
        name = getattr(self, "_capture_name", None)
        if name is not None:
            for key, value in keep_inputs(args, kwargs).items():
                save(f"{name}/{part}/in.{key}", value)
            save(f"{name}/{part}/out", out)
        return out

    cls.__call__ = call


def tag_modules(model) -> None:
    for i, layer in enumerate(model.model.layers):
        if i in PART_LAYERS:
            layer.attn_hyper_connection._capture_name = f"layers.{i}.attn_hc"
            layer.mlp_hyper_connection._capture_name = f"layers.{i}.mlp_hc"
            layer.mlp._capture_name = f"layers.{i}.mlp"
            mixer = layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
            mixer._capture_name = f"layers.{i}.mixer"
            if layer.ple is not None:
                layer.ple._capture_name = f"layers.{i}.ple"
        if i in PART_LAYERS or i in DEPTH_LAYERS:
            layer._capture_name = f"layers.{i}"
    model.model.hyper_connection_mixer._capture_name = "final_mixer"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--tokens", type=int, default=300, help="prompt length in tokens")
    ap.add_argument("--decode-steps", type=int, default=3)
    args = ap.parse_args()

    first = lambda a, k: {"x": a[0]}
    wrap(L.GatedResidual, "call", first)
    wrap(L.GatedDeltaNet, "call", first)
    wrap(L.Attention, "call", first)
    wrap(L.SparseMoeBlock, "call", first)
    wrap(L.PLELayer, "call", lambda a, k: {"x": a[0], "ids": a[1]})
    wrap(L.DecoderLayer, "call", lambda a, k: {"x": a[0], "ids": k["ids"]})

    model, tok = load(args.model)
    tag_modules(model)

    source = "\n\n".join(p.read_text() for p in sorted((REPO / "breakaway").rglob("*.py")))
    source += "\n\n".join(p.read_text() for p in sorted((REPO / "tests").rglob("*.py")))
    ids = tok.encode(source)[: args.tokens]
    assert len(ids) == args.tokens, f"source has only {len(ids)} tokens"
    prompt = mx.array(ids)

    cache = model.make_cache()
    logits = model(prompt[None], cache=cache)
    save("logits", logits[:, -1:])
    save("ids", prompt)
    mx.eval(list(records.values()))

    token = mx.argmax(logits[:, -1], axis=-1)
    for step in range(args.decode_steps):
        phase[0] = f"decode{step}"
        save("ids", token)
        logits = model(token[:, None], cache=cache)
        save("logits", logits)
        mx.eval(list(records.values()))
        token = mx.argmax(logits[:, -1], axis=-1)

    meta = {"tokens": str(args.tokens), "decode_steps": str(args.decode_steps),
            "part_layers": json.dumps(sorted(PART_LAYERS)),
            "depth_layers": json.dumps(sorted(DEPTH_LAYERS))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(args.out, records, metadata=meta)
    print(f"saved {len(records)} arrays to {args.out}")


if __name__ == "__main__":
    main()
