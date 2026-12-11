"""Log how far our hidden state is from the reference's (fast kernels on) after
every layer, on the frozen evaluation text. A measurement, not a test: different
kernels round differently and the difference grows with depth.

usage: python tools/drift.py MODEL_DIR
"""

import argparse
import json
import sys
from pathlib import Path

import mlx.core as mx

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.reference import DATA, load_pair, set_reference_kernels  # noqa: E402
from tests.tolerance import errors  # noqa: E402

from breakaway.models.qwen4.cache import make_cache  # noqa: E402


def reference_layers(ref, ids):
    from mlx_lm.layers.attention import create_attention_mask
    from mlx_lm.layers.recurrent import create_ssm_mask

    m, cache = ref.model, ref.make_cache()
    h = m.embed_tokens(ids)
    mask = create_attention_mask(h, cache=cache[m.first_attention][0])
    conv_mask = create_ssm_mask(h, cache=cache[m.first_linear])
    h = mx.tile(h, (1, 1, m.hc))
    for layer, c in zip(m.layers, cache):
        h = layer(h, mask=mask, conv_mask=conv_mask, cache=c, ids=ids)
        mx.eval(h)
        yield h


def our_layers(ours, ids):
    h = mx.tile(ours.model.embed_tokens(ids), (1, 1, ours.model.hc))
    for layer, st in zip(ours.model.layers, make_cache(ours)):
        h = layer(h, ids, st)
        mx.eval(h)
        yield h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--tokens", type=int, default=2560)
    args = p.parse_args()
    ids = mx.array(json.loads((DATA / "eval_ids.json").read_text())[: args.tokens])[None]
    ref, ours, _ = load_pair(Path(args.model_dir))
    set_reference_kernels(ref, True)
    print("layer  max_rel   mean_rel   (ours vs reference, kernels on)")
    for i, (a, b) in enumerate(zip(our_layers(ours, ids), reference_layers(ref, ids))):
        print("%5d  %.2e  %.2e" % (i + 1, *errors(a, b)))


if __name__ == "__main__":
    main()
