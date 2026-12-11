"""Freeze the evaluation text: this repository's source at the time of writing,
cut to a fixed number of tokens. Run once; the outputs are committed.

usage: python tools/make_eval_text.py MODEL_DIR [--tokens N]
"""

import argparse
import json
from pathlib import Path

from mlx_lm.utils import load_tokenizer

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir")
    p.add_argument("--tokens", type=int, default=2560)
    args = p.parse_args()
    files = sorted((REPO / "breakaway").rglob("*.py")) + sorted((REPO / "bench").glob("*.py"))
    text = "".join(f"# file: {f.relative_to(REPO)}\n{f.read_text()}\n" for f in files)
    tok = load_tokenizer(Path(args.model_dir))
    ids = tok.encode(text)
    assert len(ids) >= args.tokens, f"source is only {len(ids)} tokens"
    ids = ids[: args.tokens]
    (DATA / "eval_text.txt").write_text(tok.decode(ids))
    (DATA / "eval_ids.json").write_text(json.dumps(ids))
    print(f"wrote {len(ids)} tokens")


if __name__ == "__main__":
    main()
