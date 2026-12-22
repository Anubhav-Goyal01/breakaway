"""Choose the tokens the draft head can propose, from public source code and docs.

Every special and single-byte token is kept. The rest rank by their mean share
of each source, then ASCII before other tokens, then by id.

The shipped list weighs 13 folders equally: the model's chat template, Homebrew's
python 3.15.2, ruby 3.4.2, node 23.7.0, postgresql 16.9, boost 1.88.0 and
awscli 2.38.1, Go 1.23.1's src, the npm packages prisma 5.20.0 and tailwindcss 4.1.13,
macOS 27.2's /usr/share/vim and /System/Library/Perl, and transformers 5.27.0.

usage: python tools/make_draft_vocab.py MODEL_DIR SOURCE_DIR [SOURCE_DIR ...] [--tokens N]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

OUT = Path(__file__).resolve().parent.parent / "breakaway" / "models" / "qwen4" / "draft_vocab.npy"
MAX_BYTES = 200_000  # larger files are mostly generated tables


def texts(source: Path):
    """The UTF-8 files of a source, without git's own."""
    for f in sorted(source.rglob("*")):
        if ".git" in f.relative_to(source).parts:
            continue
        if f.is_file() and not f.is_symlink() and f.stat().st_size <= MAX_BYTES:
            try:
                yield f.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                pass


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model_dir", type=Path)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--tokens", type=int, default=65536)
    args = p.parse_args()
    config = json.loads((args.model_dir / "config.json").read_text())
    rows = config.get("text_config", config)["vocab_size"]
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    share = np.zeros(rows)
    for source in args.sources:
        counts = np.zeros(rows, np.int64)
        for text in texts(source):
            ids = tok.encode(text, add_special_tokens=False).ids
            counts += np.bincount(np.array(ids, np.int64), minlength=rows)
        if not counts.any():
            sys.exit(f"{source}: no tokens")
        print(f"{source}: {counts.sum()} tokens, {np.count_nonzero(counts)} distinct")
        share += counts / counts.sum() / len(args.sources)
    required, ascii_only = np.zeros((2, rows), bool)
    for i in range(tok.get_vocab_size()):
        required[i] = len(tok.id_to_token(i)) == 1
        ascii_only[i] = tok.decode([i], skip_special_tokens=False).isascii()
    required[list(tok.get_added_tokens_decoder())] = True
    best = np.lexsort((np.arange(rows), ~ascii_only, -share, ~required))[: args.tokens]
    kept = np.zeros(rows, bool)
    kept[best] = True
    np.save(OUT, np.packbits(kept))
    print(f"wrote {kept.sum()} of {rows} tokens to {OUT}")


if __name__ == "__main__":
    main()
