"""Fetch Qwen4-35B-A3B's draft head (the mtp.* tensors) for speculative decoding.

The MLX community 4-bit checkpoints drop the mtp.* tensors. They sit in three of the 33
shards of Qwen's original bf16 checkpoint; this reads each shard's safetensors header
and then only the byte ranges of the mtp.* tensors (1.72 GB instead of ~10 GB of
shards), and writes them as one safetensors file for `--mtp`.

    uv run python tools/fetch_mtp.py mtp_bf16.safetensors

`--plan-only` prints the tensors and sizes without downloading them.
"""
import argparse
import json
import os
import struct
import time
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"  # the revision the head was checked at
BASE = f"https://huggingface.co/{REPO}/resolve/{REVISION}/"


def get(url, start=None, end=None, retries=5):
    """GET url, or bytes [start, end) of it."""
    headers = {} if start is None else {"Range": f"bytes={start}-{end - 1}"}
    for attempt in range(retries):
        try:
            data = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120).read()
            if start is not None and len(data) != end - start:
                raise IOError(f"got {len(data)} bytes, wanted {end - start}")
            return data
        except Exception as e:  # network errors: retry with a pause
            if attempt == retries - 1:
                raise
            print(f"retry {url} ({e})", flush=True)
            time.sleep(5)


def plan():
    """[(name, dtype, shape, shard, start, end)] for every mtp.* tensor, absolute byte ranges."""
    index = json.loads(get(BASE + "model.safetensors.index.json"))
    shards = sorted({f for k, f in index["weight_map"].items() if k.startswith("mtp.")})
    items = []
    for shard in shards:
        (n,) = struct.unpack("<Q", get(BASE + shard, 0, 8))
        header = json.loads(get(BASE + shard, 8, 8 + n))
        for k, t in sorted(header.items()):
            if k.startswith("mtp."):
                a, b = t["data_offsets"]
                items.append((k, t["dtype"], t["shape"], shard, 8 + n + a, 8 + n + b))
    return items


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("out", nargs="?", default="mtp_bf16.safetensors")
    p.add_argument("--plan-only", action="store_true")
    a = p.parse_args()
    items = plan()
    total = sum(b - s for *_, s, b in items)
    print(f"{len(items)} tensors, {total / 1e9:.2f} GB, from {REPO}@{REVISION[:8]}")
    if a.plan_only:
        for k, dt, shape, shard, s, b in items:
            print(f"  {k} {dt} {shape} {shard}")
        return
    header, off = {}, 0
    for k, dt, shape, _, s, b in items:
        header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + (b - s)]}
        off += b - s
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    part = a.out + ".part"
    with open(part, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for k, _, _, shard, s, b in items:
            f.write(get(BASE + shard, s, b))
            print(f"{k} {(b - s) / 1e6:.1f} MB", flush=True)
    os.replace(part, a.out)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
