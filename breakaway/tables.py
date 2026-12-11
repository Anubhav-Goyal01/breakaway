"""Big, rarely-read tables kept on the CPU side, backed by the checkpoint file.

Some models carry tables far larger than the rows any one token reads (Qwen4's
n-gram embeddings: 11.5 GB, of which a token reads 16 rows of ~70 bytes). Loaded
like other weights they take that much RAM. Mapped instead:

- the array is the checkpoint file itself: a read-only memory map wrapped without a
  copy (mx.from_dlpack). Only pages a token touches are read in, and they stay the
  file's page cache, not process memory: not wired (MLX wires only memory it
  allocates), and the kernel can drop them (msync(MS_INVALIDATE) on a wrapped
  table emptied it exactly as on an unwrapped one). Under moderate pressure the
  kernel still keeps recently-read pages and swaps colder memory first: with
  another process holding 22 GB, 6.5 GB of touched table pages stayed resident
  while 2 GB went to swap. So mapping saves the pages a run never touches; a
  long run that touches most rows holds most of the table, droppable but cached.
  macOS `footprint` reports the wrapped region's cached pages as graphics memory,
  and MLX's active-memory count includes the mapped bytes; neither is RAM held.
- rows are gathered inside the step's graph on MLX's CPU stream, so the step stays
  one compiled graph and the next step can still be queued before this one ends.
  Gathering 16 rows from 11.5 GB on the CPU measured faster than on the GPU
  (69-70 vs 64-66 tok/s decode), with bit-identical output.

A model package marks its host tables (`is_host_tensor(name)`) and reads them with
`QEmbedding(host=True)`; the loader maps them (breakaway.load).
"""

import json
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

# safetensors dtype -> (numpy dtype to map with, MLX dtype to view as)
_DTYPES = {
    "U32": (np.uint32, mx.uint32),
    "I32": (np.int32, mx.int32),
    "U8": (np.uint8, mx.uint8),
    "F32": (np.float32, mx.float32),
    "F16": (np.float16, mx.float16),
    "BF16": (np.uint16, mx.bfloat16),  # numpy has no bfloat16: map the bits, view in MLX
}


def safetensors_index(path: Path) -> dict[str, dict]:
    """Every tensor in a checkpoint directory: file, dtype, shape and byte offset."""
    index = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with open(file, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(n))
        for name, info in header.items():
            if name == "__metadata__":
                continue
            start, _ = info["data_offsets"]
            index[name] = {"file": file, "dtype": info["dtype"], "shape": tuple(info["shape"]), "offset": 8 + n + start}
    return index


def map_tensor(entry: dict) -> mx.array:
    """The tensor as an MLX array over a read-only memory map of the file (no copy).
    Read it only on the CPU stream (mx.take(..., stream=mx.cpu))."""
    if entry["dtype"] not in _DTYPES:
        raise ValueError(f"cannot map dtype {entry['dtype']}")
    np_dtype, mx_dtype = _DTYPES[entry["dtype"]]
    mm = np.memmap(entry["file"], dtype=np_dtype, mode="r", offset=entry["offset"], shape=entry["shape"])
    a = mx.from_dlpack(mm)
    if a.dtype != mx_dtype:
        a = a.view(mx_dtype)
    return a
