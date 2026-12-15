"""Freeze the reference's teacher-forced log-probabilities for one checkpoint, so the
quality tests (tests/test_quality.py) load only our model.

    python tools/freeze_reference.py MODEL_DIR main|short|long

One array per process (each is ~1-3 GB of float32). Each is computed exactly as the
tests compute it live: load_pair, the reference's kernels on, and the same helpers
(teacher_forced_logprobs / teacher_forced_windows) on the same ids and prefill. The
array goes to tests.reference.REFERENCE_DIR/<weights key>/ (outside git); its sha256,
shape and provenance go to floor_dir(MODEL_DIR)/frozen_reference.json (committed).
"""

import importlib.metadata
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from tests.reference import (  # noqa: E402
    DATA,
    LONG_WINDOWS,
    REFERENCE_DIR,
    _sha256,
    chunked_feed,
    floor_dir,
    frozen_record_path,
    load_pair,
    reference_step,
    set_reference_kernels,
    teacher_forced_logprobs,
    teacher_forced_windows,
    weights_key,
)


def main(model_dir: str, name: str) -> None:
    model_dir = Path(model_dir)
    key = weights_key(model_dir)
    out_dir = REFERENCE_DIR / key
    out_dir.mkdir(parents=True, exist_ok=True)
    fdir = floor_dir(model_dir)

    ref, _, _ = load_pair(model_dir)
    set_reference_kernels(ref, True)

    if name in ("main", "short"):
        floor = json.loads((fdir / ("noise_floor.json" if name == "main" else "noise_floor_short.json")).read_text())
        raw = (DATA / "eval_ids.json").read_text()
        ids = mx.array(json.loads(raw))[None]
        if name == "short":
            ids = ids[:, : floor["end"]]
        base = teacher_forced_logprobs(reference_step(ref), ids, floor["prefill"])
        path = out_dir / f"{name}.npy"
        np.save(path, np.asarray(base))
        meta = {
            "sha256": _sha256(path),
            "shape": list(base.shape),
            "prefill": floor["prefill"],
            "eval_ids_sha256": floor["eval_ids_sha256"],
        }
        if name == "short":
            meta["end"] = floor["end"]
    elif name == "long":
        floor = json.loads((fdir / "noise_floor_long.json").read_text())
        raw = (DATA / "long_eval_ids.json").read_text()
        ids = mx.array(json.loads(raw))[None]
        ref_cache = ref.make_cache()
        ref_call = lambda x: ref(x, cache=ref_cache)
        base = teacher_forced_windows(chunked_feed(ref_call, 2048), ref_call, ids)
        shas, shapes = [], []
        for P, (lp, _) in zip(LONG_WINDOWS, base, strict=True):
            path = out_dir / f"long_{P}.npy"
            np.save(path, np.array(lp))
            shas.append(_sha256(path))
            shapes.append(list(lp.shape))
        meta = {
            "sha256": shas,
            "shape": shapes,
            "windows": list(LONG_WINDOWS),
            "long_eval_ids_sha256": floor["long_eval_ids_sha256"],
            "feed_chunk": 2048,
        }
    else:
        raise SystemExit(f"unknown array {name!r}: main, short or long")

    meta["made_with"] = {
        "mlx": importlib.metadata.version("mlx"),
        "mlx-lm": importlib.metadata.version("mlx-lm"),
        "reference_kernels": True,
    }
    rec_path = frozen_record_path(model_dir)
    record = json.loads(rec_path.read_text()) if rec_path.exists() else {}
    if record.get("weights_key") not in (None, key):
        record = {}  # made from other weights: start over
    record["weights_key"] = key
    record.setdefault("arrays", {})[name] = meta
    rec_path.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"array": name, "weights_key": key, **meta}))


if __name__ == "__main__":
    main(*sys.argv[1:])
