"""Prepare Unsloth's Qwen4-35B-A3B-MLX-4bit for breakaway.

Downloads the checkpoint (or reads a local copy) and writes it in the layout breakaway loads:
text model only, one n-gram table per head, so the tables can be memory-mapped from the file.
The tensor rewrites follow mlx-lm's qwen4_exp/checkpoint.py (MIT License, Copyright Apple Inc.).
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import mlx.core as mx

from breakaway.models.qwen4 import ngram
from breakaway.models.qwen4.config import Qwen4Config

REPO = "unsloth/Qwen4-35B-A3B-MLX-4bit"
REVISION = "ee9d210744422f9c29214c69ad16ac2f13e0b115"
SHARD_BYTES = 5e9
COPIED = (
    "model-mtp.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "generation_config.json",
)

# Norms the checkpoint stores as w for a 1 + w scale.
FOLD_ONE = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
NEEDED = ("config.json", "model.safetensors.index.json", "model-0*.safetensors", *COPIED)
PREPARED = "prepared"  # written last: a model folder that has it was prepared to the end
NGRAM_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
SHARD = re.compile(r"(.*\.ngram_embedding\.)shards\.(\d+)\.(weight|scales|biases)")
PLE_LAYER = re.compile(r"model\.layers\.(\d+)\.ple\.")


def source_dir(source: str, local_only: bool = False) -> Path | None:
    """The checkpoint folder; with local_only, the cached one if it has every file prepare reads, else None."""
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    revision = REVISION if source == REPO else None
    if local_only:
        # Only what prepare reads: copies made by mlx-lm or oMLX skip files like README.md and still count.
        try:
            folder = Path(snapshot_download(source, revision=revision, local_files_only=True, allow_patterns=NEEDED))
        except LocalEntryNotFoundError:
            return None
        # The hub can't tell a partial copy whose file list it never saw: check the files themselves.
        return folder if complete(folder) else None
    try:
        return Path(snapshot_download(source, revision=revision))
    except (HfHubHTTPError, OSError) as e:  # OSError: offline, or the connection dropped
        sys.exit(f"download failed: {e}. Run `breakaway setup` again to resume.")


def complete(folder: Path) -> bool:
    """Whether the folder has every file prepare reads, each weight shard its index names included."""
    index = folder / "model.safetensors.index.json"
    if not index.exists():
        return False
    shards = set(json.loads(index.read_text())["weight_map"].values())
    return all((folder / name).exists() for name in ("config.json", *COPIED, *shards))


def ple_index(config: Qwen4Config, name: str) -> int:
    layer = int(PLE_LAYER.match(name).group(1))
    return config.ple_layer_ids.index(layer + 1)


def check_constant(config: Qwen4Config, name: str, value: mx.array) -> None:
    i = ple_index(config, name)
    n_tables = (config.ngram_size - 1) * config.heads_per_ngram
    rows = ngram.table_rows(config.ngram_vocab_size_base, n_tables, i)
    want = {
        "layer_multipliers": ngram.multipliers(
            config.vocab_size, config.ngram_size, ngram.layer_seed(config.ngram_seed, i)
        ),
        "ngram_heads_vocab_sizes": rows,
        "ngram_heads_offsets": ngram.table_offsets(rows),
    }[name.rsplit(".", 1)[1]]
    if value.tolist() != want:
        sys.exit(f"{name}: the n-gram constants in the checkpoint don't match the config")


def split_rows(shards: list[mx.array], sizes: list[int]) -> list[mx.array]:
    """A table stored as equal row shards, as tables of `sizes` rows."""
    rows, start, tables = shards[0].shape[0], 0, []
    for size in sizes:
        end = start + size
        first, last = start // rows, (end - 1) // rows
        tables.append(
            mx.concatenate(
                [
                    s[max(start - i * rows, 0) : min(end - i * rows, rows)]
                    for i, s in enumerate(shards[first : last + 1], first)
                ]
            )
        )
        start = end
    return tables


def rewrite(weights: dict[str, mx.array], config: Qwen4Config) -> dict[str, mx.array]:
    out, shards = {}, {}
    if not any(".ngram_embedding.shards." in name for name in weights):
        sys.exit("not Unsloth's layout: expected language_model.* tensors with n-gram shards")
    for name, v in weights.items():
        if not name.startswith("language_model."):
            continue
        name = name[len("language_model.") :]
        if name.endswith(NGRAM_CONSTANTS):
            check_constant(config, name, v)
            continue
        if m := SHARD.fullmatch(name):
            shards.setdefault((m[1], m[3]), {})[int(m[2])] = v
            continue
        if name.endswith("conv1d.weight") and v.ndim == 3 and v.shape[1] == 1:
            v = v.transpose(0, 2, 1)
        if name.endswith(FOLD_ONE):
            v = 1.0 + v
        out[name] = v

    for name in [n for n in out if n.endswith("block_inject_weight.weight")]:
        prefix = name[: -len("block_inject_weight.weight")]
        for part in ("weight", "scales", "biases"):
            down, inject = f"{prefix}input_mix_weight_down.{part}", f"{prefix}block_inject_weight.{part}"
            if inject in out:
                out[down] = mx.concatenate([out[down], out.pop(inject)], axis=-2)

    n_tables = (config.ngram_size - 1) * config.heads_per_ngram
    for (prefix, part), by_index in shards.items():
        rows = ngram.table_rows(config.ngram_vocab_size_base, n_tables, ple_index(config, prefix))
        for h, table in enumerate(split_rows([by_index[i] for i in range(len(by_index))], rows)):
            out[f"{prefix}{h}.{part}"] = table
    return out


def quantization(raw: dict) -> dict:
    """The checkpoint's quantization under the rewritten names: the default, plus every module that differs."""
    q = raw["quantization"]
    default = {k: q[k] for k in ("group_size", "bits", "mode")}
    out = dict(default)
    for name, v in q.items():
        if not isinstance(v, dict) or name.startswith(("vision_tower", "model.visual")):
            continue
        if name.startswith("mtp."):
            out[name] = v
        elif not name.endswith("block_inject_weight") and (v["bits"], v["group_size"]) != (
            default["bits"],
            default["group_size"],
        ):
            out[name.removeprefix("language_model.")] = v
    return out


def write(weights: dict[str, mx.array], dst: Path) -> None:
    """Write and drop the tensors one shard at a time, so only one shard's worth is ever in memory."""
    total = sum(v.nbytes for v in weights.values())
    groups, current, size = [], [], 0
    for name in sorted(weights):
        current.append(name)
        size += weights[name].nbytes
        if size >= SHARD_BYTES:
            groups.append(current)
            current, size = [], 0
    if current:
        groups.append(current)
    weight_map = {}
    for i, names in enumerate(groups, 1):
        file = f"model-{i:05d}-of-{len(groups):05d}.safetensors"
        shard = {name: weights.pop(name) for name in names}
        for v in shard.values():
            mx.eval(v)  # one at a time: each tensor's source is released as soon as it is computed
        mx.save_safetensors(str(dst / file), shard, metadata={"format": "mlx"})
        weight_map.update(dict.fromkeys(shard, file))
        del shard
        mx.clear_cache()
        print(f"wrote {file}", flush=True)
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=1))


def prepare(dst: Path, source: str = REPO, delete_source: bool = False) -> None:
    """Write the prepared model to dst; delete_source deletes the source only if this call downloaded it."""
    dst.mkdir(parents=True, exist_ok=True)
    src = source_dir(source, local_only=True)
    downloaded = src is None
    need = 68e9 if downloaded else 34e9
    free = shutil.disk_usage(dst).free
    if free < need:
        sys.exit(f"needs about {need / 1e9:.0f} GB free on this disk, {free / 1e9:.0f} GB available")
    src = src or source_dir(source)
    prepare_from(src, dst)
    (dst / PREPARED).write_text(f"{source} {REVISION if source == REPO else ''}".strip() + "\n")
    if delete_source and downloaded:
        from huggingface_hub import scan_cache_dir

        scan_cache_dir().delete_revisions(src.name).execute()
        print(f"deleted the download of {source}")


def prepare_from(src: Path, dst: Path) -> None:
    """Rewrite the checkpoint in src into dst and check that it loads."""
    raw = json.loads((src / "config.json").read_text())
    config = Qwen4Config.from_file(src / "config.json")
    mx.set_cache_limit(1 << 30)
    weights = {}
    for file in sorted(src.glob("model-0*.safetensors")):
        weights.update(mx.load(str(file)))  # lazy: nothing is read until a tensor is evaluated
    out = rewrite(weights, config)
    del weights
    write(out, dst)

    for name in COPIED:
        shutil.copy(src / name, dst / name)
    # config.json is what marks a model folder ready to serve: it goes last, and only stays if the model loads.
    quant = quantization(raw)
    (dst / "config.json").write_text(json.dumps({**raw, "quantization": quant, "quantization_config": quant}, indent=2))
    from breakaway.load import load

    try:
        load(dst, lazy=True)
    except BaseException:
        (dst / "config.json").unlink()
        raise
    from breakaway.cli import home_relative

    print(f"prepared {home_relative(dst)}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("dst", type=Path, help="folder to write the prepared model to")
    p.add_argument("--source", default=REPO, help=f"a Hugging Face repo or a local folder (default {REPO})")
    p.add_argument("--delete-source", action="store_true", help="delete the downloaded checkpoint afterwards")
    args = p.parse_args(argv)
    prepare(args.dst, args.source, args.delete_source)


if __name__ == "__main__":
    main()
