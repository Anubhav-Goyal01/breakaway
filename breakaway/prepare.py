"""Prepare Qwen4-35B-A3B for breakaway: Unsloth's 4-bit, or on smaller Macs Thuul's 3-bit or 2-bit DWQ.

Downloads the checkpoint (or reads a local copy) and writes it in the layout breakaway loads:
text model only, one n-gram table per head, so the tables can be memory-mapped from the file.
The tensor rewrites follow mlx-lm's qwen4_exp/checkpoint.py (MIT License, Copyright Apple Inc.).
Thuul's files are already in that layout and carry no MTP head: they get Unsloth's.
"""

import argparse
import errno
import fcntl
import json
import os
import re
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx

from breakaway.models.qwen4 import ngram
from breakaway.models.qwen4.config import Qwen4Config

REPO = "unsloth/Qwen4-35B-A3B-MLX-4bit"
REVISION = "ee9d210744422f9c29214c69ad16ac2f13e0b115"
# By bits: the repo and the revision prepare was checked against.
SOURCES = {
    4: (REPO, REVISION),
    3: ("Thuul/Qwen4-35B-A3B-mlx-3bit-dwq", "1340543274dcdf88e1f43613c3b801619e3585b1"),
    2: ("Thuul/Qwen4-35B-A3B-mlx-2bit-dwq", "26caa9096a5af37db5f88fe8bf23a7b21e6b6d59"),
}
REVISIONS = dict(SOURCES.values())
# With Unsloth's MTP head for the 3-bit and 2-bit, whose repos have none.
DOWNLOAD_BYTES = {SOURCES[4][0]: 35e9, SOURCES[3][0]: 30e9, SOURCES[2][0]: 26e9}
HEAD = ("config.json", "model-mtp.safetensors")  # what a checkpoint without an MTP head takes from Unsloth's
SHARD_BYTES = 5e9
TOKENIZER = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
COPIED = ("model-mtp.safetensors", *TOKENIZER)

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
STARTED = "preparing"  # there from before the first file is replaced until PREPARED is written
STARTED_TEXT = "breakaway setup is writing a model here\n"  # a file or folder of that name without it isn't setup's
NGRAM_CONSTANTS = ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
SHARD = re.compile(r"(.*\.ngram_embedding\.)shards\.(\d+)\.(weight|scales|biases)")
PLE_LAYER = re.compile(r"model\.layers\.(\d+)\.ple\.")


class NoSpace(SystemExit):
    """Setup stopped because a disk is too full; the code says what it needs."""


def disk_full(e: Exception) -> bool:
    """Whether a write failed for lack of space. MLX and the hub's downloader say so only in a RuntimeError's text."""
    return getattr(e, "errno", None) == errno.ENOSPC or any(
        text in str(e) for text in ("No space left", "[write] Unable to write")
    )


def source_dir(source: str, local_only: bool = False, patterns=NEEDED) -> Path | None:
    """The checkpoint folder; with local_only, the cached one if it has every file prepare reads, else None."""
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    revision = REVISIONS.get(source)
    copied = COPIED if source == REPO else TOKENIZER
    if local_only:
        # Only what prepare reads: copies made by mlx-lm or oMLX skip files like README.md and still count.
        try:
            folder = Path(snapshot_download(source, revision=revision, local_files_only=True, allow_patterns=patterns))
        except LocalEntryNotFoundError:
            return None
        # The hub can't tell a partial copy whose file list it never saw: check the files themselves.
        return folder if complete(folder, copied) else None
    try:
        return Path(snapshot_download(source, revision=revision, allow_patterns=patterns))
    except (HfHubHTTPError, OSError) as e:  # OSError: offline, or the connection dropped
        if disk_full(e):
            raise
        sys.exit(f"download failed: {e}. Run `breakaway setup` again to resume.")


def complete(folder: Path, copied=COPIED) -> bool:
    """Whether the folder has every file prepare reads, each weight shard its index names included."""
    index = folder / "model.safetensors.index.json"
    if not index.exists():
        return False
    shards = set(json.loads(index.read_text())["weight_map"].values())
    return all((folder / name).exists() for name in ("config.json", *copied, *shards))


def converted(src: Path) -> bool:
    """Whether the checkpoint is already in breakaway's layout (mlx-lm's conversion), as Thuul's are."""
    names = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
    return not any(name.startswith("language_model.") for name in names)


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


def hub_folder(source: str) -> Path:
    """Where the Hugging Face cache keeps the repo."""
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    return Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=source, repo_type="model")


def finished_bytes(source: str) -> int:
    """How much of the download is in the cache already. Files cut off partway don't count: the hub names each
    try's partial file anew, so it downloads them again from the start."""
    snapshot = hub_folder(source) / "snapshots" / REVISIONS.get(source, "main")
    files = {file for pattern in NEEDED for file in snapshot.glob(pattern) if file.is_file()}
    return sum(file.stat().st_size for file in files)


def partial_bytes(source: str) -> int:
    return sum(file.stat().st_size for file in (hub_folder(source) / "blobs").glob("*.incomplete"))


def short_of_space(source: str, dst: Path, fetch: int, copy: int) -> list[str]:
    """What the download and the copy need that their disks don't have, a line for each disk that is short."""
    from breakaway.cli import home_relative

    dst_free = shutil.disk_usage(dst).free
    disks = [("on this disk", fetch + copy, dst_free)]
    if fetch:  # with nothing to download, source may be a local folder, which has no place in the cache
        hub = hub_folder(source)
        hub = next(folder for folder in (hub, *hub.parents) if folder.exists())
        hub_free = shutil.disk_usage(hub).free
        # Two APFS volumes on one disk are two devices that share, and report, the same free space.
        if hub.stat().st_dev != dst.stat().st_dev and hub_free != dst_free:
            disks = [
                (f"for the download on the disk with {home_relative(hub)}", fetch, hub_free),
                (f"for the model on the disk with {home_relative(dst)}", copy, dst_free),
            ]
    return [
        f"needs about {need / 1e9:.0f} GB free {where}, {free / 1e9:.0f} GB available"
        for where, need, free in disks
        if free < need
    ]


def replaced_files(dst: Path) -> list[Path]:
    """What setup removes from dst before it writes. Another source's shards are named and counted differently: left
    beside the new ones, they would all be loaded. The rest could be links, and writing would go through them."""
    return [file for pattern in NEEDED for file in dst.glob(pattern)]


def missing_space(source: str, dst: Path, cached: bool) -> str | None:
    """What setup needs that the disks don't have, and what cut-off downloads take up; None when there is room."""
    from breakaway.cli import home_relative

    size = DOWNLOAD_BYTES.get(source, DOWNLOAD_BYTES[REPO])
    fetch = 0 if cached else max(size - finished_bytes(source), 0)
    # The replaced files go once the download is there, so their space counts for the copy only.
    copy = max(size - sum(old.lstat().st_size for old in replaced_files(dst)), 0)
    short = short_of_space(source, dst, fetch, copy)
    if not short:
        return None
    message = "; ".join(short)
    if not cached and (partial := partial_bytes(source)) >= 1e9:
        blobs = home_relative(hub_folder(source) / "blobs")
        message += (
            f". Downloads that were cut off left {partial / 1e9:.0f} GB that can't be resumed: with no download "
            f"running, you can delete the .incomplete files in {blobs}"
        )
    return message


@contextmanager
def explaining_a_full_disk(source: str, dst: Path):
    """Stop with what setup still needs when a disk fills up while it downloads or writes."""
    try:
        yield
    except (OSError, RuntimeError) as e:
        if not disk_full(e):
            raise
        needs = missing_space(source, dst, source_dir(source, local_only=True) is not None)
        if not needs:  # MLX's text covers every failed write, not only a full disk
            raise
        raise NoSpace(f"the disk filled up: setup {needs}") from e


def refuse_others_files(dst: Path) -> bool:
    """Stop if dst holds model files with no mark that breakaway wrote them: preparing would replace them. True if
    they are what an older version's unfinished setup left."""
    from breakaway.cli import STATE, home_relative

    started = dst / STARTED
    if (dst / PREPARED).is_file() or (started.is_file() and started.read_bytes() == STARTED_TEXT.encode()):
        return False
    ours = {file.name for file in replaced_files(dst)}
    others = {file.name for pattern in ("*.safetensors", PREPARED, STARTED) for file in dst.glob(pattern)}
    found = sorted(ours | others)
    if not found:
        return False
    # Up to 0.1.6 a setup that stopped left no mark. In breakaway's own folder, files it names without a
    # config.json, which is written last, are from one.
    own = dst.absolute() == STATE / "qwen4" and not dst.is_symlink()
    if own and ours.issuperset(found) and "config.json" not in ours:
        return True
    names = ", ".join(found[:3]) + (f" and {len(found) - 3} more" if len(found) > 3 else "")
    sys.exit(
        f"{home_relative(dst)} has files that breakaway can't tell are its own ({names}), and setup would "
        "replace them. Nothing was changed. Choose an empty folder. If an earlier breakaway setup that stopped left "
        "these files, delete them and run setup again."
    )


def refuse_to_read_from(dst: Path, folders: list[Path]) -> None:
    """Stop if a file to be read from the folders is in dst, itself or through a link: it would be removed first."""
    from breakaway.cli import home_relative

    files = [file.resolve() for folder in folders for pattern in NEEDED for file in folder.glob(pattern)]
    if any(folder.exists() and folder.samefile(dst) for folder in (*folders, *(file.parent for file in files))):
        sys.exit(f"setup would replace files in {home_relative(dst)} that it has to read: choose another folder")


@contextmanager
def only_setup():
    """Stop if another setup is running, whatever its folder: they share the download."""
    from breakaway.cli import STATE

    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "setup.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit("another breakaway setup is running: wait for it to finish, then run setup again")
        yield


@only_setup()
def prepare(dst: Path, source: str = REPO, delete_source: bool = False, head: Path | None = None) -> None:
    """Write the prepared model to dst; delete_source deletes the source only if this call downloaded it.
    head: a folder with Unsloth's config.json and model-mtp.safetensors, for a source without an MTP head
    (default: downloaded from Unsloth's repo)."""
    from breakaway.cli import home_relative

    refuse_others_files(dst)
    dst.mkdir(parents=True, exist_ok=True)
    src = source_dir(source, local_only=True)
    downloaded = src is None
    if needs := missing_space(source, dst, cached=not downloaded):
        raise NoSpace(needs)
    with explaining_a_full_disk(source, dst):
        src = src or source_dir(source)
        as_is = (source in REVISIONS and source != REPO) or (Path(source).is_dir() and converted(src))
        if as_is:
            head = head or source_dir(REPO, patterns=HEAD)
        # Again: the download can take hours, and another program may have put a model in dst since.
        if refuse_others_files(dst):
            print(f"replacing what an unfinished setup left in {home_relative(dst)}", flush=True)
        refuse_to_read_from(dst, [src, head] if as_is else [src])
        (dst / STARTED).write_text(STARTED_TEXT)
        for old in replaced_files(dst):
            old.unlink()
        (dst / PREPARED).unlink(missing_ok=True)
        if as_is:
            prepare_converted(src, dst, head)
        else:
            prepare_from(src, dst)
        (dst / PREPARED).write_text(f"{source} {REVISIONS.get(source, '')}".strip() + "\n")
        (dst / STARTED).unlink()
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
    write_config(raw, dst)


def prepare_converted(src: Path, dst: Path, head: Path) -> None:
    """Copy a checkpoint already in breakaway's layout into dst without its vision tower, with the MTP head in head."""
    index = json.loads((src / "model.safetensors.index.json").read_text())
    vision = {name for name in index["weight_map"] if "vision" in name}
    rewritten = {index["weight_map"][name] for name in vision}
    for file in sorted(set(index["weight_map"].values())):
        if file in rewritten:
            weights = mx.load(str(src / file))
            kept = {name: v for name, v in weights.items() if name not in vision}
            index["metadata"]["total_size"] -= sum(v.nbytes for name, v in weights.items() if name in vision)
            mx.save_safetensors(str(dst / file), kept, metadata={"format": "mlx"})
            del weights, kept
        else:
            shutil.copy(src / file, dst / file)
        print(f"wrote {file}", flush=True)
    index["weight_map"] = {name: file for name, file in index["weight_map"].items() if name not in vision}
    (dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    for name in TOKENIZER:
        shutil.copy(src / name, dst / name)
    shutil.copy(head / "model-mtp.safetensors", dst / "model-mtp.safetensors")
    raw = json.loads((src / "config.json").read_text())
    mtp = {
        k: v for k, v in json.loads((head / "config.json").read_text())["quantization"].items() if k.startswith("mtp.")
    }
    write_config({**raw, "quantization": {**raw["quantization"], **mtp}}, dst)


def write_config(raw: dict, dst: Path) -> None:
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
    source = os.path.expanduser(args.source)  # shells leave the ~ in --source=~/model as it is
    if not Path(source).is_dir():
        from huggingface_hub.utils import HFValidationError, validate_repo_id

        from breakaway.cli import home_relative

        takes = "--source takes a local folder or a Hugging Face repo (owner/name)"
        if Path(source).exists():
            sys.exit(f"{home_relative(source)} is a file: {takes}")
        try:
            validate_repo_id(source)
        except HFValidationError:
            sys.exit(f"{home_relative(source)} doesn't exist: {takes}")
    prepare(args.dst, source, args.delete_source)


if __name__ == "__main__":
    main()
