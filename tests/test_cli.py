import re
import sys

import pytest

from breakaway import cli
from breakaway.cli import SMALL
from breakaway.cli import gpu_limit as REAL_GPU_LIMIT


@pytest.fixture(autouse=True)
def no_gpu_limit(monkeypatch):
    """Plans as the table has them, whatever GPU this machine has."""
    monkeypatch.setattr(cli, "gpu_limit", lambda: None)


@pytest.fixture(autouse=True)
def own_state(monkeypatch, tmp_path):
    """Setup's lock, and anything else breakaway keeps, away from the real ~/.breakaway."""
    monkeypatch.setattr(cli, "STATE", tmp_path / ".breakaway")


def test_claude_gets_the_tested_settings_under_the_users_own(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "high")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
    monkeypatch.delenv("BREAKAWAY_API_KEY", raising=False)
    env = cli.claude_env(8123)
    assert all(
        env[k] == "qwen4"
        for k in (
            "ANTHROPIC_MODEL",
            "ANTHROPIC_DEFAULT_OPUS_MODEL",
            "ANTHROPIC_DEFAULT_SONNET_MODEL",
            "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        )
    )
    assert env["CLAUDE_CODE_EFFORT_LEVEL"] == "high"
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8123"
    assert "ANTHROPIC_API_KEY" not in env and env["ANTHROPIC_AUTH_TOKEN"] == "local"
    monkeypatch.setenv("BREAKAWAY_API_KEY", "k3y")
    assert cli.claude_env(8123)["ANTHROPIC_AUTH_TOKEN"] == "k3y"


@pytest.fixture
def a_48gb_mac(monkeypatch):
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))


def test_serving_without_a_prepared_model_says_to_run_setup(tmp_path, a_48gb_mac):
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(tmp_path), "serve"])
    assert "breakaway setup" in str(e.value.code)


def test_only_serve_and_claude_pass_options_on():
    with pytest.raises(SystemExit) as e:
        cli.main(["setup", "--resume"])
    assert e.value.code == 2


REFUSED_8 = (
    "This Mac has 8 GB of memory. breakaway needs a Mac with at least 16 GB: "
    "the 2-bit model is 13.5 GB, and below 16 GB too little of it stays in memory."
)
WARNED = (
    "breakaway has been tested on 48 GB Macs. It may run slower on this one, "
    "and the first reply can take a minute or more to start."
)


@pytest.mark.parametrize(
    "system, arch, memory, refused, warned",
    [
        ("Linux", "x86_64", 0.0, "Apple Silicon Macs only (this is Linux on x86_64)", None),
        ("Linux", "aarch64", 0.0, "Apple Silicon Macs only", None),
        ("Darwin", "x86_64", 64.0, "Apple Silicon Macs only (this is Darwin on x86_64)", None),
        ("Darwin", "arm64", 8.0, REFUSED_8, None),
        ("Darwin", "arm64", 15.0, "This Mac has 15 GB", None),
        ("Darwin", "arm64", 16.0, None, WARNED),
        ("Darwin", "arm64", 18.0, None, WARNED),
        ("Darwin", "arm64", 24.0, None, WARNED),
        ("Darwin", "arm64", 32.0, None, WARNED),
        ("Darwin", "arm64", 36.0, None, WARNED),
        ("Darwin", "arm64", 48.0, None, None),
        ("Darwin", "arm64", 128.0, None, None),
    ],
)
def test_setup_serve_and_claude_refuse_machines_that_cannot_run_the_model(
    monkeypatch, system, arch, memory, refused, warned
):
    """Off Apple Silicon or under 16 GB, setup, serve and claude stop before any download, with why;
    from 16 to 48 GB they warn and go on. doctor still runs, for bug reports."""
    error, warning = cli.machine_check(system, arch, memory)
    assert (error is None) == (refused is None) and (refused is None or refused in error)
    assert (warning is None) == (warned is None) and (warned is None or warned in warning)
    monkeypatch.setattr(cli, "machine", lambda: (system, arch, memory))
    monkeypatch.setattr(cli, "setup", lambda args: pytest.fail("setup ran"))
    if refused:
        with pytest.raises(SystemExit) as e:
            cli.main(["setup"])
        assert refused in str(e.value.code) and "bug.yml" not in str(e.value.code)
        assert "https://github.com/Anubhav-Goyal01/breakaway/discussions" in str(e.value.code)
    else:
        with pytest.raises(pytest.fail.Exception):
            cli.main(["setup"])  # past the check: setup is reached


@pytest.mark.parametrize("cached", [False, True])
def test_setup_deletes_only_a_download_it_made(monkeypatch, tmp_path, cached):
    """A model revision already in the Hugging Face cache (used by mlx-lm or oMLX, say) is kept."""
    from types import SimpleNamespace

    import huggingface_hub

    from breakaway import prepare

    src = tmp_path / "snapshot"
    monkeypatch.setattr(
        prepare, "source_dir", lambda source, local_only=False: None if local_only and not cached else src
    )
    monkeypatch.setattr(prepare, "prepare_from", lambda src, dst: None)
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    deleted = []
    revisions = SimpleNamespace(delete_revisions=lambda *r: SimpleNamespace(execute=lambda: deleted.extend(r)))
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: revisions)
    prepare.prepare(tmp_path / "out", delete_source=True)
    assert deleted == ([] if cached else ["snapshot"])


def test_setup_uses_a_cached_copy_that_lacks_only_files_it_does_not_read(monkeypatch, tmp_path):
    """mlx-lm and oMLX skip README.md and the like; the hub then calls the snapshot incomplete."""
    from types import SimpleNamespace

    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    from breakaway import prepare

    calls = []

    def snapshot_download(repo, revision=None, local_files_only=False, allow_patterns=None):
        calls.append(local_files_only)
        if not local_files_only:
            pytest.fail("downloaded a model that was in the cache")
        if allow_patterns is None or "README.md" in allow_patterns:
            raise LocalEntryNotFoundError("1 file(s) are missing (README.md)")
        return str(tmp_path / "snapshot")

    _cached_copy(tmp_path / "snapshot")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(prepare, "prepare_from", lambda src, dst: None)
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    monkeypatch.setattr(huggingface_hub, "scan_cache_dir", lambda: pytest.fail("deleted the cached copy"))
    prepare.prepare(tmp_path / "out", delete_source=True)
    assert calls == [True]


def test_setup_that_cannot_download_says_why(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    from breakaway import prepare

    def offline(*a, **k):
        raise LocalEntryNotFoundError("outgoing traffic is disabled")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", offline)
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    with pytest.raises(SystemExit) as e:
        prepare.prepare(tmp_path / "out")
    assert e.value.code == "download failed: outgoing traffic is disabled. Run `breakaway setup` again to resume."


def _cached_copy(folder, skip=()):
    """The files prepare reads, as the hub would cache them, less skip."""
    import json

    from breakaway.prepare import COPIED

    folder.mkdir(parents=True, exist_ok=True)
    shards = {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}
    (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))
    for name in ("config.json", *COPIED, *shards.values()):
        if name not in skip:
            (folder / name).write_text("")


def test_a_cached_copy_missing_a_shard_is_not_used(monkeypatch, tmp_path):
    """The hub can't see a missing shard in a copy whose file list it never fetched: setup checks."""
    import huggingface_hub

    from breakaway import prepare

    _cached_copy(tmp_path / "snapshot", skip={"model-00002-of-00002.safetensors"})
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(tmp_path / "snapshot"))
    assert prepare.source_dir(prepare.REPO, local_only=True) is None
    _cached_copy(tmp_path / "snapshot")
    assert prepare.source_dir(prepare.REPO, local_only=True) == tmp_path / "snapshot"


def test_setup_run_again_on_a_prepared_model_does_nothing_unless_forced(monkeypatch, tmp_path, capsys):
    from breakaway import prepare

    ran = []
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(cli, "servers", lambda: [])
    monkeypatch.setattr(prepare, "prepare", lambda dst, source, delete_source=False: ran.append(dst))
    model = tmp_path / "qwen4"
    _cached_copy(model)
    (model / prepare.PREPARED).write_text("")
    cli.main(["--model-dir", str(model), "setup"])
    assert ran == [] and "already set up" in capsys.readouterr().out
    cli.main(["--model-dir", str(model), "setup", "--force"])
    assert ran == [model]
    (model / "model-00002-of-00002.safetensors").unlink()  # marked, but a shard is gone: prepare again
    cli.main(["--model-dir", str(model), "setup"])
    assert ran == [model, model]


def test_setup_will_not_rewrite_a_model_a_running_server_reads(monkeypatch, tmp_path):
    from breakaway import prepare

    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(cli, "servers", lambda: [4242])
    monkeypatch.setattr(
        prepare, "prepare", lambda dst, source, delete_source=False: pytest.fail("prepared under a server")
    )
    model = tmp_path / "qwen4"
    _cached_copy(model)
    (model / prepare.PREPARED).write_text("")
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(model), "setup", "--force"])
    assert "a breakaway server is running" in e.value.code and "breakaway stop" in e.value.code


def test_running_servers_are_found_by_their_command(tmp_path):
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "-m", "breakaway.server"])
    try:
        assert child.pid in cli.servers()
    finally:
        child.kill()
        child.wait()
    assert child.pid not in cli.servers()


def test_the_prepared_mark_is_written_only_once_preparing_ends(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from breakaway import prepare

    def interrupted(src, dst):
        raise KeyboardInterrupt

    monkeypatch.setattr(prepare, "source_dir", lambda source, local_only=False: tmp_path / "snapshot")
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    monkeypatch.setattr(prepare, "prepare_from", interrupted)
    with pytest.raises(KeyboardInterrupt):
        prepare.prepare(tmp_path / "out")
    assert not (tmp_path / "out" / prepare.PREPARED).exists()
    monkeypatch.setattr(prepare, "prepare_from", lambda src, dst: None)
    prepare.prepare(tmp_path / "out")
    assert (tmp_path / "out" / prepare.PREPARED).exists()


@pytest.fixture
def preparing(monkeypatch, tmp_path):
    """prepare with the source in the cache and disk to spare, its writing left out."""
    from types import SimpleNamespace

    from breakaway import prepare

    monkeypatch.setattr(prepare, "source_dir", lambda source, local_only=False: tmp_path / "snapshot")
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    monkeypatch.setattr(prepare, "prepare_from", lambda src, dst: None)
    return prepare


@pytest.mark.parametrize(
    "files",
    [
        ["config.json", "model-00001-of-00002.safetensors", "model.safetensors.index.json"],
        ["model-00001-of-00002.safetensors"],  # no config.json: maybe someone's unfinished copy
        ["model.safetensors"],
        ["config.json"],
        ["tokenizer.json"],
    ],
)
@pytest.mark.parametrize("force", [[], ["--force"]])
def test_setup_leaves_a_folder_with_another_models_files_alone(monkeypatch, tmp_path, preparing, files, force):
    """--force prepares breakaway's own model again: it doesn't let setup replace someone else's files."""
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(cli, "servers", lambda: [])
    monkeypatch.setattr(preparing, "source_dir", lambda *a, **k: pytest.fail("went on to the download"))
    model = tmp_path / "theirs"
    model.mkdir()
    for name in files:
        (model / name).write_text(name)
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(model), "setup", *force])
    assert files[0] in e.value.code and "Nothing was changed" in e.value.code
    assert {f.name: f.read_text() for f in model.iterdir()} == {name: name for name in files}


@pytest.mark.parametrize("model_files", [True, False])
@pytest.mark.parametrize("name, text", [("preparing", None), ("preparing", "my notes"), ("prepared", None)])
def test_a_folder_or_file_named_like_a_mark_is_not_one(monkeypatch, tmp_path, preparing, name, text, model_files):
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(cli, "servers", lambda: [])
    monkeypatch.setattr(preparing, "source_dir", lambda *a, **k: pytest.fail("went on to the download"))
    model = tmp_path / "theirs"
    model.mkdir()
    if model_files:
        _cached_copy(model)
    if text is None:
        (model / name).mkdir()
    else:
        (model / name).write_text(text)
    before = sorted(model.iterdir())
    with pytest.raises(SystemExit, match="can't tell are its own"):
        cli.main(["--model-dir", str(model), "setup"])
    assert sorted(model.iterdir()) == before and (text is None or (model / name).read_text() == text)


def test_a_model_put_in_the_folder_during_the_download_is_left_alone(monkeypatch, tmp_path, preparing, downloading):
    model = tmp_path / "qwen4"

    def download(source, local_only=False):
        if local_only:
            return None
        (model / "config.json").write_text("theirs")
        return tmp_path / "snapshot"

    monkeypatch.setattr(preparing, "source_dir", download)
    with pytest.raises(SystemExit, match="can't tell are its own"):
        preparing.prepare(model)
    assert {f.name: f.read_text() for f in model.iterdir()} == {"config.json": "theirs"}


def test_a_shard_that_arrives_during_the_download_is_replaced_too(monkeypatch, tmp_path, preparing, downloading):
    """In a folder marked as breakaway's: left there, it would be loaded beside the new ones."""
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / preparing.PREPARED).write_text("")
    shard = model / "model-00001-of-00007.safetensors"

    def download(source, local_only=False):
        if local_only:
            return None
        shard.write_text("")
        return tmp_path / "snapshot"

    monkeypatch.setattr(preparing, "source_dir", download)
    preparing.prepare(model)
    assert not shard.exists()


def test_a_second_setup_stops_while_one_runs(monkeypatch, tmp_path, preparing):
    import fcntl

    def during(src, dst):
        monkeypatch.setattr(preparing, "prepare_from", lambda src, dst: None)
        with pytest.raises(SystemExit, match="another breakaway setup is running"):
            preparing.main([str(tmp_path / "second")])
        assert not (tmp_path / "second").exists()
        with open(cli.STATE / "sessions.lock", "w") as sessions:  # `breakaway claude` can still start
            fcntl.flock(sessions, fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise KeyboardInterrupt

    monkeypatch.setattr(preparing, "prepare_from", during)
    with pytest.raises(KeyboardInterrupt):
        preparing.prepare(tmp_path / "first")
    preparing.main([str(tmp_path / "second")])  # the first one failed: its lock is gone
    assert (tmp_path / "second" / preparing.PREPARED).exists()


def test_setup_does_not_write_through_a_link(monkeypatch, tmp_path, preparing):
    model, mine = tmp_path / "qwen4", tmp_path / "mine.jinja"
    model.mkdir()
    (model / preparing.PREPARED).write_text("")
    mine.write_text("mine")
    (model / "chat_template.jinja").symlink_to(mine)
    monkeypatch.setattr(preparing, "prepare_from", lambda src, dst: (dst / "chat_template.jinja").write_text("new"))
    preparing.prepare(model)
    assert mine.read_text() == "mine" and (model / "chat_template.jinja").read_text() == "new"


@pytest.mark.parametrize("inside", ["source", "head", "linked file"])
def test_setup_does_not_remove_files_it_has_to_read(monkeypatch, tmp_path, preparing, inside):
    model, other = tmp_path / "qwen4", tmp_path / "other"
    _cached_copy(model)
    _cached_copy(other, skip={"tokenizer.json"})
    (model / preparing.PREPARED).write_text("")
    if inside == "linked file":
        (other / "tokenizer.json").symlink_to(model / "tokenizer.json")
    source, head = (model if inside == name else other for name in ("source", "head"))
    monkeypatch.setattr(preparing, "source_dir", lambda source, local_only=False: preparing.Path(source))
    before = sorted(model.iterdir())
    with pytest.raises(SystemExit, match="that it has to read"):
        preparing.prepare(model, str(source), head=head)
    assert sorted(model.iterdir()) == before


def test_setup_uses_a_folder_with_other_kinds_of_files(tmp_path, preparing):
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / ".DS_Store").write_text("")
    (model / "notes.txt").write_text("mine")
    preparing.prepare(model)
    assert (model / preparing.PREPARED).exists() and (model / "notes.txt").read_text() == "mine"


def test_an_interrupted_setup_can_be_run_again(monkeypatch, tmp_path, preparing):
    """The mark is there before the first file is replaced, so a stop at any point after leaves a folder known
    as breakaway's, and it goes once the model is prepared."""
    model = tmp_path / "elsewhere"
    shard = model / "model-00001-of-00007.safetensors"
    unlink = preparing.Path.unlink

    def marked_first(path, missing_ok=False):
        assert (model / preparing.STARTED).exists()
        unlink(path, missing_ok=missing_ok)

    def interrupted(src, dst):
        shard.write_text("")
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(preparing.Path, "unlink", marked_first)
        m.setattr(preparing, "prepare_from", interrupted)
        for _ in range(2):
            with pytest.raises(KeyboardInterrupt):
                preparing.prepare(model)
    assert shard.exists() and not (model / preparing.PREPARED).exists()
    preparing.prepare(model)
    assert [f.name for f in model.iterdir()] == [preparing.PREPARED]


def test_a_download_that_stops_does_not_claim_the_folder(monkeypatch, tmp_path, preparing):
    def stopped(source, local_only=False):
        return None if local_only else sys.exit("download failed")

    monkeypatch.setattr(preparing, "source_dir", stopped)
    with pytest.raises(SystemExit, match="download failed"):
        preparing.prepare(tmp_path / "qwen4")
    assert not any((tmp_path / "qwen4").iterdir())


def test_a_setup_an_older_version_left_unfinished_is_resumed_in_the_default_folder(tmp_path, preparing, capsys):
    """Up to 0.1.6 nothing marked it. Only breakaway writes in ~/.breakaway/qwen4, and config.json comes last."""
    model = tmp_path / ".breakaway" / "qwen4"
    model.mkdir(parents=True)
    shard = model / "model-00001-of-00007.safetensors"
    shard.write_text("")
    preparing.prepare(model)
    assert not shard.exists() and (model / preparing.PREPARED).exists()
    assert "replacing what an unfinished setup left" in capsys.readouterr().out


@pytest.mark.parametrize("name, linked", [("config.json", False), ("model.safetensors", False), ("notes.txt", True)])
def test_a_model_put_in_the_default_folder_is_left_alone(tmp_path, preparing, name, linked):
    """A whole model copied there, weights under a name setup never writes, or the folder linked to where another
    program keeps its weights."""
    model = tmp_path / ".breakaway" / "qwen4"
    model.parent.mkdir()
    files = tmp_path / "theirs" if linked else model
    files.mkdir()
    if linked:
        model.symlink_to(files)
    (files / name).write_text("{}")
    shard = files / "model-00001-of-00002.safetensors"
    shard.write_text("")
    with pytest.raises(SystemExit, match="can't tell are its own"):
        preparing.prepare(model)
    assert shard.exists()


@pytest.fixture
def downloading(monkeypatch, tmp_path, preparing):
    """prepare with a 1000-byte source that isn't in the cache in full; its cached files go in the folder given."""
    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setitem(preparing.DOWNLOAD_BYTES, preparing.REPO, 1000)
    monkeypatch.setattr(
        preparing, "source_dir", lambda source, local_only=False: None if local_only else tmp_path / "snapshot"
    )
    repo = tmp_path / "hub" / "models--unsloth--Qwen4-35B-A3B-MLX-4bit"
    (repo / "blobs").mkdir(parents=True)
    (repo / "snapshots" / preparing.REVISION).mkdir(parents=True)
    return repo


def _needs(monkeypatch, prepare, dst, need):
    """prepare(dst) stops with a byte less than need free, its files untouched, and goes on with need."""
    from types import SimpleNamespace

    before = sorted(dst.iterdir()) if dst.exists() else []
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=need - 1))
    with pytest.raises(SystemExit, match="needs about"):
        prepare.prepare(dst)
    assert sorted(dst.iterdir()) == before
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=need))
    prepare.prepare(dst)


def test_the_disk_check_counts_the_files_already_downloaded(monkeypatch, tmp_path, preparing, downloading):
    """The rerun after a download that stopped needs room for the rest of it and the copy. A file cut off partway
    is downloaded again in full, so it saves nothing."""
    (downloading / "blobs" / "aa").write_bytes(b"x" * 400)
    (downloading / "blobs" / "bb.1a2b3c4d.incomplete").write_bytes(b"x" * 300)
    snapshot = downloading / "snapshots" / preparing.REVISION
    (snapshot / "model-00001-of-00002.safetensors").symlink_to(downloading / "blobs" / "aa")
    (snapshot / "README.md").write_bytes(b"x" * 50)  # not one of the files setup downloads
    _needs(monkeypatch, preparing, tmp_path / "qwen4", 600 + 1000)


def test_the_disk_check_counts_the_files_it_will_replace(monkeypatch, tmp_path, preparing, downloading):
    """They are deleted after the download and before the copy is written."""
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / preparing.STARTED).write_text(preparing.STARTED_TEXT)
    (model / "model-00001-of-00007.safetensors").write_bytes(b"x" * 600)
    (model / "model-mtp.safetensors").write_bytes(b"x" * 100)
    _needs(monkeypatch, preparing, model, 1000 + 300)
    (model / "model-00001-of-00007.safetensors").write_bytes(b"x" * 600)
    (model / "model-mtp.safetensors").write_bytes(b"x" * 100)
    monkeypatch.setattr(preparing, "source_dir", lambda source, local_only=False: tmp_path / "snapshot")
    _needs(monkeypatch, preparing, model, 300)


@pytest.mark.parametrize(
    "hub_free, model_free, short",
    [
        (1000, 1001, []),
        (999, 5000, ["hub"]),
        (5000, 999, ["model"]),
        (998, 999, ["hub", "model"]),
        (1500, 1500, ["this disk"]),  # two volumes sharing one disk's space
    ],
)
def test_the_download_and_the_model_are_checked_on_their_own_disks(
    monkeypatch, tmp_path, preparing, downloading, hub_free, model_free, short
):
    from types import SimpleNamespace

    hub, model = tmp_path / "hub", tmp_path / "model"
    model.mkdir()
    stat = preparing.Path.stat

    def on_two_disks(path, **options):
        if path == model or hub in (path, *path.parents):
            return SimpleNamespace(st_dev=1 if path == model else 2, st_mode=stat(path, **options).st_mode)
        return stat(path, **options)

    monkeypatch.setattr(preparing.Path, "stat", on_two_disks)
    monkeypatch.setattr(
        preparing.shutil, "disk_usage", lambda path: SimpleNamespace(free=model_free if path == model else hub_free)
    )
    lines = preparing.short_of_space(preparing.REPO, model, 1000, 1000)
    assert len(lines) == len(short) and all(name in line for name, line in zip(short, lines, strict=True))


def test_the_disk_check_works_before_there_is_a_download_cache(monkeypatch, tmp_path, preparing):
    from types import SimpleNamespace

    from huggingface_hub import constants

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "none" / "hub"))
    asked = []
    monkeypatch.setattr(preparing.shutil, "disk_usage", lambda path: asked.append(path) or SimpleNamespace(free=2000))
    assert preparing.short_of_space(preparing.REPO, tmp_path, 1000, 1000) == []
    assert asked == [tmp_path, tmp_path]


def test_a_model_can_be_prepared_from_a_local_folder(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from breakaway import prepare

    src, model = tmp_path / "mine", tmp_path / "qwen4"
    _cached_copy(src)
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    monkeypatch.setattr(prepare, "prepare_converted", lambda src, dst, head: None)
    prepare.prepare(model, str(src), head=src)
    assert (model / prepare.PREPARED).read_text().strip() == str(src)


@pytest.mark.parametrize(
    "source, problem",
    [
        ("/gone/model", "/gone/model doesn't exist"),
        ("~/gone", "~/gone doesn't exist"),
        ("./gone", "./gone doesn't exist"),
        ("../gone", "../gone doesn't exist"),
        ("models/gone/4bit", "models/gone/4bit doesn't exist"),
        ("models/gone/", "models/gone/ doesn't exist"),
        ("models/file", "models/file is a file"),
    ],
)
def test_a_source_that_is_no_folder_and_no_repo_stops_setup_first(monkeypatch, tmp_path, preparing, source, problem):
    monkeypatch.setattr(preparing, "source_dir", lambda *a, **k: pytest.fail("went on to the download"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "file").write_text("")
    with pytest.raises(SystemExit) as e:
        preparing.main(["qwen4", "--source", source])
    assert e.value.code.startswith(f"{problem}: ")
    assert [f.name for f in tmp_path.iterdir()] == ["models"]


@pytest.mark.parametrize("source, used", [("models/gone", "models/gone"), ("~/mine", "{home}/mine")])
def test_a_repo_or_a_folder_under_home_is_a_source(monkeypatch, tmp_path, preparing, source, used):
    """models/gone could be a repo, so the hub is asked."""
    used = used.format(home=tmp_path)
    asked = []
    monkeypatch.setattr(preparing, "prepare", lambda dst, source, delete_source: asked.append(source))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mine").mkdir()
    preparing.main(["qwen4", "--source", source])
    assert asked == [used]


def test_a_full_disk_points_to_what_cut_off_downloads_left(monkeypatch, tmp_path, preparing, downloading):
    from types import SimpleNamespace

    monkeypatch.setattr(preparing.shutil, "disk_usage", lambda path: SimpleNamespace(free=0))
    with pytest.raises(SystemExit) as e:
        preparing.prepare(tmp_path / "qwen4")
    assert ".incomplete" not in e.value.code
    with open(downloading / "blobs" / "bb.1a2b3c4d.incomplete", "wb") as f:
        f.truncate(3 * 10**9)  # sparse
    with pytest.raises(SystemExit) as e:
        preparing.prepare(tmp_path / "qwen4")
    assert "left 3 GB" in e.value.code and ".incomplete files in" in e.value.code


def test_a_prepared_model_that_fails_to_load_leaves_no_config(monkeypatch, tmp_path):
    """config.json is what serve looks for: it must not mark a folder whose model doesn't load."""
    import breakaway.load
    from breakaway import prepare

    src = tmp_path / "snapshot"
    _cached_copy(src)
    (src / "config.json").write_text("{}")
    monkeypatch.setattr(prepare.Qwen4Config, "from_file", lambda path: None)
    monkeypatch.setattr(prepare, "rewrite", lambda weights, config: {})
    monkeypatch.setattr(prepare, "write", lambda weights, dst: None)
    monkeypatch.setattr(prepare, "quantization", lambda raw: {})
    monkeypatch.setattr(prepare.mx, "load", lambda path: {})

    def broken(path, lazy=False):
        raise ValueError("bad weights")

    monkeypatch.setattr(breakaway.load, "load", broken)
    dst = tmp_path / "out"
    dst.mkdir()
    with pytest.raises(ValueError):
        prepare.prepare_from(src, dst)
    assert not (dst / "config.json").exists() and (dst / "tokenizer.json").exists()


def test_a_prepared_model_is_named_under_home_with_a_tilde(monkeypatch, tmp_path, capsys):
    from pathlib import Path

    import breakaway.load
    from breakaway import prepare

    src = tmp_path / "snapshot"
    _cached_copy(src)
    (src / "config.json").write_text("{}")
    for name, fake in [("rewrite", lambda w, c: {}), ("write", lambda w, d: None), ("quantization", lambda r: {})]:
        monkeypatch.setattr(prepare, name, fake)
    monkeypatch.setattr(prepare.Qwen4Config, "from_file", lambda path: None)
    monkeypatch.setattr(prepare.mx, "load", lambda path: {})
    monkeypatch.setattr(breakaway.load, "load", lambda path, lazy=False: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    (tmp_path / "qwen4").mkdir()
    prepare.prepare_from(src, tmp_path / "qwen4")
    assert "prepared ~/qwen4" in capsys.readouterr().out


def _running(srv):
    import threading

    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_another_program_on_the_port_is_not_taken_for_breakaway(monkeypatch, tmp_path, a_48gb_mac):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from breakaway.server import Server, ServerConfig

    class Other(BaseHTTPRequestHandler):
        def do_HEAD(self):
            self.send_response(200)
            self.end_headers()

    other = _running(ThreadingHTTPServer(("127.0.0.1", 0), Other))
    ours = _running(Server(("127.0.0.1", 0), ServerConfig()))
    try:
        assert cli.probe(other.server_address[1]) == "other"
        assert cli.probe(ours.server_address[1]) == "breakaway"
        monkeypatch.setattr(cli, "STATE", tmp_path)
        monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/true")
        with pytest.raises(SystemExit) as e:
            cli.main(["--model-dir", str(tmp_path), "claude", "--port", str(other.server_address[1])])
        assert "in use by another program" in str(e.value.code)
    finally:
        other.shutdown()
        ours.shutdown()


def test_a_command_held_up_by_another_says_so(monkeypatch, tmp_path, capsys):
    import threading

    monkeypatch.setattr(cli, "STATE", tmp_path)
    with cli.locked():
        pass
    assert capsys.readouterr().err == ""
    done = threading.Event()

    def second():
        with cli.locked():
            done.set()

    with cli.locked():
        thread = threading.Thread(target=second, daemon=True)
        thread.start()
        assert not done.wait(0.3)
        out, err = capsys.readouterr()
        assert "waiting" in err and out == ""  # `breakaway claude -p ... > file` keeps only the reply
    assert done.wait(5)
    thread.join()


def test_a_command_held_up_after_its_terminal_closed_still_gets_the_lock(monkeypatch, tmp_path):
    """It is the last session leaving: without the lock it wouldn't stop the server."""
    import threading

    class Closed:
        def write(self, text):
            raise OSError(5, "Input/output error")

        flush = write

    monkeypatch.setattr(cli, "STATE", tmp_path)
    got = []

    def leaving():
        try:
            with cli.locked():
                got.append("lock")
        except OSError as e:
            got.append(e)

    with cli.locked():
        monkeypatch.setattr(cli.sys, "stderr", Closed())
        monkeypatch.setattr(cli.sys, "stdout", Closed())
        thread = threading.Thread(target=leaving, daemon=True)
        thread.start()
        thread.join(0.3)
        assert got == []
    thread.join(5)
    assert got == ["lock"]


def test_sessions_started_together_start_one_server(monkeypatch, tmp_path, a_48gb_mac):
    import threading
    import time

    up_at = []
    started = []

    class Server:
        pid = 1 << 22

        def poll(self):
            return None

    def popen(argv, **kw):
        started.append(argv)
        up_at.append(time.monotonic() + 1)
        return Server()

    monkeypatch.setattr(cli, "STATE", tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/true")
    monkeypatch.setattr(cli, "probe", lambda port: "breakaway" if up_at and time.monotonic() >= up_at[0] else None)
    monkeypatch.setattr(cli, "server_header", lambda port: f"breakaway/{cli.__version__}")
    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    monkeypatch.setattr(cli.subprocess, "call", lambda argv, env: time.sleep(0.5) or 0)
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    monkeypatch.setattr(cli, "stop_server", lambda port: True)
    (tmp_path / "qwen4").mkdir()
    (tmp_path / "qwen4" / "config.json").write_text("{}")
    codes = []

    def session():
        try:
            cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude"])
        except SystemExit as e:
            codes.append(e.code)

    sessions = [threading.Thread(target=session) for _ in range(2)]
    for t in sessions:
        t.start()
    for t in sessions:
        t.join(10)
    assert codes == [0, 0]
    assert len(started) == 1


def test_the_server_stops_only_when_the_last_session_leaves(monkeypatch, tmp_path):
    import os
    import subprocess

    monkeypatch.setattr(cli, "STATE", tmp_path)
    other = subprocess.Popen(["sleep", "60"])
    try:
        for pid in (os.getpid(), other.pid):
            (cli.sessions(8123) / str(pid)).touch()
        assert cli.leave(8123) is False
        other.kill()
        other.wait()
        (cli.sessions(8123) / str(os.getpid())).touch()
        assert cli.leave(8123) is True
        assert not any(cli.sessions(8123).iterdir())
    finally:
        other.kill()


def test_doctor_gives_a_report_link_and_a_filing_command_without_the_account_name(monkeypatch, tmp_path, capsys):
    import types

    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(cli.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda name: str(tmp_path / ".local" / "bin" / "claude"))
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="Apple M5 Pro"))
    monkeypatch.setattr("breakaway.runtime.available_memory", lambda: int(20.5 * 2**30))
    cli.main(["--model-dir", str(tmp_path / ".breakaway" / "qwen4"), "doctor"])
    out = capsys.readouterr().out
    assert str(tmp_path) not in out
    assert "~/.breakaway/qwen4 (missing" in out and "~/.local/bin/claude" in out
    assert f"version={cli.__version__}" in out and "mac=Apple+M5+Pro%2C+48+GB" in out
    assert "gh issue create --repo Anubhav-Goyal01/breakaway --title" in out
    assert "free memory  20.5 GiB before swapping" in out
    assert "GPU memory   not reported" in out and "plan         4-bit model, 128K tokens" in out


def test_doctor_runs_on_a_machine_that_is_refused(monkeypatch, tmp_path, capsys):
    """doctor must not need macOS's tools on a refused machine."""

    def no_sysctl(*a, **k):
        raise FileNotFoundError("sysctl")

    monkeypatch.setattr(cli, "machine", lambda: ("Linux", "aarch64", 0.0))
    monkeypatch.setattr(cli.subprocess, "run", no_sysctl)
    cli.main(["--model-dir", str(tmp_path / "qwen4"), "doctor"])
    out = capsys.readouterr().out
    assert "Linux on aarch64" in out and "Apple Silicon Macs only" in out and "mac=Linux+on+aarch64" in out
    assert "GPU memory" not in out and "free memory" not in out


@pytest.mark.skipif(sys.platform != "darwin", reason="reads this Mac's memory")
def test_the_machine_is_read_without_sbin_on_the_path(monkeypatch, tmp_path, capsys):
    """cron, env -i and some tool runners leave /usr/sbin, where sysctl is, off the PATH."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    system, arch, memory = cli.machine()
    assert system == "Darwin" and memory > 0
    cli.main(["--model-dir", str(tmp_path / "qwen4"), "doctor"])
    assert "Apple" in capsys.readouterr().out


@pytest.fixture
def signals():
    """Restores the handlers claude() installs."""
    import signal

    saved = {s: signal.getsignal(s) for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    yield
    for s, handler in saved.items():
        signal.signal(s, handler)


def _child(*argv):
    import subprocess
    import sys

    return subprocess.Popen([sys.executable, *argv], stdout=subprocess.PIPE, text=True)


def test_stopping_a_server_this_session_started_returns_once_it_exits(monkeypatch, tmp_path):
    import time

    serve = (
        "from breakaway.server import Server, ServerConfig\n"
        "s = Server(('127.0.0.1', 0), ServerConfig())\n"
        "print(s.server_address[1], flush=True)\n"
        "s.serve_forever()\n"
    )
    child = _child("-c", serve, "breakaway.server")
    try:
        port = int(child.stdout.readline())
        monkeypatch.setattr(cli, "STATE", tmp_path)
        (tmp_path / f"server-{port}.pid").write_text(str(child.pid))
        start = time.monotonic()
        assert cli.stop_server(port)
        assert time.monotonic() - start < 3
        assert cli.probe(port) is None
    finally:
        child.kill()


def test_a_server_still_loading_is_stopped(monkeypatch, tmp_path):
    loading = _child("-c", "import time; time.sleep(60)", "breakaway.server")
    try:
        monkeypatch.setattr(cli, "STATE", tmp_path)
        (tmp_path / "server-8123.pid").write_text(str(loading.pid))
        assert cli.stop_server(8123)
        assert loading.poll() is not None
    finally:
        loading.kill()


def test_a_pid_file_naming_another_program_stops_nothing(monkeypatch, tmp_path):
    other = _child("-c", "import time; time.sleep(60)")
    try:
        monkeypatch.setattr(cli, "STATE", tmp_path)
        (tmp_path / "server-8123.pid").write_text(str(other.pid))
        assert not cli.stop_server(8123)
        assert other.poll() is None
        assert not (tmp_path / "server-8123.pid").exists()
    finally:
        other.kill()


@pytest.mark.parametrize("content", ["", "not a pid\n"])
def test_a_broken_pid_file_stops_nothing(monkeypatch, tmp_path, content):
    monkeypatch.setattr(cli, "STATE", tmp_path)
    (tmp_path / "server-8123.pid").write_text(content)
    assert not cli.stop_server(8123)
    assert not (tmp_path / "server-8123.pid").exists()


def test_a_stray_file_among_the_sessions_is_ignored(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "STATE", tmp_path)
    (cli.sessions(8123) / ".DS_Store").touch()
    assert cli.leave(8123)


def _fake_session(monkeypatch, tmp_path, call):
    monkeypatch.setattr(cli, "STATE", tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/true")
    monkeypatch.setattr(cli, "server_header", lambda port: f"breakaway/{cli.__version__}")
    monkeypatch.setattr(cli.subprocess, "call", call)
    stopped = []
    monkeypatch.setattr(cli, "stop_server", lambda port: stopped.append(port) or True)
    (tmp_path / "qwen4").mkdir()
    (tmp_path / "qwen4" / "config.json").write_text("{}")
    return stopped


def test_closing_the_terminal_still_stops_the_server(monkeypatch, tmp_path, a_48gb_mac, signals):
    import os
    import signal
    import time

    def hang_up(argv, env):
        os.kill(os.getpid(), signal.SIGHUP)
        time.sleep(5)
        return 0

    signal.signal(signal.SIGHUP, lambda *a: pytest.fail("the hangup was not handled"))
    stopped = _fake_session(monkeypatch, tmp_path, hang_up)
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude"])
    assert e.value.code == 128 + signal.SIGHUP
    assert stopped == [8080]


@pytest.mark.parametrize("hung_up", [True, False])
def test_a_second_close_signal_does_not_cut_off_stopping_the_server(
    monkeypatch, tmp_path, a_48gb_mac, signals, hung_up
):
    """zsh passes the hangup on to its jobs, so closing its window sends two."""
    import os
    import signal

    def session(argv, env):
        if hung_up:
            try:
                os.kill(os.getpid(), signal.SIGHUP)
            except SystemExit:
                assert signal.getsignal(signal.SIGHUP) == signal.SIG_IGN  # from here on, not only once cleaning up
                raise
        return 0

    def leave(port):
        os.kill(os.getpid(), signal.SIGHUP)
        os.kill(os.getpid(), signal.SIGTERM)
        return True

    for sig in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(sig, lambda *a: pytest.fail("the signal was not handled"))
    stopped = _fake_session(monkeypatch, tmp_path, session)
    monkeypatch.setattr(cli, "leave", leave)
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude"])
    assert e.value.code == (128 + signal.SIGHUP if hung_up else 0)
    assert stopped == [8080]


def test_ctrl_c_while_the_model_loads_stops_the_loading_server(monkeypatch, tmp_path, a_48gb_mac, signals):
    stopped = []

    class Server:
        pid = 1 << 22

        def poll(self):
            return None

        def terminate(self):
            stopped.append("terminate")

        def wait(self):
            stopped.append("wait")

    def interrupt(seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "STATE", tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/true")
    monkeypatch.setattr(cli, "probe", lambda port: None)
    monkeypatch.setattr(cli.subprocess, "Popen", lambda argv, **kw: Server())
    monkeypatch.setattr(cli.time, "sleep", interrupt)
    (tmp_path / "qwen4").mkdir()
    (tmp_path / "qwen4" / "config.json").write_text("{}")
    try:
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude"])
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C ended in a traceback")
    except SystemExit as e:
        assert e.code == 130
    assert stopped == ["terminate", "wait"]
    assert not (tmp_path / "server-8080.pid").exists()


def test_serve_help_works_before_setup_and_lists_only_what_a_user_passes(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(tmp_path / "none"), "serve", "--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0 and out.startswith("usage: breakaway serve")
    assert "--port" in out and "model_dir" not in out and "--mtp" not in out


def test_messages_show_paths_under_home_with_a_tilde(monkeypatch, tmp_path):
    from pathlib import Path

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(SystemExit) as e:
        cli.server_argv(tmp_path / "models" / "qwen4", True, [], 48.0)
    assert e.value.code == "no model in ~/models/qwen4: run `breakaway setup` first"


def test_stop_says_so_when_the_server_outlives_the_wait(monkeypatch, tmp_path, capsys):
    import argparse

    monkeypatch.setattr(cli, "STATE", tmp_path)
    (tmp_path / "server-8080.pid").write_text("123")
    monkeypatch.setattr(cli, "stop_server", lambda port: False)
    monkeypatch.setattr(cli, "probe", lambda port: "breakaway")
    cli.stop(argparse.Namespace(port=8080))
    assert "didn't stop within 30 seconds" in capsys.readouterr().out


def test_claude_code_gets_this_server_whatever_its_settings_say(monkeypatch, tmp_path, a_48gb_mac, signals):
    import json
    import os

    seen = {}

    def call(argv, env):
        path = argv[argv.index("--settings") + 1]
        seen.update(path=path, mode=os.stat(path).st_mode & 0o777, env=json.loads(open(path).read())["env"])
        return 0

    monkeypatch.setenv("BREAKAWAY_API_KEY", "k3y")
    _fake_session(monkeypatch, tmp_path, call)
    with pytest.raises(SystemExit):
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude"])
    assert seen["mode"] == 0o600
    env = seen["env"]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8080" and env["ANTHROPIC_AUTH_TOKEN"] == "k3y"
    assert env["ANTHROPIC_API_KEY"] == ""
    for provider in ("BEDROCK", "VERTEX", "FOUNDRY", "MANTLE", "ANTHROPIC_AWS", "ANTHROPIC_GOOGLE_CLOUD"):
        assert env[f"CLAUDE_CODE_USE_{provider}"] == ""
    assert not os.path.exists(seen["path"])


@pytest.mark.parametrize("form", ["file", "file=", "json"])
def test_a_users_own_settings_for_claude_are_merged_not_dropped(monkeypatch, tmp_path, a_48gb_mac, signals, form):
    """claude takes one --settings: passing the user's beside ours would drop one of them."""
    import json

    theirs = {"model": "qwen4", "env": {"MY_KEY": "1", "ANTHROPIC_BASE_URL": "https://elsewhere.example"}}
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(theirs))
    passed = {
        "file": ["--settings", str(path)],
        "file=": [f"--settings={path}"],
        "json": ["--settings", json.dumps(theirs)],
    }[form]
    seen = {}

    def call(argv, env):
        assert argv.count("--settings") == 1 and not any(a.startswith("--settings=") for a in argv)
        seen.update(json.loads(open(argv[argv.index("--settings") + 1]).read()), rest=argv[3:])
        return 0

    _fake_session(monkeypatch, tmp_path, call)
    with pytest.raises(SystemExit):
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude", *passed, "-p", "hi"])
    assert seen["model"] == "qwen4" and seen["env"]["MY_KEY"] == "1"
    assert seen["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8080"
    assert seen["rest"] == ["-p", "hi"]


@pytest.mark.parametrize("version, said", [("0.1.0", True), (cli.__version__, False)])
def test_claude_says_when_the_running_server_is_another_version(
    monkeypatch, tmp_path, a_48gb_mac, signals, capsys, version, said
):
    """After an upgrade a server started before it keeps running the old code. On stderr: `claude -p` is piped."""
    _fake_session(monkeypatch, tmp_path, lambda argv, env: 0)
    monkeypatch.setattr(cli, "server_header", lambda port: f"breakaway/{version}")
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "claude"])
    out, err = capsys.readouterr()
    assert e.value.code == 0 and out == ""
    assert (f"is breakaway 0.1.0 and this is {cli.__version__}" in err and "`breakaway stop`" in err) == said
    assert said or err == ""


def test_claude_code_loads_every_tool_up_front(monkeypatch):
    monkeypatch.delenv("ENABLE_TOOL_SEARCH", raising=False)
    assert cli.claude_env(8080)["ENABLE_TOOL_SEARCH"] == "false"


def test_claude_codes_tested_defaults_outrank_its_settings_files(monkeypatch):
    """A settings file's "ANTHROPIC_MODEL": "opus" beats the shell; the --settings file beats it."""
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    env = cli.pinned_settings(8080)["env"]
    assert env["ANTHROPIC_MODEL"] == "qwen4" and env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "131072"
    monkeypatch.setenv("ANTHROPIC_MODEL", "from-shell")
    assert cli.pinned_settings(8080)["env"]["ANTHROPIC_MODEL"] == "from-shell"
    own = {"env": {"ANTHROPIC_MODEL": "from-own", "ANTHROPIC_BASE_URL": "https://elsewhere.example"}}
    env = cli.pinned_settings(8080, own)["env"]
    assert env["ANTHROPIC_MODEL"] == "from-own" and env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8080"


def test_ctrl_c_during_setup_exits_quietly(monkeypatch, tmp_path):
    from breakaway import prepare

    def interrupted(dst, source, delete_source=False):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(prepare, "prepare", interrupted)
    try:
        cli.main(["--model-dir", str(tmp_path / "qwen4"), "setup"])
    except KeyboardInterrupt:
        pytest.fail("Ctrl-C ended in a traceback")
    except SystemExit as e:
        assert e.code == 130


@pytest.mark.parametrize(
    "memory, source, window, output, extra",
    [
        (
            16.0,
            "Thuul/Qwen4-35B-A3B-mlx-2bit-dwq",
            65536,
            8000,
            [*SMALL, "--think-budget", "2048", "--expert-slots", "97"],
        ),
        (
            18.0,
            "Thuul/Qwen4-35B-A3B-mlx-2bit-dwq",
            65536,
            8000,
            [*SMALL, "--think-budget", "2048", "--expert-slots", "97"],
        ),
        (24.0, "Thuul/Qwen4-35B-A3B-mlx-2bit-dwq", 65536, 8000, [*SMALL, "--think-budget", "2048"]),
        (32.0, "Thuul/Qwen4-35B-A3B-mlx-3bit-dwq", 65536, 8000, list(SMALL)),
        (36.0, "unsloth/Qwen4-35B-A3B-MLX-4bit", 65536, 8000, []),
        (48.0, "unsloth/Qwen4-35B-A3B-MLX-4bit", 131072, 16000, []),
        (128.0, "unsloth/Qwen4-35B-A3B-MLX-4bit", 131072, 16000, []),
    ],
)
def test_each_mac_size_gets_its_model_window_and_slots(monkeypatch, tmp_path, memory, source, window, output, extra):
    """setup fetches the file the Mac's memory holds; the server and Claude Code get the window it held."""
    from breakaway import prepare

    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", memory))
    monkeypatch.setattr(cli, "servers", lambda: [])
    got = []
    monkeypatch.setattr(prepare, "prepare", lambda dst, source, delete_source=False: got.append(source))
    model = tmp_path / "qwen4"
    cli.main(["--model-dir", str(model), "setup"])
    assert got == [source]
    _cached_copy(model)
    argv = cli.server_argv(model, False, ["--port", "8081"], memory)
    assert argv == [str(model), "--max-len", str(window), *extra, "--port", "8081"]
    env = cli.pinned_settings(8081)["env"]
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == str(window) and env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == str(output)
    # What the user passes wins over the plan.
    argv = cli.server_argv(model, False, ["--max-len=32768", "--slots", "3"], memory)
    assert "--slots" not in argv[1:-2] and argv.count("--max-len=32768") == 1 and "--max-len" not in argv


@pytest.mark.parametrize(
    "memory, limit_gib, window",
    [
        (24.0, 17.76, 65536),  # a 24 GB M4 Pro's reported limit
        (24.0, 16.4, 65536),
        (24.0, 16.0, 49152),
        (24.0, 12.0, 49152),  # below every peak: the smallest window
        (32.0, 24.0, 65536),
        (32.0, 20.2, 65536),
        (32.0, 19.8, 49152),
        (32.0, 19.0, 49152),  # below the 3-bit's 48K peak too
        (48.0, 12.0, 131072),  # the 4-bit plans keep their window
        (24.0, None, 65536),  # no limit reported: the table's window
        (16.0, 10.67, 65536),  # a 16 GB Mac's usual limit; its plan reads experts from the file, so it peaks lower
        (16.0, 10.5, 65536),
        (16.0, 10.48, 49152),
        (16.0, None, 65536),
    ],
)
def test_a_small_macs_window_follows_the_gpu_memory_mlx_may_use(monkeypatch, memory, limit_gib, window):
    """A window is used only when MLX's limit is a GiB above the model's measured peak at that window."""
    monkeypatch.setattr(cli, "gpu_limit", lambda: limit_gib and int(limit_gib * 2**30))
    assert cli.plan(memory)[1] == window
    assert cli.tested_env(memory)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == str(window)


def test_a_model_set_up_for_a_bigger_mac_is_set_up_again(monkeypatch, tmp_path, capsys):
    """The 4-bit set up on a 32 GB Mac doesn't fit its GPU memory at any window: serve refuses it and says how to
    replace it, and setup replaces it. A model from the user's own folder is left alone."""
    from breakaway import prepare

    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 32.0))
    monkeypatch.setattr(cli, "servers", lambda: [])
    got = []
    monkeypatch.setattr(prepare, "prepare", lambda dst, source, delete_source=False: got.append(source))
    model = tmp_path / "qwen4"
    _cached_copy(model)
    (model / prepare.PREPARED).write_text(f"{prepare.REPO} {prepare.REVISION}\n")
    for memory in (24.0, 32.0):
        with pytest.raises(SystemExit, match="too big for this Mac. Run `breakaway setup`"):
            cli.server_argv(model, True, [], memory)
    assert cli.server_argv(model, True, [], 36.0)[3:5] == ["--max-len", "65536"]
    cli.main(["--model-dir", str(model), "setup"])
    assert got == ["Thuul/Qwen4-35B-A3B-mlx-3bit-dwq"]
    (model / prepare.PREPARED).write_text("")  # marked before sources were recorded: that was the 4-bit
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    cli.main(["--model-dir", str(model), "setup"])
    assert got == ["Thuul/Qwen4-35B-A3B-mlx-3bit-dwq"] and "already set up" in capsys.readouterr().out
    (model / prepare.PREPARED).write_text("/Users/me/my-qwen4\n")  # prepared from a folder of the user's own
    cli.main(["--model-dir", str(model), "setup"])
    assert len(got) == 1 and "already set up" in capsys.readouterr().out


def test_a_converted_checkpoint_is_copied_without_vision_and_with_the_mtp_head(monkeypatch, tmp_path):
    """Thuul's files are already in breakaway's layout and carry no MTP head: prepare copies them, drops the
    vision tower, and adds Unsloth's head with its quantization. Another source's shards in the folder go first:
    every shard there is loaded."""
    import json
    from types import SimpleNamespace

    import mlx.core as mx

    from breakaway import load, prepare

    src, head = tmp_path / "thuul", tmp_path / "head"
    src.mkdir(), head.mkdir()
    first, second = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    mx.save_safetensors(str(src / first), {"model.layers.0.w": mx.ones((2,)), "vision_tower.x": mx.ones((3,))})
    mx.save_safetensors(str(src / second), {"model.layers.1.w": mx.zeros((2,))})
    weight_map = {"model.layers.0.w": first, "vision_tower.x": first, "model.layers.1.w": second}
    index = {"metadata": {"total_size": 4 * 7}, "weight_map": weight_map}  # float32: 2 + 3 + 2 values
    (src / "model.safetensors.index.json").write_text(json.dumps(index))
    quant = {"group_size": 64, "bits": 2, "mode": "affine", "vision_tower.x": {"bits": 8, "group_size": 64}}
    (src / "config.json").write_text(json.dumps({"quantization": quant}))
    for name in prepare.TOKENIZER:
        (src / name).write_text(name)
    mtp = {"mtp.fc": {"bits": 8, "group_size": 64, "mode": "affine"}}
    (head / "config.json").write_text(json.dumps({"quantization": {"bits": 4, "group_size": 64, **mtp}}))
    (head / "model-mtp.safetensors").write_text("head")
    monkeypatch.setattr(load, "load", lambda path, lazy=False: None)
    monkeypatch.setattr(prepare, "source_dir", lambda source, local_only=False, patterns=None: src)
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=1e12))
    dst = tmp_path / "out"
    dst.mkdir()
    stale = [dst / f"model-0000{i}-of-00007.safetensors" for i in range(1, 8)]  # the 4-bit's, on a Mac now 24 GB
    for f in stale:
        f.write_text("")
    (dst / prepare.PREPARED).write_text(" ".join(prepare.SOURCES[4]))
    prepare.prepare(dst, prepare.SOURCES[2][0], head=head)

    assert not any(f.exists() for f in stale)
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == {"model.layers.0.w", "model.layers.1.w"}
    assert index["metadata"]["total_size"] == 4 * 4
    assert set(mx.load(str(dst / first))) == {"model.layers.0.w"}
    assert (dst / second).read_bytes() == (src / second).read_bytes()
    config = json.loads((dst / "config.json").read_text())
    assert config["quantization"]["mtp.fc"] == mtp["mtp.fc"] and "vision_tower.x" not in config["quantization"]
    assert (dst / "model-mtp.safetensors").read_text() == "head" and (dst / "tokenizer.json").read_text()
    assert (dst / prepare.PREPARED).read_text().split() == list(prepare.SOURCES[2])


def test_a_window_below_every_tested_one_is_said_once(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "gpu_limit", lambda: 12 * 2**30)
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text('{"quantization": {"bits": 2, "group_size": 64}}')
    cli.server_argv(model, False, [], 24.0)
    assert capsys.readouterr().err.count("macOS lets the GPU use 12.0 GiB") == 1
    monkeypatch.setattr(cli, "gpu_limit", lambda: int(17.76 * 2**30))
    cli.server_argv(model, False, [], 24.0)
    assert "macOS lets the GPU use" not in capsys.readouterr().err


def test_the_4_bit_plans_never_ask_for_the_gpu_limit(monkeypatch):
    def unreachable():
        raise AssertionError("asked")

    monkeypatch.setattr(cli, "gpu_limit", unreachable)
    assert cli.plan(48.0)[1] == 131072 and cli.plan(36.0)[1] == 65536


@pytest.mark.parametrize(
    "info, limit",
    [
        (lambda: {"max_recommended_working_set_size": 40 * 2**30}, 40 * 2**30),
        (lambda: {"max_recommended_working_set_size": 0}, None),
        (lambda: {}, None),
        (lambda: (_ for _ in ()).throw(RuntimeError("no GPU")), None),
    ],
)
def test_the_gpu_limit_is_what_mlx_reports(monkeypatch, info, limit):
    import mlx.core as mx

    monkeypatch.setattr(mx, "device_info", info)
    REAL_GPU_LIMIT.cache_clear()
    try:
        assert REAL_GPU_LIMIT() == limit
    finally:
        REAL_GPU_LIMIT.cache_clear()


def test_doctor_gives_no_plan_where_serve_would_not_run_it(monkeypatch, tmp_path, capsys):
    import types

    from breakaway import prepare

    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="Apple M4"))
    monkeypatch.setattr("breakaway.runtime.available_memory", lambda: 20 * 2**30)
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 8.0))
    cli.main(["--model-dir", str(tmp_path / "none"), "doctor"])
    assert "plan " not in capsys.readouterr().out
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / prepare.PREPARED).write_text(f"{prepare.REPO} {prepare.REVISION}\n")
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 32.0))
    cli.main(["--model-dir", str(model), "doctor"])
    assert "plan         the model is too big for this Mac" in capsys.readouterr().out


def test_the_window_notice_is_left_out_when_the_user_sets_the_window(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(cli, "gpu_limit", lambda: 12 * 2**30)
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text('{"quantization": {"bits": 2, "group_size": 64}}')
    cli.server_argv(model, False, ["--max-len", "16384"], 24.0)
    assert "macOS lets the GPU use" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "quantization, memory, refused",
    [
        ({"bits": 4, "group_size": 64}, 32.0, True),
        ({"bits": 4, "group_size": 64}, 24.0, True),
        ({"bits": 4, "group_size": 64}, 36.0, False),
        ({"bits": 3, "group_size": 64}, 32.0, False),
        ({"bits": 3, "group_size": 64}, 24.0, True),
        ({"bits": 2, "group_size": 64}, 24.0, False),
        ({"bits": 8, "group_size": 64}, 128.0, False),  # big Macs run what they're given
        (None, 32.0, True),  # not quantized
    ],
)
def test_a_model_from_the_users_own_folder_is_sized_by_its_config(monkeypatch, tmp_path, quantization, memory, refused):
    import json

    from breakaway import prepare

    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({"quantization": quantization} if quantization else {}))
    (model / prepare.PREPARED).write_text("/Users/me/my-qwen4\n")
    if refused:
        with pytest.raises(SystemExit, match="too big for this Mac"):
            cli.server_argv(model, False, [], memory)
    else:
        cli.server_argv(model, False, [], memory)


@pytest.mark.parametrize(
    "config",
    [
        [],  # not an object
        {"quantization": True},
        {"quantization": {"bits": 4, "group_size": 64, "model.layers.0.mlp.down_proj": {"bits": 2, "group_size": 64}}},
        {"quantization_config": {"quant_method": "mxfp4"}},
    ],
)
def test_a_folder_whose_bits_are_not_certain_is_not_refused(monkeypatch, tmp_path, config):
    import json

    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text(json.dumps(config))
    assert cli.config_bits(model) is None
    assert not cli.too_big(24.0, model)
    cli.server_argv(model, False, [], 24.0)


def test_a_folder_sized_by_quantization_config_alone(tmp_path):
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text('{"quantization_config": {"bits": 4, "group_size": 64}}')
    assert cli.too_big(32.0, model)


@pytest.mark.parametrize("rest", [["--think-budget", "0"], ["--think-budget=0"]])
def test_the_users_think_budget_replaces_the_24_gb_plans(tmp_path, rest):
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text('{"quantization": {"bits": 2, "group_size": 64}}')
    argv = cli.server_argv(model, False, rest, 24.0)
    assert [a for a in argv if a.startswith("--think-budget")] == rest[:1] and argv[-len(rest) :] == rest


def test_the_16_gb_plans_window_is_its_own(monkeypatch, tmp_path, capsys):
    """Its experts are read from the file, so it has its own peak: the GPU limit macOS usually gives, under every
    other plan's peaks, keeps its 64K window with no notice. Under its own, the window is smaller and serve says so."""
    monkeypatch.setattr(cli, "gpu_limit", lambda: int(10.67 * 2**30))
    model = tmp_path / "qwen4"
    model.mkdir()
    (model / "config.json").write_text('{"quantization": {"bits": 2, "group_size": 64}}')
    argv = cli.server_argv(model, True, [], 16.0)
    assert argv[argv.index("--expert-slots") + 1] == "97" and argv[argv.index("--max-len") + 1] == "65536"
    assert capsys.readouterr().err == "" and not cli.too_big(16.0, model)
    assert cli.server_argv(model, True, ["--expert-slots", "0"], 16.0).count("--expert-slots") == 1
    monkeypatch.setattr(cli, "gpu_limit", lambda: 9 * 2**30)
    argv = cli.server_argv(model, True, [], 16.0)
    assert argv[argv.index("--max-len") + 1] == "49152"
    assert "macOS lets the GPU use 9.0 GiB" in capsys.readouterr().err


@pytest.fixture
def setups(monkeypatch, tmp_path):
    """setup on a Mac of the size given, its preparing replaced by one that writes small files and the mark."""
    from types import SimpleNamespace

    from breakaway import prepare

    kit = SimpleNamespace(root=tmp_path / "qwen4", ran=[], during=lambda dst: None)
    kit.three, kit.four = kit.root / "qwen4-3bit", kit.root / "qwen4-4bit"
    bits_of = {repo: bits for bits, (repo, _) in prepare.SOURCES.items()}

    def mark(folder, bits):
        _cached_copy(folder)
        (folder / "model-00001-of-00002.safetensors").write_text(f"{bits}-bit weights")
        (folder / prepare.PREPARED).write_text(" ".join(prepare.SOURCES[bits]) + "\n")

    def fake_prepare(dst, source, delete_source=False):
        kit.ran.append((dst, bits_of[source]))
        kit.during(dst)
        mark(dst, bits_of[source])

    def run(memory, *options):
        monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", memory))
        cli.main(["--model-dir", str(kit.root), "setup", *options])

    kit.mark, kit.run = mark, run
    monkeypatch.setattr(cli, "servers", lambda: [])
    monkeypatch.setattr(prepare, "prepare", fake_prepare)
    return kit


def _files(folder):
    return {f.name: f.read_bytes() for f in folder.iterdir() if f.is_file()}


@pytest.mark.parametrize("memory, window", [(36.0, "65536"), (48.0, "131072"), (128.0, "131072")])
def test_the_3_bit_keeps_a_bigger_macs_window_and_slots(monkeypatch, setups, memory, window):
    """The window is the Mac's, whatever the 3-bit's peaks on small Macs say; only the tables' place is set."""
    monkeypatch.setattr(cli, "gpu_limit", lambda: 19 * 2**30)
    setups.run(memory, "--bits", "3")
    assert setups.ran == [(setups.three, 3)] and cli.model_in_use(setups.root) == setups.three
    argv = cli.server_argv(setups.three, False, [], memory)
    assert argv == [str(setups.three), "--max-len", window, "--tables", "file"]
    assert cli.server_argv(setups.three, False, ["--tables=auto"], memory)[1:] == ["--max-len", window, "--tables=auto"]
    assert cli.tested_env(memory)["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == window


def test_switching_keeps_both_models_and_says_where_they_are(setups, capsys):
    setups.mark(setups.root, 4)
    before = _files(setups.root)
    setups.run(48.0, "--bits", "3")
    out = capsys.readouterr().out
    assert f"in use: the 3-bit model in {setups.three}" in out
    assert f"not in use: the 4-bit model in {setups.root} (0.0 GB)" in out
    assert before.items() <= _files(setups.root).items()
    setups.run(48.0)  # a plain setup keeps the choice
    out = capsys.readouterr().out
    assert "already set up" in out and f"in use: the 3-bit model in {setups.three}" in out
    setups.run(48.0, "--bits", "4")
    assert f"in use: the 4-bit model in {setups.root}" in capsys.readouterr().out
    assert cli.model_in_use(setups.root) == setups.root and (setups.three / "config.json").exists()
    setups.run(48.0, "--bits", "3")
    assert cli.model_in_use(setups.root) == setups.three
    assert setups.ran == [(setups.three, 3)]  # neither was prepared again


@pytest.mark.parametrize("stop", [KeyboardInterrupt, SystemExit("download failed")])
def test_a_switch_that_stops_leaves_the_model_in_use(setups, capsys, stop):
    setups.mark(setups.root, 4)
    before = _files(setups.root)

    def stopped(dst):
        dst.mkdir()
        (dst / "model-00001-of-00002.safetensors").write_text("part")
        raise stop

    setups.during = stopped
    with pytest.raises(SystemExit):
        setups.run(48.0, "--bits", "3")
    assert "stays in use until this finishes" in capsys.readouterr().out
    assert _files(setups.root) == before and cli.model_in_use(setups.root) == setups.root
    assert cli.server_argv(cli.model_in_use(setups.root), False, [], 48.0) == [str(setups.root), "--max-len", "131072"]


def test_a_first_setup_of_the_3_bit_that_stops_is_resumed_by_a_plain_one(setups):
    def stopped(dst):
        raise KeyboardInterrupt

    setups.during = stopped
    with pytest.raises(SystemExit):
        setups.run(48.0, "--bits", "3")
    setups.during = lambda dst: None
    setups.run(48.0)
    assert setups.ran == [(setups.three, 3)] * 2


@pytest.mark.parametrize(
    "memory, bits, takes",
    [(16.0, "3", "2"), (24.0, "3", "2"), (24.0, "4", "2"), (32.0, "4", "3"), (32.0, "2", "3"), (48.0, "2", "3 or 4")],
)
def test_bits_a_mac_does_not_take_change_nothing(setups, memory, bits, takes):
    with pytest.raises(SystemExit) as e:
        setups.run(memory, "--bits", bits)
    assert f"it takes {takes}. Nothing was changed" in e.value.code
    assert setups.ran == [] and not setups.root.exists()


def test_without_the_option_setup_records_no_choice(setups):
    """The folder a new setup makes, and one from an earlier version, are as they were."""
    setups.run(48.0)
    before = _files(setups.root)
    assert setups.ran == [(setups.root, 4)] and cli.IN_USE not in before
    setups.run(48.0)
    assert setups.ran == [(setups.root, 4)] and _files(setups.root) == before
    assert cli.model_in_use(setups.root) == setups.root


def test_a_3_bit_from_a_smaller_mac_is_used_where_it_is(setups):
    setups.mark(setups.root, 3)
    setups.run(48.0, "--bits", "3")
    assert setups.ran == [] and cli.model_in_use(setups.root) == setups.root
    setups.run(48.0, "--bits", "4")
    assert setups.ran == [(setups.four, 4)] and cli.model_in_use(setups.root) == setups.four
    assert cli.prepared_bits(setups.root) == 3


def test_the_3_bit_chosen_on_a_bigger_mac_is_used_on_a_32_gb_one_and_replaced_on_a_24_gb_one(setups):
    setups.mark(setups.root, 4)
    setups.mark(setups.three, 3)
    cli.choose_bits(setups.root, 3)
    setups.run(32.0)
    assert setups.ran == [] and cli.model_in_use(setups.root) == setups.three
    setups.run(24.0)
    assert setups.ran == [(setups.root, 2)] and cli.model_in_use(setups.root) == setups.root


def test_a_broken_choice_counts_as_none(tmp_path):
    for text in (b"", b"5", b"three", b"\xff"):
        (tmp_path / cli.IN_USE).write_bytes(text)
        assert cli.chosen_bits(tmp_path) is None and cli.model_in_use(tmp_path) == tmp_path


def test_setup_says_a_running_server_keeps_its_model(monkeypatch, setups, capsys):
    """The other model goes in its own folder, so the server's files are left alone."""
    setups.mark(setups.root, 4)
    monkeypatch.setattr(cli, "servers", lambda: [4242])
    setups.run(48.0, "--bits", "3")
    assert setups.ran == [(setups.three, 3)]
    assert "a running server keeps the model it started with" in capsys.readouterr().out


@pytest.mark.parametrize("serving, said", [(" (4-bit)", True), (" (3-bit)", False), ("", False)])
def test_claude_says_when_the_running_server_uses_the_other_model(
    monkeypatch, tmp_path, a_48gb_mac, signals, setups, capsys, serving, said
):
    _fake_session(monkeypatch, tmp_path, lambda argv, env: 0)
    setups.mark(setups.root, 4)
    setups.mark(setups.three, 3)
    cli.choose_bits(setups.root, 3)
    monkeypatch.setattr(cli, "server_header", lambda port: f"breakaway/{cli.__version__}{serving}")
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(setups.root), "claude"])
    err = capsys.readouterr().err
    assert e.value.code == 0 and ("uses the 4-bit model and the 3-bit is set up" in err) == said
    assert said or err == ""


def test_serve_and_claude_start_the_model_in_use(monkeypatch, tmp_path, a_48gb_mac, setups):
    from breakaway import server

    setups.mark(setups.root, 4)
    setups.mark(setups.three, 3)
    cli.choose_bits(setups.root, 3)
    started = []
    monkeypatch.setattr(server, "main", lambda argv, from_cli=False: started.append(argv[0]))
    cli.main(["--model-dir", str(setups.root), "serve"])

    def popen(argv, **kw):
        started.append(argv[3])
        raise OSError("not started")

    monkeypatch.setattr(cli, "STATE", tmp_path)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/true")
    monkeypatch.setattr(cli.signal, "signal", lambda *a: None)
    monkeypatch.setattr(cli, "probe", lambda port: None)
    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    with pytest.raises(OSError, match="not started"):
        cli.main(["--model-dir", str(setups.root), "claude"])
    assert started == [str(setups.three)] * 2


def test_a_server_names_its_models_bits():
    from breakaway.server import Server, ServerConfig

    for bits in (3, None):
        srv = _running(Server(("127.0.0.1", 0), ServerConfig(bits=bits)))
        try:
            port = srv.server_address[1]
            assert cli.probe(port) == "breakaway" and cli.running_server(port) == (cli.__version__, bits)
        finally:
            srv.shutdown()
            srv.server_close()


def test_doctor_names_the_model_in_use_and_the_running_servers(monkeypatch, setups, a_48gb_mac, capsys):
    import types

    setups.mark(setups.root, 4)
    setups.mark(setups.three, 3)
    cli.choose_bits(setups.root, 3)
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="Apple M5 Pro"))
    monkeypatch.setattr("breakaway.runtime.available_memory", lambda: 20 * 2**30)
    monkeypatch.setattr(cli, "server_header", lambda port: "breakaway/0.1.8 (4-bit)")
    cli.main(["--model-dir", str(setups.root), "doctor"])
    out = capsys.readouterr().out
    assert f"{setups.three} (ready)" in out and "plan         3-bit model, 128K tokens" in out
    assert "server       breakaway 0.1.8 on port 8080, 4-bit model" in out


@pytest.fixture
def moved_3_bit(monkeypatch, tmp_path):
    """A 32 GB Mac's 3-bit on a 48 GB one, with the real prepare; full() empties the disk's free space."""
    from types import SimpleNamespace

    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    from breakaway import prepare

    root, free = tmp_path / "qwen4", [1e12]
    _cached_copy(root)
    (root / "model-00001-of-00002.safetensors").write_text("3-bit weights")
    (root / prepare.PREPARED).write_text(" ".join(prepare.SOURCES[3]) + "\n")

    def snapshot_download(repo, revision=None, local_files_only=False, allow_patterns=None):
        if local_files_only:
            raise LocalEntryNotFoundError("not in the cache")
        kit.downloads.append(repo)
        kit.download()
        return str(tmp_path / "snapshot")

    kit = SimpleNamespace(root=root, downloads=[], download=lambda: None, full=lambda: free.__setitem__(0, 0))
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(prepare.shutil, "disk_usage", lambda path: SimpleNamespace(free=free[0]))
    monkeypatch.setattr(cli, "machine", lambda: ("Darwin", "arm64", 48.0))
    monkeypatch.setattr(cli, "servers", lambda: [])
    return kit


def _stays_on_the_3_bit(kit, capsys):
    """Plain setup stops for lack of space and leaves the 3-bit in use; --bits 3 then keeps it."""
    before = _files(kit.root)
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(kit.root), "setup"])
    said = e.value.code
    assert "needs about 70 GB free on this disk, 0 GB available" in said or "needs about 35 GB free" in said
    assert "is unchanged and still in use" in said and "`breakaway setup --bits 3`: it downloads nothing" in said
    assert "free the space and run `breakaway setup --bits 4`" in said
    assert _files(kit.root) == before and cli.chosen_bits(kit.root) is None
    assert cli.model_in_use(kit.root) == kit.root
    assert cli.server_argv(kit.root, False, [], 48.0)[0] == str(kit.root)
    downloads = list(kit.downloads)
    capsys.readouterr()
    for options in (["--bits", "3"], []):
        cli.main(["--model-dir", str(kit.root), "setup", *options])
        assert f"in use: the 3-bit model in {kit.root}" in capsys.readouterr().out
        assert kit.downloads == downloads and cli.model_in_use(kit.root) == kit.root
    assert before.items() <= _files(kit.root).items()
    return said


def test_no_room_for_the_4_bit_leaves_a_moved_3_bit_in_use(moved_3_bit, capsys):
    moved_3_bit.full()
    assert "filled up" not in _stays_on_the_3_bit(moved_3_bit, capsys)
    assert moved_3_bit.downloads == []


@pytest.mark.parametrize(
    "error",
    [
        OSError(28, "No space left on device"),
        RuntimeError("Data processing error: No space left on device (os error 28)"),
        RuntimeError("[write] Unable to write 5000 bytes to file."),
    ],
)
@pytest.mark.parametrize("during", ["download", "writing"])
def test_a_disk_that_fills_up_partway_leaves_a_moved_3_bit_in_use(monkeypatch, moved_3_bit, capsys, during, error):
    from breakaway import prepare

    def fills_up(src=None, dst=None):
        if dst:
            (dst / "model-00001-of-00007.safetensors").write_text("part")
        moved_3_bit.full()
        raise error

    if during == "download":
        moved_3_bit.download = fills_up
    monkeypatch.setattr(prepare, "prepare_from", fills_up)
    assert "the disk filled up: setup needs" in _stays_on_the_3_bit(moved_3_bit, capsys)
    assert len(moved_3_bit.downloads) == 1


def test_the_3_bit_stays_in_use_when_the_disk_is_too_full_to_save_the_choice(monkeypatch, moved_3_bit, capsys):
    def full(root, bits):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "choose_bits", full)
    cli.main(["--model-dir", str(moved_3_bit.root), "setup", "--bits", "3"])
    out = capsys.readouterr().out
    assert "too full to save the choice" in out and f"in use: the 3-bit model in {moved_3_bit.root}" in out


@pytest.mark.parametrize("error", ["shapes don't match", "[write] Unable to write 5000 bytes to file."])
def test_an_error_while_writing_with_room_on_the_disk_is_shown_as_it_is(monkeypatch, moved_3_bit, error):
    from breakaway import prepare

    def broken(src, dst):
        raise RuntimeError(error)

    monkeypatch.setattr(prepare, "prepare_from", broken)
    with pytest.raises(RuntimeError, match=re.escape(error)):
        cli.main(["--model-dir", str(moved_3_bit.root), "setup"])
