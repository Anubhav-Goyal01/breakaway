"""The breakaway command: setup, serve, claude, stop and doctor."""

import argparse
import fcntl
import functools
import http.client
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
from contextlib import contextmanager, suppress
from pathlib import Path

from breakaway import __version__

STATE = Path.home() / ".breakaway"
MODEL_DIR = Path(os.environ.get("BREAKAWAY_MODEL_DIR", STATE / "qwen4"))
REPO = "Anubhav-Goyal01/breakaway"
ISSUES = f"https://github.com/{REPO}/issues/new"
DISCUSSIONS = f"https://github.com/{REPO}/discussions"
# Small Macs: one conversation at a time, the n-gram tables read from the file, two prompt snapshots, a draft lm_head
# of only the likeliest tokens (75 MB; whole, it would take 290 MB more) and few freed buffers kept.
SMALL = (
    *("--slots", "1", "--tables", "file", "--snapshots", "2"),
    *("--draft-lm-head-bits", "4", "--draft-lm-head-rows", "short", "--cache-limit-gb", "0.1"),
)
# By Mac size (GB as macOS counts it): the model's bits, its context length and the server's other options.
PLANS = (
    (48, 4, 131072, ()),
    (36, 4, 65536, ()),
    (32, 3, 65536, SMALL),
    # The 2-bit model thinks longer, so it gets a lower budget.
    (24, 2, 65536, (*SMALL, "--think-budget", "2048")),
    # The 2-bit model doesn't fit: each layer keeps 97 of its 256 routed experts in memory and reads the rest from
    # the file.
    (16, 2, 65536, (*SMALL, "--think-budget", "2048", "--expert-slots", "97")),
)
# Small Macs' windows by the GPU memory macOS lets MLX use: MLX's peak (GiB) on a prompt filling each window, by the
# model's bits, measured at 64K and less the cache rows at 48K, largest first. A window is used when that limit is a
# GiB above its peak; below every one, the smallest window.
WINDOW_PEAKS = {3: ((65536, 19.10), (49152, 18.71)), 2: ((65536, 15.37), (49152, 14.98))}
# The same for the plan that reads experts from the file, measured at 64K only.
EXPERT_SLOTS_PEAKS = ((65536, 9.49),)
SMALLEST_WINDOW = 49152
IN_USE = "breakaway-in-use"  # in the model folder: the bits of the model setup last chose, when that was a choice
CLAUDE_ENV = {
    "ANTHROPIC_MODEL": "qwen4",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16000",
    "CLAUDE_CODE_EFFORT_LEVEL": "low",
    "CLAUDE_CODE_SUBAGENT_EFFORT": "low",
    # The server takes every tool up front: tool search would only cost rejected requests.
    "ENABLE_TOOL_SEARCH": "false",
}
# Claude Code's provider switches: any of them set would send the session away from ANTHROPIC_BASE_URL.
PROVIDERS = ("BEDROCK", "VERTEX", "FOUNDRY", "MANTLE", "ANTHROPIC_AWS", "ANTHROPIC_GOOGLE_CLOUD")


def prepared_bits(model_dir: Path | None) -> int | None:
    """The bits of the model set up in model_dir; None when there is none, or it came from a folder of the user's."""
    from breakaway.prepare import PREPARED, SOURCES

    marker = model_dir / PREPARED if model_dir else None
    if not marker or not marker.is_file():
        return None
    source = (marker.read_text().split() or [SOURCES[4][0]])[0]  # marked before sources were recorded: the 4-bit
    return next((bits for bits, (repo, _) in SOURCES.items() if repo == source), None)


def chosen_bits(root: Path) -> int | None:
    """The bits setup recorded as in use in this model folder; None when it recorded none."""
    try:
        text = (root / IN_USE).read_text().strip()
    except (OSError, UnicodeDecodeError):
        return None
    return int(text) if text in ("2", "3", "4") else None


def choose_bits(root: Path, bits: int) -> None:
    """Record the bits of the model to use, in one step: a stop leaves the earlier choice."""
    root.mkdir(parents=True, exist_ok=True)
    part = root / f"{IN_USE}.part"
    part.write_text(f"{bits}\n")
    os.replace(part, root / IN_USE)


def model_folder(root: Path, bits: int) -> Path:
    """Where a Mac that can run the 4-bit keeps the model with these bits: root for the first of the 3-bit and 4-bit
    set up there (the 4-bit if neither is), a folder inside it for the other, so a switch replaces neither."""
    from breakaway.prepare import PREPARED

    own = root / f"qwen4-{bits}bit"
    if (own / PREPARED).is_file():
        return own
    held = prepared_bits(root)
    return own if held != bits and 3 in (bits, held) else root


def model_in_use(root: Path) -> Path:
    """The folder of the model serve, claude and doctor use."""
    bits = chosen_bits(root)
    return model_folder(root, bits) if bits else root


def model_name(folder: Path) -> str:
    bits = prepared_bits(folder)
    return f"the {bits}-bit model" if bits else "the model"


def weights_gb(folder: Path) -> float:
    return sum(file.stat().st_size for file in folder.glob("*.safetensors")) / 1e9


def config_bits(model_dir: Path) -> int | None:
    """The bits its config.json gives every layer of the model in model_dir (16 when it isn't quantized); None when
    that isn't known: no readable config, per-layer bits, or a quantization given by method alone."""
    try:
        config = json.loads((model_dir / "config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    quantization = config.get("quantization") or config.get("quantization_config")
    if quantization is None:
        return 16
    if not isinstance(quantization, dict) or any(isinstance(v, dict) for v in quantization.values()):
        return None
    bits = quantization.get("bits")
    return bits if isinstance(bits, int) and not isinstance(bits, bool) else None


def too_big(memory: float, model_dir: Path) -> bool:
    """Whether the model in model_dir has more bits than a Mac this small runs: setup's mark, else its config."""
    on_disk = prepared_bits(model_dir) or config_bits(model_dir) or 0
    return memory < PLANS[0][0] and on_disk > plan(memory)[0]


def plan(memory: float) -> tuple[int, int, tuple[str, ...]]:
    """The bits, context length and server options for a Mac with this much memory."""
    _, bits, context, options = next((p for p in PLANS if memory >= p[0]), PLANS[-1])
    if (peaks := window_peaks(bits, options)) and (limit := gpu_limit()):
        context = measured_window(peaks, limit) or SMALLEST_WINDOW
    return bits, context, options


def window_peaks(bits: int, options: tuple) -> tuple:
    """The plan's windows and their peaks; empty for a plan whose window doesn't follow the GPU memory allowed."""
    return EXPERT_SLOTS_PEAKS if "--expert-slots" in options else WINDOW_PEAKS.get(bits, ())


def measured_window(peaks: tuple, limit: int) -> int | None:
    """The largest window whose measured peak is a GiB under limit; None when none is."""
    return next((w for w, peak in peaks if limit >= (peak + 1) * 2**30), None)


@functools.cache
def gpu_limit() -> int | None:
    """The GPU memory macOS lets MLX use, in bytes; None where MLX doesn't report it."""
    try:
        import mlx.core as mx

        return mx.device_info().get("max_recommended_working_set_size") or None
    except (ImportError, RuntimeError):
        return None


def tested_env(memory: float) -> dict:
    context = plan(memory)[1]
    # Claude Code summarizes the conversation 13,000 tokens before the window less this reply limit: in a 64K
    # window, 16,000 tokens kept for the reply would start that near 36K.
    output = CLAUDE_ENV["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] if context > 65536 else "8000"
    return {**CLAUDE_ENV, "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": output}


def server_argv(model_dir: Path, mtp: bool, rest: list[str], memory: float) -> list[str]:
    """The server's arguments: this Mac's plan, except where rest sets an option itself."""
    if not (model_dir / "config.json").exists():
        sys.exit(f"no model in {home_relative(model_dir)}: run `breakaway setup` first")
    bits, context, options = plan(memory)
    if too_big(memory, model_dir):
        sys.exit("This model is too big for this Mac. Run `breakaway setup` to get the one for your Mac.")
    given = {arg.split("=")[0] for arg in rest if arg.startswith("--")}
    if (
        "--max-len" not in given
        and (peaks := window_peaks(bits, options))
        and (limit := gpu_limit())
        and not measured_window(peaks, limit)
    ):
        print(
            f"macOS lets the GPU use {limit / 2**30:.1f} GiB, less than any window was tested with: "
            f"serving {context // 1024}K tokens",
            file=sys.stderr,
        )
    if bits == 4 and prepared_bits(model_dir) == 3:
        # Chosen to leave memory free: with a smaller file, auto could find room for the tables and fill it again.
        options = (*options, "--tables", "file")
    defaults = ["--max-len", str(context), *options]
    plan_args = [a for flag, value in zip(defaults[::2], defaults[1::2]) if flag not in given for a in (flag, value)]
    head = ["--mtp", str(model_dir / "model-mtp.safetensors")] if mtp else []
    return [str(model_dir), *head, *plan_args, *rest]


def server_header(port: int) -> str | None:
    """The Server header of what answers on the port, "" if it sends none or fails; None for nothing there."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("HEAD", "/")
        return conn.getresponse().getheader("server", "")
    except ConnectionRefusedError:
        return None
    except (OSError, http.client.HTTPException):
        return ""
    finally:
        conn.close()


def probe(port: int) -> str | None:
    """What answers on the port: "breakaway", "other", or None for nothing."""
    server = server_header(port)
    if server is None:
        return None
    return "breakaway" if server.startswith("breakaway/") else "other"


def running_server(port: int) -> tuple[str | None, int | None]:
    """The version of the breakaway server on the port and its model's bits, each None when not known."""
    product, _, model = (server_header(port) or "").partition(" ")
    name, _, version = product.partition("/")
    if name != "breakaway":
        return None, None
    bits = model.removeprefix("(").removesuffix("-bit)")
    return version, int(bits) if bits.isdecimal() else None


def warn_of_another_server(port: int, model_dir: Path) -> None:
    """Say so when the running server is another version, or uses another model than the one set up."""
    version, bits = running_server(port)
    set_up = prepared_bits(model_dir)
    if version is None:
        return
    if version != __version__:
        differs = f"is breakaway {version} and this is {__version__}"
    elif bits and set_up and bits != set_up:
        differs = f"uses the {bits}-bit model and the {set_up}-bit is set up"
    else:
        return
    print(
        f"the server on port {port} {differs}. To restart it, run "
        "`breakaway stop`, or press Ctrl-C where `breakaway serve` runs, then run `breakaway claude` again",
        file=sys.stderr,
    )


def in_use(port: int) -> str:
    return f"port {port} is in use by another program: pass --port"


@contextmanager
def locked():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "sessions.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            with suppress(OSError):  # the terminal may be gone, and the server still has to be stopped
                print("waiting: another breakaway command is starting or stopping the server", file=sys.stderr)
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def sessions(port: int) -> Path:
    path = STATE / "sessions" / str(port)
    path.mkdir(parents=True, exist_ok=True)
    return path


def leave(port: int) -> bool:
    """Drop this session; True when no other live session uses the port."""
    (sessions(port) / str(os.getpid())).unlink(missing_ok=True)
    others = False
    for entry in sessions(port).iterdir():
        if not entry.name.isdigit():
            continue
        if alive(int(entry.name)):
            others = True
        else:
            entry.unlink()
    return not others


def gone(pid: int) -> bool:
    """Whether the process has exited: reaped here if it is this process's child, and a zombie counts."""
    try:
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return True
    except ChildProcessError:
        pass
    return not alive(pid) or command(pid).startswith("Z")


def command(pid: int) -> str:
    """The process's state and command line, as ps prints them."""
    return subprocess.run(["ps", "-o", "stat=,command=", "-p", str(pid)], capture_output=True, text=True).stdout


def stop_server(port: int) -> bool:
    """Stop the server a `breakaway claude` started on the port; False if there is none."""
    pid_file = STATE / f"server-{port}.pid"
    try:
        pid = int(pid_file.read_text())
    except FileNotFoundError:
        return False
    except ValueError:
        pid_file.unlink()
        return False
    # The command line, not the port: the server may still be loading, and after a restart the pid may be reused.
    if gone(pid) or "breakaway.server" not in command(pid):
        pid_file.unlink()
        return False
    os.kill(pid, signal.SIGTERM)
    for _ in range(300):
        if gone(pid):
            pid_file.unlink()
            return True
        time.sleep(0.1)
    return False


def claude_env(port: int) -> dict:
    """Claude Code's environment: the tested settings, then the user's own, then this server."""
    env = {**tested_env(machine()[2]), **os.environ}
    env.pop("ANTHROPIC_API_KEY", None)
    env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"
    env["ANTHROPIC_AUTH_TOKEN"] = os.environ.get("BREAKAWAY_API_KEY", "local")
    return env


def own_settings(rest: list[str]) -> tuple[dict, list[str]]:
    """The --settings the user passed for claude, read, and the other arguments."""
    for i, arg in enumerate(rest):
        if arg == "--settings" and i + 1 < len(rest):
            value, others = rest[i + 1], rest[:i] + rest[i + 2 :]
        elif arg.startswith("--settings="):
            value, others = arg.split("=", 1)[1], rest[:i] + rest[i + 1 :]
        else:
            continue
        try:  # a file or a JSON string, as claude takes it
            got = json.loads(value if value.lstrip().startswith("{") else Path(value).expanduser().read_text())
        except (OSError, ValueError) as e:
            sys.exit(f"can't read the --settings for claude: {e}")
        if not isinstance(got, dict):
            sys.exit("can't read the --settings for claude: expected a JSON object")
        return got, others
    return {}, rest


def pinned_settings(port: int, own: dict | None = None) -> dict:
    """Claude Code's settings for this server: the tested defaults (the shell's value where it sets one),
    then the user's own --settings, then what has to reach this server."""
    own = own or {}
    # Settings files outrank the shell, so a user's "ANTHROPIC_MODEL": "opus" would otherwise win over these.
    defaults = {key: os.environ.get(key, value) for key, value in tested_env(machine()[2]).items()}
    env = {
        "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{port}",
        "ANTHROPIC_AUTH_TOKEN": os.environ.get("BREAKAWAY_API_KEY", "local"),
        "ANTHROPIC_API_KEY": "",
    }
    # Claude Code takes an empty value as unset for choosing the provider.
    pinned = {**env, **{f"CLAUDE_CODE_USE_{p}": "" for p in PROVIDERS}}
    return {**own, "env": {**defaults, **own.get("env", {}), **pinned}}


def servers() -> list[int]:
    """Running breakaway servers, started by `breakaway claude` or `breakaway serve`."""
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    found = (line.split(None, 1) for line in out.splitlines() if line.strip())
    return [
        int(pid)
        for pid, command in found
        if int(pid) != os.getpid() and ("breakaway.server" in command or "breakaway serve" in command)
    ]


def setup(args) -> None:
    from breakaway.prepare import PREPARED, SOURCES, STARTED, NoSpace, complete, disk_full, prepare

    root, memory = args.model_dir, machine()[2]
    planned = plan(memory)[0]
    choices = (3, 4) if planned == 4 else (planned,)
    if args.bits not in (None, *choices):
        takes = " or ".join(map(str, choices))
        sys.exit(f"--bits {args.bits} isn't for this Mac ({memory:.0f} GB): it takes {takes}. Nothing was changed.")
    before, chosen = model_in_use(root), chosen_bits(root)
    bits = args.bits or (chosen if chosen in choices else planned)
    folder = model_folder(root, bits)
    if planned != 4 and not (folder / PREPARED).is_file():
        folder = root  # smaller Macs keep one model
    on_disk = prepared_bits(folder)  # None from a folder of the user's own: theirs to keep
    kept = folder != before and (before / "config.json").exists()
    set_up = (folder / PREPARED).is_file() and on_disk in (None, bits) and complete(folder)
    if set_up and not args.force:
        print(f"already set up in {home_relative(folder)} (pass --force to prepare it again)")
    else:
        # A running server maps the weight files: rewriting them under it can crash it.
        if (folder / "config.json").exists() and servers():
            sys.exit(
                "a breakaway server is running: stop it first "
                "(`breakaway stop`, or Ctrl-C where `breakaway serve` runs)"
            )
        if on_disk not in (None, bits):
            print(f"the {bits}-bit model will replace {model_name(folder)} in {home_relative(folder)}")
        if kept:
            print(
                f"{model_name(before)} in {home_relative(before)} stays in use until this finishes. "
                f"If it stops, run `breakaway setup --bits {bits}` to go on"
            )
        elif folder != root:
            choose_bits(root, bits)  # no model to keep in use: a plain `breakaway setup` resumes this one
        try:
            prepare(folder, SOURCES[bits][0], delete_source=not args.keep_download)
        except KeyboardInterrupt:  # a re-run resumes the download, and an unfinished model is prepared again
            sys.exit(130)
        except NoSpace as e:
            if not kept:
                raise
            stay = prepared_bits(before)
            how = f" To stay on it, run `breakaway setup --bits {stay}`: it downloads nothing."
            if stay not in choices or not complete(before):
                how = ""
            sys.exit(
                f"{e.code}.\n{model_name(before)} in {home_relative(before)} is unchanged and still in use.{how}\n"
                f"To go on, free the space and run `breakaway setup --bits {bits}`. Deleting the .safetensors files "
                f"directly in {home_relative(before)} frees {weights_gb(before):.1f} GB, but leaves no model to run "
                "until setup finishes"
            )
    if chosen != bits and (args.bits or chosen or folder != root):
        try:
            choose_bits(root, bits)
        except OSError as e:
            if folder != before or not disk_full(e):
                raise
            print(f"the disk is too full to save the choice: free some space and run `breakaway setup --bits {bits}`")
    print(f"in use: {model_name(folder)} in {home_relative(folder)}")
    for other in (root, root / "qwen4-3bit", root / "qwen4-4bit"):
        size, done = weights_gb(other), (other / PREPARED).is_file()
        if other != folder and size and (done or (other / STARTED).is_file()):
            print(
                f"not in use: {model_name(other) if done else 'an unfinished model'} in {home_relative(other)} "
                f"({size:.1f} GB). "
                "To free that space, delete the .safetensors files directly in that folder"
            )
    if folder != before and servers():
        print(
            "a running server keeps the model it started with: to change it, stop it "
            "(`breakaway stop`, or Ctrl-C where `breakaway serve` runs) and start it again"
        )
    print("next: `breakaway claude`, or `breakaway serve` for the server alone")


def serve(args, rest: list[str]) -> None:
    from breakaway.server import main

    if "-h" in rest or "--help" in rest:  # works before setup, and lists only what a user passes
        main(["--help"], from_cli=True)
    main(server_argv(args.model_dir, not args.no_mtp, rest, machine()[2]), from_cli=True)


CLOSING = (signal.SIGHUP, signal.SIGTERM)


def ignore_closing() -> None:
    for sig in CLOSING:
        signal.signal(sig, signal.SIG_IGN)


def closed(signum, frame) -> None:
    ignore_closing()  # zsh sends a second SIGHUP, which would cut off stopping the server
    sys.exit(128 + signum)


def claude(args, rest: list[str]) -> None:
    if not shutil.which("claude"):
        sys.exit("claude not found: install Claude Code first (https://code.claude.com)")
    # claude takes one --settings: a user's own is merged into ours, not passed beside it.
    own, rest = own_settings(rest)
    # Closing the terminal or a kill still leaves the session, and stops the server if this was the last one.
    for sig in CLOSING:
        signal.signal(sig, closed)
    try:
        # Held until the server answers, so sessions started together start one server.
        with locked():
            running = probe(args.port)
            if running == "other":
                sys.exit(in_use(args.port))
            if running is None:
                start_server(args)
            else:
                warn_of_another_server(args.port, args.model_dir)
            (sessions(args.port) / str(os.getpid())).touch()
    except KeyboardInterrupt:
        sys.exit(130)
    # Passed with --settings, which outranks user and project settings; a file, so a key doesn't show in ps.
    settings = STATE / f"claude-settings-{os.getpid()}.json"
    try:
        signal.signal(signal.SIGINT, lambda *_: None)
        with os.fdopen(os.open(settings, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
            json.dump(pinned_settings(args.port, own), f)
        code = subprocess.call(["claude", "--settings", str(settings), *rest], env=claude_env(args.port))
    finally:
        ignore_closing()
        settings.unlink(missing_ok=True)
        with locked():
            if leave(args.port):
                stop_server(args.port)
    sys.exit(code)


def start_server(args) -> None:
    log = STATE / "server.log"
    argv = server_argv(args.model_dir, not args.no_mtp, ["--port", str(args.port)], machine()[2])
    print(f"starting the server (output in {home_relative(log)})", file=sys.stderr)
    seen = log.stat().st_size if log.exists() else 0
    # Its own session, so a Ctrl-C meant for Claude Code doesn't stop it.
    with open(log, "a") as out:
        server = subprocess.Popen(
            [sys.executable, "-m", "breakaway.server", *argv],
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_file = STATE / f"server-{args.port}.pid"
    pid_file.write_text(str(server.pid))
    try:
        while probe(args.port) != "breakaway":
            if server.poll() is not None:
                said = log.read_bytes()[seen:]
                sys.exit(in_use(args.port) if b"already in use" in said else f"the server stopped, see {log}")
            time.sleep(1)
    except BaseException:
        # Ctrl-C, a hangup or the server's own failure: nothing is left loading and no pid file is left behind.
        if server.poll() is None:
            server.terminate()
            server.wait()
        pid_file.unlink()
        raise


def stop(args) -> None:
    with locked():
        if stop_server(args.port):
            print(f"stopped the server on port {args.port}")
        elif (STATE / f"server-{args.port}.pid").exists():  # left only when it outlived the wait
            print(f"the server on port {args.port} didn't stop within 30 seconds: run `breakaway stop` again")
        elif probe(args.port) == "breakaway":
            print(f"the server on port {args.port} wasn't started by `breakaway claude`: stop it where it runs")
        else:
            print(f"no breakaway server on port {args.port}")


LOW_MEMORY = (
    "breakaway has been tested on 48 GB Macs. It may run slower on this one, "
    "and the first reply can take a minute or more to start."
)


# By path: /usr/sbin isn't on PATH for cron jobs, env -i and some tool runners.
SYSCTL = "/usr/sbin/sysctl"


def machine() -> tuple[str, str, float]:
    """The OS, the CPU architecture and the memory in GB as macOS counts it (GiB); 0 off macOS."""
    system, arch = platform.system(), platform.machine()
    memory = 0.0
    if system == "Darwin":
        memory = int(subprocess.run([SYSCTL, "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    return system, arch, memory


def machine_check(system: str, arch: str, memory: float) -> tuple[str | None, str | None]:
    """(why breakaway can't run on this machine, a warning), each None when there is nothing to say."""
    if system != "Darwin" or arch != "arm64":
        return (
            f"breakaway runs on Apple Silicon Macs only (this is {system} on {arch}). "
            "It uses Apple's MLX, which needs an M-series chip."
        ), None
    if memory < PLANS[-1][0]:
        return (
            f"This Mac has {memory:.0f} GB of memory. breakaway needs a Mac with at least 16 GB: "
            "the 2-bit model is 13.5 GB, and below 16 GB too little of it stays in memory."
        ), None
    return None, LOW_MEMORY if memory < 48 else None


def report(**facts) -> str:
    query = urllib.parse.urlencode({"template": "bug.yml", "version": __version__, **facts})
    return f"To report a problem, open {ISSUES}?{query}"


def home_relative(path) -> str:
    """The path with the home folder as ~, so a pasted report doesn't name the account."""
    path, home = str(path), str(Path.home())
    return "~" + path[len(home) :] if path == home or path.startswith(home + os.sep) else path


def doctor(args) -> None:
    import mlx.core as mx

    from breakaway.runtime import available_memory

    system, arch, memory = machine()
    if system == "Darwin":
        chip = subprocess.run([SYSCTL, "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
        mac = f"{chip.strip()}, {memory:.0f} GB, macOS {platform.mac_ver()[0]}"
    else:  # doctor must work on a refused machine too
        mac = f"{system} on {arch}"
    disk = shutil.disk_usage(args.model_dir if args.model_dir.exists() else Path.home()).free / 1e9
    files = ["config.json", "model.safetensors.index.json", "model-mtp.safetensors", "tokenizer.json"]
    missing = [f for f in files if not (args.model_dir / f).exists()]
    facts = {
        "breakaway": __version__,
        "Mac": mac,
        "MLX": mx.__version__,
        "Python": platform.python_version(),
        "model": f"{home_relative(args.model_dir)} ({'ready' if not missing else 'missing ' + ', '.join(missing)})",
        "free disk": f"{disk:.0f} GB",
        "Claude Code": home_relative(shutil.which("claude") or "not found"),
    }
    error, warning = machine_check(system, arch, memory)
    if not error:
        planned, context, _ = plan(memory)
        bits = prepared_bits(args.model_dir) or planned
        limit = gpu_limit()
        facts["free memory"] = f"{available_memory() / 2**30:.1f} GiB before swapping"
        facts["GPU memory"] = f"{limit / 2**30:.1f} GiB for MLX" if limit else "not reported"
        facts["plan"] = (
            "the model is too big for this Mac"
            if too_big(memory, args.model_dir)
            else f"{bits}-bit model, {context // 1024}K tokens"
        )
    version, serving = running_server(args.port)
    if version:
        model = f", {serving}-bit model" if serving else ""
        facts["server"] = f"breakaway {version} on port {args.port}{model}"
    for name, value in facts.items():
        print(f"{name:12} {value}")
    if error or warning:
        print(f"\n{error or warning}")
    print(f"\n{report(mac=facts['Mac'])}")
    print(
        "With the GitHub CLI signed in, Claude Code can file it for you: "
        f'gh issue create --repo {REPO} --title "<one line>" '
        '--body "<this output, the command you ran and what it printed>"'
    )


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="breakaway", description="Run Qwen4-35B-A3B on a Mac and use it from Claude Code.")
    p.add_argument("--version", action="version", version=f"breakaway {__version__}")
    p.add_argument(
        "--model-dir",
        type=Path,
        default=MODEL_DIR,
        help=f"where the model is kept (default {home_relative(MODEL_DIR)})",
    )
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("setup", help="download and prepare the model (52 to 70 GB free disk by Mac size while it runs)")
    s.add_argument("--keep-download", action="store_true", help="keep the downloaded files in the Hugging Face cache")
    s.add_argument("--force", action="store_true", help="prepare the model again even if it is set up")
    s.add_argument(
        "--bits",
        type=int,
        metavar="N",
        help="the model to use on a Mac with 36 GB or more: 4 (default) or 3, which takes less memory. Later runs "
        "keep the choice, and a model already set up stays on disk",
    )
    s = sub.add_parser(
        "serve",
        add_help=False,
        help="run the server (--no-mtp: without speculative decoding; --help lists the server's options)",
    )
    s.add_argument("--no-mtp", action="store_true")
    s = sub.add_parser(
        "claude", help="start the server if it isn't running, then Claude Code; options it doesn't know go to claude"
    )
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--no-mtp", action="store_true", help="run without speculative decoding")
    s = sub.add_parser("stop", help="stop a server that `breakaway claude` started")
    s.add_argument("--port", type=int, default=8080)
    s = sub.add_parser("doctor", help="print what a bug report needs")
    s.add_argument("--port", type=int, default=8080, help="where to look for a running server")
    args, rest = p.parse_known_args(argv)
    if rest and args.command not in ("serve", "claude"):
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    if args.command in ("setup", "serve", "claude"):
        error, warning = machine_check(*machine())
        if error:
            sys.exit(f"{error}\n\nTo ask a question, open {DISCUSSIONS}")
        if warning:
            print(warning, file=sys.stderr)
    if args.command in ("serve", "claude", "doctor"):
        args.model_dir = model_in_use(args.model_dir)
    {
        "setup": lambda: setup(args),
        "serve": lambda: serve(args, rest),
        "claude": lambda: claude(args, rest),
        "stop": lambda: stop(args),
        "doctor": lambda: doctor(args),
    }[args.command]()


if __name__ == "__main__":
    main()
