"""The breakaway command: setup, serve, claude, stop and doctor."""

import argparse
import fcntl
import http.client
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.parse
from contextlib import contextmanager
from pathlib import Path

from breakaway import __version__

STATE = Path.home() / ".breakaway"
MODEL_DIR = Path(os.environ.get("BREAKAWAY_MODEL_DIR", STATE / "qwen4"))
ISSUES = "https://github.com/Anubhav-Goyal01/breakaway/issues/new"
CONTEXT = 65536
CLAUDE_ENV = {
    "ANTHROPIC_MODEL": "qwen4",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "qwen4",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "qwen4",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "qwen4",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(CONTEXT),
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "16000",
    "CLAUDE_CODE_EFFORT_LEVEL": "low",
    "CLAUDE_CODE_SUBAGENT_EFFORT": "low",
}


def server_argv(model_dir: Path, mtp: bool, rest: list[str]) -> list[str]:
    if not (model_dir / "config.json").exists():
        sys.exit(f"no model in {model_dir}: run `breakaway setup` first")
    head = ["--mtp", str(model_dir / "model-mtp.safetensors")] if mtp else []
    return [str(model_dir), *head, *rest]


def probe(port: int) -> str | None:
    """What answers on the port: "breakaway", "other", or None for nothing."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("HEAD", "/")
        server = conn.getresponse().getheader("server", "")
    except ConnectionRefusedError:
        return None
    except (OSError, http.client.HTTPException):
        return "other"
    finally:
        conn.close()
    return "breakaway" if server.startswith("breakaway/") else "other"


def in_use(port: int) -> str:
    return f"port {port} is in use by another program: pass --port"


@contextmanager
def locked():
    STATE.mkdir(parents=True, exist_ok=True)
    with open(STATE / "sessions.lock", "w") as lock:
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
        if alive(int(entry.name)):
            others = True
        else:
            entry.unlink()
    return not others


def stop_server(port: int) -> bool:
    """Stop the server a `breakaway claude` started on the port; False if there is none."""
    pid_file = STATE / f"server-{port}.pid"
    if not pid_file.exists():
        return False
    pid = int(pid_file.read_text())
    if alive(pid) and probe(port) == "breakaway":
        os.kill(pid, signal.SIGTERM)
        for _ in range(300):
            if not alive(pid):
                break
            time.sleep(0.1)
    pid_file.unlink()
    return True


def claude_env(port: int) -> dict:
    """Claude Code's environment: the tested settings, then the user's own, then this server."""
    env = {**CLAUDE_ENV, **os.environ}
    env.pop("ANTHROPIC_API_KEY", None)
    env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{port}"
    env["ANTHROPIC_AUTH_TOKEN"] = os.environ.get("BREAKAWAY_API_KEY", "local")
    return env


def setup(args) -> None:
    from breakaway.prepare import prepare

    prepare(args.model_dir, delete_source=not args.keep_download)
    print("next: `breakaway claude`, or `breakaway serve` for the server alone")


def serve(args, rest: list[str]) -> None:
    from breakaway.server import main

    main(server_argv(args.model_dir, not args.no_mtp, rest))


def claude(args, rest: list[str]) -> None:
    if not shutil.which("claude"):
        sys.exit("claude not found: install Claude Code first (https://code.claude.com)")
    running = probe(args.port)
    if running == "other":
        sys.exit(in_use(args.port))
    with locked():
        (sessions(args.port) / str(os.getpid())).touch()
    try:
        if running is None:
            log = STATE / "server.log"
            argv = server_argv(args.model_dir, not args.no_mtp, ["--port", str(args.port)])
            print(f"starting the server (output in {log})", flush=True)
            # Its own session, so a Ctrl-C meant for Claude Code doesn't stop it.
            server = subprocess.Popen(
                [sys.executable, "-m", "breakaway.server", *argv],
                stdout=open(log, "a"),
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            (STATE / f"server-{args.port}.pid").write_text(str(server.pid))
            while probe(args.port) != "breakaway":
                if server.poll() is not None:
                    sys.exit(
                        in_use(args.port)
                        if "Address already in use" in log.read_text()
                        else f"the server stopped, see {log}"
                    )
                time.sleep(1)
        signal.signal(signal.SIGINT, lambda *_: None)
        code = subprocess.call(["claude", *rest], env=claude_env(args.port))
    finally:
        with locked():
            if leave(args.port):
                stop_server(args.port)
    sys.exit(code)


def stop(args) -> None:
    with locked():
        if stop_server(args.port):
            print(f"stopped the server on port {args.port}")
        elif probe(args.port) == "breakaway":
            print(f"the server on port {args.port} wasn't started by `breakaway claude`: stop it where it runs")
        else:
            print(f"no breakaway server on port {args.port}")


def doctor(args) -> None:
    import mlx.core as mx

    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    memory = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2**30
    disk = shutil.disk_usage(args.model_dir if args.model_dir.exists() else Path.home()).free / 1e9
    files = ["config.json", "model.safetensors.index.json", "model-mtp.safetensors", "tokenizer.json"]
    missing = [f for f in files if not (args.model_dir / f).exists()]
    facts = {
        "breakaway": __version__,
        "Mac": f"{chip}, {memory:.0f} GB, macOS {platform.mac_ver()[0]}",
        "MLX": mx.__version__,
        "Python": platform.python_version(),
        "model": f"{args.model_dir} ({'ready' if not missing else 'missing ' + ', '.join(missing)})",
        "free disk": f"{disk:.0f} GB",
        "Claude Code": shutil.which("claude") or "not found",
    }
    for name, value in facts.items():
        print(f"{name:12} {value}")
    if memory < 32:
        print("\nbreakaway needs at least 32 GB of memory for this model.")
    elif memory < 48:
        print("\nbreakaway has been tested on 48 GB. Your memory size is untested.")
    query = urllib.parse.urlencode({"template": "bug.yml", "version": __version__, "mac": facts["Mac"]})
    print(f"\nTo report a problem, open {ISSUES}?{query}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="breakaway", description="Run Qwen4-35B-A3B on a Mac and use it from Claude Code.")
    p.add_argument("--version", action="version", version=f"breakaway {__version__}")
    p.add_argument("--model-dir", type=Path, default=MODEL_DIR, help=f"where the model is kept (default {MODEL_DIR})")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("setup", help="download and prepare the model (about 70 GB free disk while it runs)")
    s.add_argument("--keep-download", action="store_true", help="keep the downloaded files in the Hugging Face cache")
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
    sub.add_parser("doctor", help="print what a bug report needs")
    args, rest = p.parse_known_args(argv)
    if rest and args.command not in ("serve", "claude"):
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    {
        "setup": lambda: setup(args),
        "serve": lambda: serve(args, rest),
        "claude": lambda: claude(args, rest),
        "stop": lambda: stop(args),
        "doctor": lambda: doctor(args),
    }[args.command]()


if __name__ == "__main__":
    main()
