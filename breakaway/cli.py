"""The breakaway command: setup, serve, claude and doctor."""

import argparse
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from breakaway import __version__

MODEL_DIR = Path(os.environ.get("BREAKAWAY_MODEL_DIR", Path.home() / ".breakaway" / "qwen4"))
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


def is_up(port: int) -> bool:
    try:
        urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/", method="HEAD"), timeout=2)
        return True
    except (urllib.error.URLError, OSError):
        return False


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
    server = None
    if not is_up(args.port):
        log = args.model_dir.parent / "server.log"
        argv = server_argv(args.model_dir, not args.no_mtp, ["--port", str(args.port)])
        print(f"starting the server (output in {log})", flush=True)
        # Its own session, so a Ctrl-C meant for Claude Code doesn't stop it.
        server = subprocess.Popen([sys.executable, "-m", "breakaway.server", *argv],
                                  stdout=open(log, "a"), stderr=subprocess.STDOUT, start_new_session=True)
        while not is_up(args.port):
            if server.poll() is not None:
                sys.exit(f"the server stopped, see {log}")
            time.sleep(1)
    signal.signal(signal.SIGINT, lambda *_: None)
    try:
        code = subprocess.call(["claude", *rest], env=claude_env(args.port))
    finally:
        if server:
            server.terminate()
            server.wait()
    sys.exit(code)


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
    s = sub.add_parser("serve", add_help=False,
                       help="run the server (--no-mtp: without speculative decoding; --help lists the server's options)")
    s.add_argument("--no-mtp", action="store_true")
    s = sub.add_parser("claude", help="start the server if it isn't running, then Claude Code; "
                                      "options it doesn't know go to claude")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--no-mtp", action="store_true", help="run without speculative decoding")
    sub.add_parser("doctor", help="print what a bug report needs")
    args, rest = p.parse_known_args(argv)
    if rest and args.command not in ("serve", "claude"):
        p.error(f"unrecognized arguments: {' '.join(rest)}")
    {"setup": lambda: setup(args), "serve": lambda: serve(args, rest), "claude": lambda: claude(args, rest),
     "doctor": lambda: doctor(args)}[args.command]()


if __name__ == "__main__":
    main()
