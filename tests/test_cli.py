import pytest

from breakaway import cli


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


def test_serving_without_a_prepared_model_says_to_run_setup(tmp_path):
    with pytest.raises(SystemExit) as e:
        cli.main(["--model-dir", str(tmp_path), "serve"])
    assert "breakaway setup" in str(e.value.code)


def test_only_serve_and_claude_pass_options_on():
    with pytest.raises(SystemExit) as e:
        cli.main(["setup", "--resume"])
    assert e.value.code == 2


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


def _running(srv):
    import threading

    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_another_program_on_the_port_is_not_taken_for_breakaway(monkeypatch, tmp_path):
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
