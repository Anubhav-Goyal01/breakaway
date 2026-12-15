import pytest

from breakaway import cli


def test_claude_gets_the_tested_settings_under_the_users_own(monkeypatch):
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "high")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-real")
    monkeypatch.delenv("BREAKAWAY_API_KEY", raising=False)
    env = cli.claude_env(8123)
    assert all(env[k] == "qwen4" for k in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL",
                                           "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL"))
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
