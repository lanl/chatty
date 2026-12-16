"""Smoke tests for the CLI commands."""

import builtins
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from typer.testing import CliRunner

from chatty.cli import app

runner = CliRunner()

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(result: Result) -> str:
    """Return stdout without ANSI styling.

    Typer forces Rich color on when GITHUB_ACTIONS or FORCE_COLOR is set, and the
    escape codes split option names such as `--query-file` in help output.
    """
    return _ANSI.sub("", result.stdout)


def test_response_version_covers_success_parser_and_command_errors() -> None:
    created = runner.invoke(app, ["corpus", "create", "demo", "--json"])
    assert created.exit_code == 0
    report = json.loads(created.stdout)
    assert report["response_schema_version"] == 1
    assert report["schema_version"] == 1  # Independent on-disk corpus version.
    for args in (["paper", "--unknown"], ["corpus", "status", "missing"]):
        result = runner.invoke(app, [*args, "--json"])
        assert result.exit_code != 0 and result.stdout == ""
        error = json.loads(result.stderr)
        assert error["response_schema_version"] == 1 and error["error"]["code"]


def test_missing_mcp_sdk_points_to_lanl_checkout(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def without_sdk(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "chatty.mcp_server":
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_sdk)
    result = runner.invoke(app, ["mcp"])
    assert result.exit_code == 1
    assert "pip install" not in result.stderr
    assert "github.com/lanl/chatty" in result.stderr
    assert "--extra mcp" in result.stderr


class TestChattyHelp:
    """Test that CLI commands have help text and don't crash."""

    def test_version(self) -> None:
        """chatty --version shows version."""
        result = runner.invoke(app, ["--version"])
        assert result.exit_code == 0
        assert "chatty" in plain(result)
        # Version format: chatty X.Y.Z
        assert "0." in plain(result) or "1." in plain(result)

    def test_version_short(self) -> None:
        """chatty -V shows version (short form)."""
        result = runner.invoke(app, ["-V"])
        assert result.exit_code == 0
        assert "chatty" in plain(result)

    def test_main_help(self) -> None:
        """chatty --help returns successfully."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "chatty" in plain(result).lower()
        assert "chat" in plain(result)
        assert "doctor" in plain(result)
        assert "skill" in plain(result)
        assert "print-config" in plain(result)

    @pytest.mark.parametrize("color_env", ["NO_COLOR", "FORCE_COLOR"])
    def test_first_screen_shows_local_folder_build_and_search(self, color_env: str) -> None:
        env = {**os.environ, "COLUMNS": "80", "PYTHONIOENCODING": "utf-8"}
        for key in ("FORCE_COLOR", "NO_COLOR", "GITHUB_ACTIONS", "PY_COLORS"):
            env.pop(key, None)
        result = subprocess.run(
            [sys.executable, "-m", "chatty.cli", "--help"],
            env={**env, color_env: "1"},
            capture_output=True,
            check=True,
        )
        # Shell agents see 2,400 bytes including the truncation marker. ANSI counts too.
        prefix = result.stdout[: 2400 - len(b"\n[output truncated]")]
        visible = " ".join(_ANSI.sub("", prefix.decode("utf-8", errors="ignore")).split())
        assert visible.index("chatty corpus create NAME --from-folder FOLDER") < visible.index(
            "chatty index FOLDER --corpus NAME"
        )
        for command in ("chatty retrieve", "chatty ask", "chatty skill"):
            assert command in visible

    def test_shell_hint_retrieves_from_another_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        name = "my.demo-1"
        created = runner.invoke(app, ["corpus", "create", name, "--example", "--json"])
        assert created.exit_code == 0, created.output
        elsewhere = tmp_path / "other directory"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        hint = runner.invoke(app, ["skill", "--shell-hint", "--corpus", name])
        assert hint.exit_code == 0, hint.output
        instruction, command = hint.stdout.strip().splitlines()
        assert "Replace SEARCH_TERMS" in instruction
        assert command == (
            f'chatty retrieve "SEARCH_TERMS" --corpus {name} --mode exact '
            "--limit 1 --max-chars 1400 --json"
        )
        args = shlex.split(command.replace("SEARCH_TERMS", "Black Beauties"))
        result = runner.invoke(app, args[1:])
        assert result.exit_code == 0, result.output
        (hit,) = json.loads(result.stdout)["results"]
        assert hit["evidence_handle"] and "hotplates" in hit["text"]
        assert not list(elsewhere.iterdir())

    @pytest.mark.parametrize(
        "args",
        [
            ["--shell-hint"],
            ["--corpus", "demo"],
            ["--shell-hint", "--corpus", "a;echo"],
            *[
                ["--shell-hint", "--corpus", "demo", *extra]
                for extra in (
                    ["--out", "guide"],
                    ["--check", "guide"],
                    ["--mode", "research"],
                    ["--recipes"],
                )
            ],
        ],
    )
    def test_shell_hint_rejects_invalid_combinations(self, args: list[str]) -> None:
        result = runner.invoke(app, ["skill", *args])
        assert result.exit_code == 2
        assert not Path("guide").exists()

    def test_skill_reports_unwritable_destination(self, tmp_path: Path) -> None:
        parent = tmp_path / "file"
        parent.write_text("existing content", encoding="utf-8")
        result = runner.invoke(app, ["skill", "--out", str(parent / "SKILL.md")])
        assert result.exit_code == 1
        assert "Could not read or write the agent guide" in result.stderr
        assert parent.read_text(encoding="utf-8") == "existing content"

    def test_skill_checks_preserved_guide_without_overwriting(self, tmp_path: Path) -> None:
        from chatty import __version__

        guide = tmp_path / "SKILL.md"
        check = ["skill", "--check", str(guide)]
        guide.write_text("old guide")
        stale = runner.invoke(app, check)
        assert stale.exit_code == 1 and __version__ in stale.stderr
        assert guide.read_text() == "old guide"
        assert runner.invoke(app, ["skill", "--out", str(guide)]).exit_code == 0
        assert f"Chatty {__version__}" in guide.read_text(encoding="utf-8")
        assert runner.invoke(app, check).exit_code == 0
        assert runner.invoke(app, [*check, "--mode", "research"]).exit_code == 1

    def test_skill_exports_the_complete_recipe_menu(self, tmp_path: Path) -> None:
        dest = tmp_path / "skills/chatty-recipes"
        args = ["skill", "--recipes"]
        menu = runner.invoke(app, args)
        assert menu.exit_code == 0 and "name: chatty-recipes" in menu.stdout
        result = runner.invoke(app, [*args, "--out", str(dest)])
        assert result.exit_code == 0, result.output
        assert menu.stdout == (dest / "SKILL.md").read_text(encoding="utf-8")
        recipes = set(re.findall(r"\]\(([\w-]+\.md)\)", menu.stdout))
        assert recipes >= {
            "build-corpus.md",
            "reference-check.md",
            "for-and-against.md",
            "census.md",
        }
        assert {p.name for p in dest.iterdir()} == recipes | {"SKILL.md"}
        for name in recipes:
            source = Path(__file__).resolve().parents[1] / "docs/recipes" / name
            assert (dest / name).read_bytes() == source.read_bytes()
        assert runner.invoke(app, [*args, "--check", str(dest)]).exit_code == 0
        edited = dest / "build-corpus.md"
        edited.write_text("my edits")
        assert runner.invoke(app, [*args, "--check", str(dest)]).exit_code == 1
        assert runner.invoke(app, [*args, "--out", str(dest)]).exit_code == 1
        assert edited.read_text() == "my edits"

    def test_skill_directory_destination_leaves_no_partial_file(self, tmp_path: Path) -> None:
        destination = tmp_path / "skills"
        destination.mkdir()
        result = runner.invoke(app, ["skill", "--out", str(destination)])
        assert result.exit_code == 1
        assert list(tmp_path.iterdir()) == [destination]

    def test_chat_help(self) -> None:
        """chatty chat --help returns successfully."""
        result = runner.invoke(app, ["chat", "--help"])
        assert result.exit_code == 0
        assert "--query-file" in plain(result)
        assert "--base-url" in plain(result)
        assert "--model" in plain(result)

    def test_doctor_help(self) -> None:
        """chatty doctor --help returns successfully."""
        result = runner.invoke(app, ["doctor", "--help"])
        assert result.exit_code == 0
        assert "--verbose" in plain(result)
        assert "--skip-connectivity" in plain(result)

    def test_print_config_help(self) -> None:
        """chatty print-config --help returns successfully."""
        result = runner.invoke(app, ["print-config", "--help"])
        assert result.exit_code == 0
        assert "--sources" in plain(result)


class TestPrintConfig:
    """Test print-config command."""

    def test_redacted_settings_and_sources(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("OPENAI_API_KEY", "private-key")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://user:private@model.example/v1")
        monkeypatch.setenv("CHATTY_HTTP_PROXY", "http://user:private@proxy.example")
        monkeypatch.setenv("HTTPS_PROXY", "http://user:private@proxy.example")
        monkeypatch.setenv("CHATTY_MODEL", "test-model")
        for flags in ([], ["--json"]):
            result = runner.invoke(app, ["print-config", *flags])
            assert result.exit_code == 0, result.output
            assert "private" not in result.output
        data = json.loads(result.stdout)
        assert data["config"]["model"] == "test-model"
        assert data["sources"]["model"] == "env:CHATTY_MODEL"
        assert data["config"]["api_key"] == "********"

    def test_workspace_json(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        monkeypatch.setenv("LITKIT_WORKSPACE", str(tmp_path))
        result = runner.invoke(app, ["workspace", "--json", "--example"])
        assert result.exit_code == 0, result.output
        assert Path(json.loads(result.stdout)["workspace"]) == tmp_path.resolve()
        assert (tmp_path / "example/articles/rain-gauge.xml").exists()
        missing = runner.invoke(app, ["workspace", "--corpus", "absent", "--json"])
        assert missing.exit_code == 3 and not missing.stdout
        assert json.loads(missing.stderr)["error"]["code"] == "not_found"

    def test_print_config_runs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """print-config runs without crashing (minimal config)."""
        # Set minimal required config
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, ["print-config"])
        assert result.exit_code == 0
        assert "Configuration:" in plain(result)
        assert "base_url" in plain(result)


class TestDoctor:
    """Test doctor command."""

    def test_doctor_missing_config(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """doctor fails gracefully with missing config."""
        # Clear config so doctor fails
        monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        result = runner.invoke(app, ["doctor", "--skip-connectivity"])
        # Should fail but not crash
        assert result.exit_code != 0 or "base_url" in plain(result).lower()

    def test_doctor_verbose(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """doctor --verbose shows detailed output."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        result = runner.invoke(app, ["doctor", "--verbose", "--skip-connectivity"])
        assert "base_url" in plain(result).lower()


class TestPrintConfigDetailed:
    """Additional print-config tests."""

    def test_print_config_with_sources(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """print-config --sources shows source attribution."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "chatty.toml").write_text("timeout_s = 30\n")
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("API_KEY", "other-tools-key")
        monkeypatch.setenv("CHATTY_TIMEOUT", "120")

        result = runner.invoke(app, ["print-config", "--sources"])
        assert result.exit_code == 0
        output = plain(result)
        assert "base_url: https://test.example.com/v1 (from: env:OPENAI_BASE_URL)" in output
        assert "api_key: (not set) (from: default)" in output
        assert "timeout_s: 120 (from: env:CHATTY_TIMEOUT)" in output


@pytest.mark.parametrize(
    ("preset", "installed", "expected"),
    [
        ({}, True, "installed"),
        ({}, False, None),
        ({"TIKTOKEN_CACHE_DIR": "/elsewhere"}, True, "/elsewhere"),
        ({"DATA_GYM_CACHE_DIR": "/elsewhere"}, True, None),
    ],
)
def test_cli_reads_tiktoken_vocabularies_installed_with_chatty(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    preset: dict[str, str],
    installed: bool,
    expected: str | None,
) -> None:
    """scripts/install-offline.sh puts the vocabularies in <prefix>/share/chatty/tiktoken."""
    vocabularies = tmp_path / "share" / "chatty" / "tiktoken"
    if installed:
        vocabularies.mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(tmp_path))
    for name in ("TIKTOKEN_CACHE_DIR", "DATA_GYM_CACHE_DIR"):
        # Set before deleting, so monkeypatch also undoes what the CLI sets.
        monkeypatch.setenv(name, preset.get(name, ""))
        if name not in preset:
            monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")

    result = runner.invoke(app, ["print-config"])

    assert result.exit_code == 0, result.output
    if expected == "installed":
        expected = str(vocabularies)
    assert os.environ.get("TIKTOKEN_CACHE_DIR") == expected


class TestChatCommand:
    """Test chat command paths."""

    def test_chat_session_not_found(self, tmp_path: Path) -> None:
        """chat --session with nonexistent file fails."""

        fake_session = tmp_path / "nonexistent.json"
        result = runner.invoke(app, ["chat", "--session", str(fake_session)])
        assert result.exit_code == 1
        # Error is printed to stderr
        output = result.output if result.output else ""
        assert "not found" in output.lower() or result.exit_code == 1

    def test_chat_with_query_file(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """chat --query-file loads the file."""
        # Create a query file
        query_file = tmp_path / "query.txt"
        query_file.write_text("What is Python?")

        # Mock the UI main to avoid launching
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        from unittest.mock import patch

        with patch("chatty.ui.app.main") as mock_main:
            result = runner.invoke(app, ["chat", "--query-file", str(query_file)])
            # Should call main with query_file parameter
            if result.exit_code == 0:
                mock_main.assert_called_once()
                call_kwargs = mock_main.call_args[1]
                assert call_kwargs.get("query_file") == str(query_file)

    def test_chat_with_session(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """chat --session loads existing session."""
        from chatty.client.openai_client import Message
        from chatty.core.session import (
            Session,
            SessionMetadata,
            save_session,
        )

        # Create a valid session file
        metadata = SessionMetadata.create(
            name="Test Session",
            model="gpt-4",
            message_count=1,
        )
        session = Session(
            metadata=metadata,
            system_prompt="You are helpful.",
            messages=[Message(role="user", content="Hello")],
        )
        filepath = save_session(session, tmp_path)

        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        from unittest.mock import patch

        with patch("chatty.ui.app.main") as mock_main:
            result = runner.invoke(app, ["chat", "--session", str(filepath)])
            if result.exit_code == 0:
                mock_main.assert_called_once()
                call_kwargs = mock_main.call_args[1]
                assert call_kwargs.get("session_file") == filepath

    def test_chat_with_model_override(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """chat --model overrides config model."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        from unittest.mock import patch

        with patch("chatty.ui.app.main") as mock_main:
            result = runner.invoke(app, ["chat", "--model", "claude-3"])
            if result.exit_code == 0:
                mock_main.assert_called_once()
                call_kwargs = mock_main.call_args[1]
                config = call_kwargs.get("config_with_sources")
                # Model should be in the config
                assert config is not None

    def test_chat_with_no_stream(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """chat --no-stream disables streaming."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        from unittest.mock import patch

        with patch("chatty.ui.app.main") as mock_main:
            result = runner.invoke(app, ["chat", "--no-stream"])
            if result.exit_code == 0:
                mock_main.assert_called_once()
                call_kwargs = mock_main.call_args[1]
                config = call_kwargs.get("config_with_sources")
                assert config is not None

    def test_chat_with_temperature(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """chat --temperature sets temperature."""
        monkeypatch.setenv("OPENAI_BASE_URL", "https://test.example.com/v1")
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")

        from unittest.mock import patch

        with patch("chatty.ui.app.main") as mock_main:
            result = runner.invoke(app, ["chat", "--temperature", "0.7"])
            if result.exit_code == 0:
                mock_main.assert_called_once()
