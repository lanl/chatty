"""Tests for diagnostics/doctor command."""

import json
import os
from pathlib import Path

import httpx
import pytest
import respx
from pydantic import SecretStr
from typer.testing import CliRunner

from chatty.cli import app
from chatty.config import Config, ConfigWithSources
from chatty.diagnostics import (
    EXIT_API_INCOMPATIBLE,
    EXIT_AUTH_FAILURE,
    EXIT_MISSING_CONFIG,
    EXIT_NETWORK_FAILURE,
    EXIT_OK,
    DiagnosticResult,
    check_config,
    check_connectivity,
    format_doctor_result,
    run_doctor,
)


@pytest.fixture
def valid_config() -> ConfigWithSources:
    """Create a valid config for testing."""
    config = Config(
        base_url="https://api.test.com/v1",
        api_key=SecretStr("test-key"),
        model="gpt-4",
    )
    sources = {
        "base_url": "env:OPENAI_BASE_URL",
        "api_key": "env:OPENAI_API_KEY",
        "model": "default",
        "stream": "default",
        "verify_tls": "default",
        "ca_bundle": "default",
    }
    return ConfigWithSources(config=config, sources=sources)


@pytest.fixture
def missing_url_config() -> ConfigWithSources:
    """Config missing base_url."""
    config = Config(
        base_url="",
        api_key=SecretStr("test-key"),
    )
    sources = {"base_url": "default", "api_key": "env:OPENAI_API_KEY"}
    return ConfigWithSources(config=config, sources=sources)


@pytest.fixture
def missing_key_config() -> ConfigWithSources:
    """Config missing api_key."""
    config = Config(
        base_url="https://api.test.com/v1",
        api_key=None,
    )
    sources = {"base_url": "env:OPENAI_BASE_URL", "api_key": "default"}
    return ConfigWithSources(config=config, sources=sources)


def test_check_config_valid(valid_config: ConfigWithSources) -> None:
    """Test config check with valid config."""
    results = check_config(valid_config)

    base_url_check = next(r for r in results if "base_url" in r.message)
    assert base_url_check.passed is True

    api_key_check = next(r for r in results if "api_key" in r.message)
    assert api_key_check.passed is True


def test_check_config_missing_base_url(missing_url_config: ConfigWithSources) -> None:
    """Test config check with missing base_url."""
    results = check_config(missing_url_config)

    base_url_check = next(r for r in results if "base_url" in r.message)
    assert base_url_check.passed is False
    assert "Set OPENAI_BASE_URL" in (base_url_check.detail or "")


def test_check_config_missing_api_key(missing_key_config: ConfigWithSources) -> None:
    """Test config check with missing api_key."""
    results = check_config(missing_key_config)

    api_key_check = next(r for r in results if "api_key" in r.message)
    assert api_key_check.passed is False


def test_check_config_api_key_file(tmp_path: Path) -> None:
    """Test config check with api_key_file."""
    key_file = tmp_path / "api-key"
    key_file.write_text("secret-key")
    key_file.chmod(0o600)

    config = Config(base_url="https://api.test.com/v1", api_key_file=key_file)
    config_with_sources = ConfigWithSources(config=config, sources={"api_key_file": "config.toml"})

    results = check_config(config_with_sources)
    api_key_check = next(r for r in results if "api_key" in r.message)
    assert api_key_check.passed is True
    assert "api_key_file" in (api_key_check.detail or "")


@pytest.mark.skipif(os.name == "nt", reason="Windows has no POSIX file modes")
def test_check_config_api_key_file_bad_permissions(tmp_path: Path) -> None:
    """Test config check with insecure api_key_file."""
    key_file = tmp_path / "api-key"
    key_file.write_text("secret-key")
    key_file.chmod(0o644)  # Insecure

    config = Config(base_url="https://api.test.com/v1", api_key_file=key_file)
    config_with_sources = ConfigWithSources(config=config, sources={})

    results = check_config(config_with_sources)
    api_key_check = next(r for r in results if "api_key_file" in r.message)
    assert api_key_check.passed is False
    assert "Insecure permissions" in (api_key_check.detail or "")


def test_check_config_api_key_file_mode_not_checked_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Windows, where stat() reports 0o666 whatever chmod set, the mode is not checked."""
    key_file = tmp_path / "api-key"
    key_file.write_text("secret-key")
    key_file.chmod(0o644)
    monkeypatch.setattr("chatty.diagnostics.CHECK_KEY_FILE_MODE", False)

    config = Config(base_url="https://api.test.com/v1", api_key_file=key_file)
    results = check_config(ConfigWithSources(config=config, sources={}))
    api_key_check = next(r for r in results if "api_key" in r.message)
    assert api_key_check.passed is True


def test_check_config_api_key_file_not_found() -> None:
    """Test config check with missing api_key_file."""
    config = Config(base_url="https://api.test.com/v1", api_key_file=Path("/nonexistent/key"))
    config_with_sources = ConfigWithSources(config=config, sources={})

    results = check_config(config_with_sources)
    api_key_check = next(r for r in results if "api_key_file" in r.message)
    assert api_key_check.passed is False
    assert "File not found" in (api_key_check.detail or "")


def test_check_config_api_key_file_tilde_expansion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test config check expands ~ in api_key_file path."""
    # Create a key file in a fake home directory
    fake_home = tmp_path / "home" / "user"
    fake_home.mkdir(parents=True)
    key_file = fake_home / ".api_key"
    key_file.write_text("secret-key")
    key_file.chmod(0o600)

    # Mock expanduser to return our fake home
    monkeypatch.setattr(
        Path,
        "expanduser",
        lambda self: fake_home.joinpath(*self.parts[1:]) if self.parts[:1] == ("~",) else self,
    )

    config = Config(base_url="https://api.test.com/v1", api_key_file=Path("~/.api_key"))
    config_with_sources = ConfigWithSources(config=config, sources={})

    results = check_config(config_with_sources)
    api_key_check = next(r for r in results if "api_key" in r.message)
    assert api_key_check.passed is True
    assert "api_key_file" in (api_key_check.detail or "")


def test_check_config_ca_bundle_exists(tmp_path: Path) -> None:
    """Test config check with existing CA bundle."""
    ca_file = tmp_path / "ca.pem"
    ca_file.write_text("CERTIFICATE")

    config = Config(
        base_url="https://api.test.com/v1",
        api_key=SecretStr("key"),
        ca_bundle=str(ca_file),
    )
    config_with_sources = ConfigWithSources(config=config, sources={"ca_bundle": "config.toml"})

    results = check_config(config_with_sources)
    ca_check = next(r for r in results if "ca_bundle" in r.message)
    assert ca_check.passed is True


def test_check_config_ca_bundle_not_found() -> None:
    """Test config check with missing CA bundle."""
    config = Config(
        base_url="https://api.test.com/v1",
        api_key=SecretStr("key"),
        ca_bundle="/nonexistent/ca.pem",
    )
    config_with_sources = ConfigWithSources(config=config, sources={})

    results = check_config(config_with_sources)
    ca_check = next(r for r in results if "ca_bundle" in r.message)
    assert ca_check.passed is False
    assert "File not found" in (ca_check.detail or "")


@respx.mock
def test_check_connectivity_success(valid_config: ConfigWithSources) -> None:
    """Test connectivity check success."""
    respx.get("https://api.test.com/v1/models").respond(
        200,
        json={
            "data": [
                {"id": "other", "context_length": 128000},
                {"id": "gpt-4", "max_model_len": 32768},
            ]
        },
    )
    respx.post("https://api.test.com/v1/chat/completions").respond(
        200, json={"choices": [{"message": {"content": "ok"}}]}
    )

    results = check_connectivity(valid_config)

    assert any("TLS handshake successful" in r.message for r in results)
    assert any("Authentication valid" in r.message for r in results)
    assert any("supports /chat/completions" in r.message for r in results)
    # context_window check should pass when auto-detection works
    assert any(r.message == "context_window: auto → 32,768 tokens" for r in results)


@respx.mock
def test_check_connectivity_auth_failure(valid_config: ConfigWithSources) -> None:
    """Test connectivity check with auth failure."""
    respx.get("https://api.test.com/v1/models").respond(200, json={"data": []})
    respx.post("https://api.test.com/v1/chat/completions").respond(
        401, json={"error": {"message": "Invalid API key"}}
    )

    results = check_connectivity(valid_config)

    assert any("Authentication failed" in r.message for r in results)


@respx.mock
def test_check_connectivity_404(valid_config: ConfigWithSources) -> None:
    """Test connectivity check with 404."""
    respx.get("https://api.test.com/v1/models").respond(200, json={"data": []})
    respx.post("https://api.test.com/v1/chat/completions").respond(404)

    results = check_connectivity(valid_config)

    assert any("does not support /chat/completions" in r.message for r in results)


def test_check_connectivity_no_base_url(missing_url_config: ConfigWithSources) -> None:
    """Test connectivity skipped when no base_url."""
    results = check_connectivity(missing_url_config)

    assert len(results) == 1
    assert "skipped" in results[0].message


def test_run_doctor_all_pass(valid_config: ConfigWithSources) -> None:
    """Test run_doctor with all checks passing."""
    with respx.mock:
        respx.get("https://api.test.com/v1/models").respond(
            200,
            json={"data": [{"id": "gpt-4", "context_length": 128000}]},
        )
        respx.post("https://api.test.com/v1/chat/completions").respond(
            200, json={"choices": [{"message": {"content": "ok"}}]}
        )

        result = run_doctor(valid_config)

    assert result.exit_code == EXIT_OK


def test_run_doctor_missing_config(missing_url_config: ConfigWithSources) -> None:
    """Test run_doctor with missing config."""
    result = run_doctor(missing_url_config)

    assert result.exit_code == EXIT_MISSING_CONFIG
    assert len(result.connectivity_checks) == 0  # Skipped


def test_run_doctor_auth_failure(valid_config: ConfigWithSources) -> None:
    """Test run_doctor with auth failure."""
    with respx.mock:
        respx.get("https://api.test.com/v1/models").respond(200)
        respx.post("https://api.test.com/v1/chat/completions").respond(401)

        result = run_doctor(valid_config)

    assert result.exit_code == EXIT_AUTH_FAILURE


def test_run_doctor_api_incompatible(valid_config: ConfigWithSources) -> None:
    """Test run_doctor with API incompatibility."""
    with respx.mock:
        respx.get("https://api.test.com/v1/models").respond(200)
        respx.post("https://api.test.com/v1/chat/completions").respond(404)

        result = run_doctor(valid_config)

    assert result.exit_code == EXIT_API_INCOMPATIBLE


def test_run_doctor_network_failure(valid_config: ConfigWithSources) -> None:
    """A refused connection exits with the suite's network_error status."""
    with respx.mock:
        respx.get("https://api.test.com/v1/models").mock(
            side_effect=httpx.ConnectError("connection refused")
        )

        result = run_doctor(valid_config)

    assert result.exit_code == EXIT_NETWORK_FAILURE


@pytest.mark.parametrize(
    ("models", "completions", "status"),
    [
        (httpx.Response(200), httpx.Response(401), 10),
        (httpx.ConnectError("connection refused"), None, 11),
        (httpx.Response(200), httpx.Response(404), 12),
    ],
    ids=["auth_required", "network_error", "endpoint_incompatible"],
)
def test_doctor_command_exits_with_the_suite_status(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    models: httpx.Response | Exception,
    completions: httpx.Response | None,
    status: int,
) -> None:
    """The process exit status and the JSON report agree on the suite status."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.test.com/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path / "workspace"))
    with respx.mock(assert_all_called=False) as mock:
        if isinstance(models, Exception):
            mock.get("https://api.test.com/v1/models").mock(side_effect=models)
        else:
            mock.get("https://api.test.com/v1/models").mock(return_value=models)
        if completions is not None:
            mock.post("https://api.test.com/v1/chat/completions").mock(return_value=completions)

        result = CliRunner().invoke(app, ["doctor", "--json"])

    assert result.exit_code == status, (result.stdout, result.stderr)
    report = json.loads(result.stdout)
    assert report["exit_code"] == status
    assert report["ok"] is False


@pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
def test_doctor_command_hides_credentials_in_base_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, as_json: bool
) -> None:
    """A password or key carried in base_url stays out of a report users paste into issues."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:hunter2@api.test.com/v1?api_key=QSECRET")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path / "workspace"))

    args = ["doctor", "--skip-connectivity", "--verbose"] + (["--json"] if as_json else [])
    result = CliRunner().invoke(app, args)

    output = result.stdout + result.stderr
    assert "base_url: ********" in output, output
    assert "hunter2" not in output
    assert "QSECRET" not in output


@pytest.mark.parametrize("as_json", [True, False], ids=["json", "text"])
@pytest.mark.parametrize("failure", ["json", "text", "header", "connection", "models"])
def test_doctor_does_not_echo_credentials_from_connectivity_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, failure: str, as_json: bool
) -> None:
    url = "https://api.test.com/v1?key=private-query"
    key = "private-header"
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_KEY", key)
    monkeypatch.setenv("CHATTY_RAG_WORKSPACE", str(tmp_path / "workspace"))
    with respx.mock as mock:
        if failure == "connection":
            mock.get().mock(side_effect=httpx.ConnectError(url))
        elif failure == "models":
            mock.get().mock(side_effect=[httpx.Response(200), httpx.ReadError(url)])
            mock.post().respond(200)
        else:
            mock.get().respond(200)
            if failure == "json":
                mock.post().respond(400, json={"error": {"message": url}})
            elif failure == "text":
                mock.post().respond(400, text=url)
            else:
                mock.post().mock(side_effect=httpx.LocalProtocolError(f"Invalid Bearer {key}"))

        args = ["doctor", "--verbose"] + (["--json"] if as_json else [])
        result = CliRunner().invoke(app, args)

    output = result.stdout + result.stderr
    api_error = failure in {"json", "text"}
    assert result.exit_code == (EXIT_API_INCOMPATIBLE if api_error else EXIT_NETWORK_FAILURE)
    if api_error:
        assert "API error: 400" in output
    assert "private-query" not in output
    assert key not in output


def test_run_doctor_skip_connectivity(valid_config: ConfigWithSources) -> None:
    """Test run_doctor with skip_connectivity flag."""
    result = run_doctor(valid_config, skip_connectivity=True)

    assert result.exit_code == EXIT_OK
    assert len(result.connectivity_checks) == 0


def test_format_doctor_result_success() -> None:
    """Test formatting successful doctor result."""
    from chatty.diagnostics import DoctorResult

    result = DoctorResult(
        exit_code=EXIT_OK,
        config_checks=[DiagnosticResult(passed=True, message="base_url: https://test")],
        connectivity_checks=[DiagnosticResult(passed=True, message="TLS handshake successful")],
    )

    output = format_doctor_result(result)

    assert "✓ base_url" in output
    assert "✓ TLS handshake" in output
    assert "All checks passed" in output


def test_format_doctor_result_failure() -> None:
    """Test formatting failed doctor result."""
    from chatty.diagnostics import DoctorResult

    result = DoctorResult(
        exit_code=EXIT_MISSING_CONFIG,
        config_checks=[
            DiagnosticResult(
                passed=False, message="base_url: (not set)", detail="Set OPENAI_BASE_URL"
            )
        ],
        connectivity_checks=[],
    )

    output = format_doctor_result(result)

    assert "✗ base_url" in output
    assert "Set OPENAI_BASE_URL" in output
    assert "Some checks failed" in output


def test_format_doctor_result_verbose() -> None:
    """Test verbose formatting shows all details."""
    from chatty.diagnostics import DoctorResult

    result = DoctorResult(
        exit_code=EXIT_OK,
        config_checks=[
            DiagnosticResult(
                passed=True, message="base_url: https://test", detail="from: env:OPENAI_BASE_URL"
            )
        ],
        connectivity_checks=[],
    )

    output = format_doctor_result(result, verbose=True)

    assert "from: env:OPENAI_BASE_URL" in output


@respx.mock
def test_check_connectivity_context_window_auto_unavailable(
    valid_config: ConfigWithSources,
) -> None:
    """Test context_window check fails when auto but endpoint doesn't provide it."""
    # Endpoint returns model without context_length
    respx.get("https://api.test.com/v1/models").respond(
        200,
        json={"data": [{"id": "gpt-4"}]},  # No context_length
    )
    respx.post("https://api.test.com/v1/chat/completions").respond(
        200, json={"choices": [{"message": {"content": "ok"}}]}
    )

    results = check_connectivity(valid_config)

    # Should have a failed context_window check
    context_check = next(r for r in results if "context_window" in r.message)
    assert context_check.passed is False
    assert "unavailable" in context_check.message
    assert "does not provide context_length" in (context_check.detail or "")


@respx.mock
def test_check_connectivity_context_window_explicit() -> None:
    """Test context_window check passes when explicit value is configured."""
    config = Config(
        base_url="https://api.test.com/v1",
        api_key=SecretStr("test-key"),
        model="gpt-4",
        context_window=64000,  # Explicit value
    )
    config_with_sources = ConfigWithSources(config=config, sources={})

    respx.get("https://api.test.com/v1/models").respond(200, json={"data": []})
    respx.post("https://api.test.com/v1/chat/completions").respond(
        200, json={"choices": [{"message": {"content": "ok"}}]}
    )

    results = check_connectivity(config_with_sources)

    # Should have a passed context_window check
    context_check = next(r for r in results if "context_window" in r.message)
    assert context_check.passed is True
    assert "64,000 tokens" in context_check.message
