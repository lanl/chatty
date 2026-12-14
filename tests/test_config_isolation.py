"""Run an ordinary test as if pytest started in a configured checkout."""

import json
import subprocess
import sys
from collections.abc import Iterator
from contextlib import chdir

import pytest

from chatty.config import Config, load_config


@pytest.fixture(scope="module")
def configured_checkout(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    # Enter the checkout before the function-scoped autouse fixtures run.
    checkout = tmp_path_factory.mktemp("checkout")
    (checkout / "chatty.toml").write_text('api_key_file = "missing-key"\n')
    (checkout / ".env").write_text("OPENAI_BASE_URL=https://checkout.example/v1\n")
    with chdir(checkout):
        yield


@pytest.mark.usefixtures("configured_checkout")
def test_checkout_settings_do_not_reach_tests_or_children() -> None:
    assert Config().base_url == ""
    assert load_config().config.api_key_file is None
    child = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "from chatty.config import load_config; print(load_config().config.model_dump_json())",
        ]
    )
    settings = json.loads(child)
    assert settings["base_url"] == ""
    assert settings["api_key_file"] is None
