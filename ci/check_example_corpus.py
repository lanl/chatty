"""Check the installed wheel's offline seed and binary vector indices on this platform."""

import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def check(root: Path) -> None:
    config = root / "profile.toml"
    config.write_text(f"corpora_dir = {json.dumps(str(root / 'corpora'))}\n", encoding="utf-8")
    offline = {
        **os.environ,
        "CHATTY_CONFIG": str(config),
        "CHATTY_CORPORA_DIR": str(root / "corpora"),
        "HF_HUB_OFFLINE": "1",
    }
    cold = {**offline, "HF_HOME": str(root / "empty-model-cache")}

    def run(env: dict[str, str], *args: str) -> dict[str, Any]:
        output = subprocess.check_output(
            ["chatty", *args, "--json"], cwd=root, env=env, timeout=120
        )
        result = json.loads(output)
        assert isinstance(result, dict)
        return result

    corpus = run(cold, "corpus", "create", "demo", "--example")
    assert len(corpus["provenance"]["documents"]) == 4
    for mode, env in (("exact", cold), ("semantic", offline)):
        hits = run(
            env,
            "retrieve",
            "numerical value and the unit symbol",
            "--corpus",
            "demo",
            "--mode",
            mode,
            "--limit",
            "10",
        )["results"]
        assert any(
            hit["handle"] == "file:nist-sp811.pdf#p:28" and "a space is left" in hit["text"]
            for hit in hits
        ), mode
    assert not (root / "empty-model-cache").exists()


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp).resolve())
