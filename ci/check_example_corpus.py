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

    corpus = run(cold, "corpus", "create", "demo", "--example", "--provenance")
    documents = corpus["provenance"]["documents"]
    assert len(documents) == 2
    for name, page, phrase, question, expected_text in (
        (
            "gosling-los-alamos-excerpt.pdf",
            26,
            "Black Beauties",
            "What were the Black Beauties in Los Alamos kitchens?",
            "hotplates",
        ),
        (
            "truslow-project-y-excerpt.pdf",
            59,
            "ice skating pond",
            "What sports facilities and outlying campsites did the Ranch School provide for skiing, skating and camping?",
            "Camps Hamilton and May",
        ),
    ):
        assert (Path(corpus["path"]) / "sources" / name).read_bytes().startswith(b"%PDF")
        handle = f"file:{name}#p:{page}"
        for mode, env, query in (("exact", cold, phrase), ("semantic", offline, question)):
            hits = run(env, "retrieve", query, "--corpus", "demo", "--mode", mode, "--limit", "10")[
                "results"
            ]
            matches = [hit["text"] for hit in hits if hit["handle"] == handle]
            assert any(expected_text in text for text in matches), (mode, handle, matches)
        verified = run(cold, "verify", handle, "--quote", expected_text, "--corpus", "demo")
        assert verified["ok"], verified
    assert not (root / "empty-model-cache").exists()
    workspace = Path(corpus["path"])
    for source in (str(workspace / "sources"), "--example"):
        update = run(offline, "index", source, "--corpus", "demo", "--update")
        assert update["added"] == 0 and update["papers"] == len(documents), update
    assert len(list((workspace / "tars/chatty").glob("batch-*"))) == 1


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        check(Path(tmp).resolve())
