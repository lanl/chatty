import hashlib
import json
from pathlib import Path

import pytest


def test_published_passage_maps_match_their_registrations() -> None:
    series = Path(__file__).resolve().parents[1] / "benchmarks" / "series"
    manifests = sorted(series.glob("*/run/manifest.json"))
    assert manifests
    for manifest in manifests:
        expected = json.loads(manifest.read_bytes())["handles_sha256"]
        handles = manifest.with_name("handles.json")
        assert hashlib.sha256(handles.read_bytes()).hexdigest() == expected, handles


def test_public_task_pack(monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from validate_pack import load_pack

    tasks, sources, keys = load_pack()
    assert len([t for t in tasks if t["split"] == "pilot"]) == 10
    assert {s["split"] for s in sources.values()} == {"pilot"}
    assert keys == {}


def test_sealed_commitment_precedes_grading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from validate_pack import load_pack

    (tmp_path / "commitments.json").write_text(
        json.dumps(dict.fromkeys(("sources.json", "keys.json", "tasks.json"), "0" * 64))
    )
    (tmp_path / "sources.json").write_text("[]")
    with pytest.raises(ValueError, match="Sealed benchmark file changed"):
        load_pack(tmp_path)


def test_duplicate_source_id_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "benchmarks"))
    from validate_pack import check_sources

    rows = []
    for i in range(2):
        path = tmp_path / f"example-{i}.md"
        path.write_text(json.dumps(i))
        rows.append(
            {
                "path": str(path),
                "id": "same",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "split": "pilot",
                "license": "MIT",
                "provenance": "fixture",
            }
        )
    with pytest.raises(ValueError, match="Ambiguous"):
        check_sources(rows)
