"""Check paired study accounting and fixed evidence through the production answer path."""

import asyncio
import json
import tarfile
import time
from pathlib import Path
from typing import Any

import httpx
import pytest


def test_laptop_jobs_pair_every_question_and_keep_failed_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_study import new_job, plan

    jobs = plan("fixed", "gemma")
    assert len(jobs) == len({j["id"] for j in jobs}) == 24
    for a, b in zip(jobs[::2], jobs[1::2], strict=True):
        assert (a["task"], a["rep"]) == (b["task"], b["rep"])
        assert {a["arm"], b["arm"]} == {"stock", "candidate"}
    with new_job(tmp_path, jobs[0]) as record:
        assert record is not None
        raise RuntimeError("interrupted provider")
    assert json.loads((tmp_path / jobs[0]["id"] / "result.json").read_text())["status"] == "error"
    with new_job(tmp_path, jobs[0]) as retry:
        assert retry is None


def test_fixed_evidence_hits_the_real_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import laptop_fixed
    from laptop_study import BENCH, HANDLES, Provider, plan

    handle = next(
        k
        for k, v in HANDLES.items()
        if k.startswith("evidence:") and v["text"].startswith("Fit a 40")
    )
    with tarfile.open(BENCH / "series/2026-12-08-worked-retrieval/index.tar.gz") as archive:
        archive.extract("index/sqlite/litkit.sqlite3", tmp_path, filter="data")

    async def posted(_provider: Provider, body: dict[str, Any]) -> httpx.Response:
        msg = json.loads(body["messages"][-1]["content"])
        assert len(msg["sources"]) == 1 and msg["sources"][0]["text"] == HANDLES[handle]["text"]
        data = {
            "claims": [
                {"statement": "Fit this screen.", "handle": "S1", "quote": "Fit a 40 µm screen"}
            ]
        }
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(data)}}]})

    monkeypatch.setattr(Provider, "post", posted)
    monkeypatch.setattr(laptop_fixed, "verify_revision", lambda *_args: None)
    result = asyncio.run(
        laptop_fixed.worker(
            {
                "job": plan("fixed", "gemma")[0],
                "deadline": time.monotonic() + 120,
                "index": str(tmp_path / "index"),
                "log": str(tmp_path / "calls.jsonl"),
                "packet": [handle],
            }
        )
    )
    assert result["answer"]["ok"]
    assert result["answer"]["citations"][0]["handle"] == handle


def test_interrupted_laptop_job_recovers_reported_usage_without_resampling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from laptop_study import new_job, plan

    job = plan("fixed", "gemma")[0]
    folder = tmp_path / job["id"]
    folder.mkdir()
    (folder / "provider.jsonl").write_bytes(
        b'{"request":{}}\n{"http":200,"response":{"usage":{"prompt_tokens":31,"completion_tokens":8}}}\n{"request":'
    )
    with new_job(tmp_path, job) as outcome:
        assert outcome is None
    result = json.loads((folder / "result.json").read_text())
    assert (
        result["status"] == "interrupted"
        and result["input_tokens"] == 31
        and result["output_tokens"] == 8
    )
