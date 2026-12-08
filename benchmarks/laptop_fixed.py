"""Run shipping ask and the candidate on byte-identical registered evidence packets."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import httpx
from laptop_study import (
    HANDLES,
    SOURCES,
    SPEC,
    Provider,
    Record,
    digest,
    new_job,
    plan,
    prepare,
    verify_revision,
)
from pilot import active_run
from pydantic import SecretStr


async def worker(options: Record) -> Record:
    from chatty.cli_json import StructuredCLIError
    from chatty.client.openai_client import OpenAIClient
    from chatty.config import Config
    from chatty.rag import answer

    job = options["job"]
    verify_revision(answer.__file__, SPEC[job["arm"]])
    hits = [
        {
            "evidence_handle": h,
            "text": HANDLES[h]["text"],
            "text_truncated": False,
            "paper_title": SOURCES[HANDLES[h]["source"]].get("title")
            or Path(SOURCES[HANDLES[h]["source"]]["path"]).name,
        }
        for h in options["packet"]
    ]
    expected = [
        {"handle": f"S{i}", "title": hit["paper_title"], "text": hit["text"]}
        for i, hit in enumerate(hits, 1)
    ]
    provider = Provider("fixed", job["model"], Path(options["log"]))
    provider.deadline = options["deadline"]
    config = Config(
        base_url="http://127.0.0.1:1234/v1",
        api_key=SecretStr("local-benchmark"),
        model=provider.model,
        context_window=SPEC["context"],
        timeout_s=SPEC["fixed"]["seconds"],
        temperature=SPEC["temperature"],
    )

    async def observed(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if (
            request.url.path != "/v1/chat/completions"
            or json.loads(body["messages"][-1]["content"])["sources"] != expected
        ):
            raise ValueError("Unexpected request or change in the visible evidence packet")
        return await provider.post(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(observed)) as bridge:

        async def transport(_client: OpenAIClient) -> httpx.AsyncClient:
            return bridge

        with (
            patch.object(answer, "retrieve_passages", return_value={"results": hits}),
            patch.object(OpenAIClient, "_get_client", transport),
        ):
            try:
                async with asyncio.timeout(max(0.0, provider.deadline - time.monotonic())):
                    result = await answer.ask_corpus(
                        config,
                        Path(options["index"]),
                        "pilot",
                        job["question"],
                        mode="hybrid",
                        max_chars=16000,
                    )
            except StructuredCLIError as exc:
                result = {"error": exc.to_dict()["error"]}
    return {
        "answer": result,
        "packet_sha256": digest(json.dumps(expected, sort_keys=True).encode()),
        "provider_requests": provider.calls,
        "input_tokens": provider.inputs,
        "output_tokens": provider.outputs,
    }


def main() -> None:
    if sys.argv[1:] == ["--worker"]:
        print(json.dumps(asyncio.run(worker(json.load(sys.stdin))), ensure_ascii=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args, refs = prepare(parser)
    with active_run(args.out):
        for job in plan("fixed", args.model):
            with new_job(args.out, job) as record:
                if record is None:
                    continue
                deadline = record["start_monotonic"] + SPEC["fixed"]["seconds"]
                options = {
                    "job": job,
                    "deadline": deadline,
                    "packet": refs[job["task"]]["fixed"],
                    "index": str(args.index),
                    "log": str(args.out / job["id"] / "provider.jsonl"),
                }
                env = dict(
                    os.environ,
                    PYTHONPATH=str(getattr(args, job["arm"]).resolve() / "src"),
                    HF_HUB_OFFLINE="1",
                )
                proc = subprocess.run(
                    [sys.executable, __file__, "--worker"],
                    input=json.dumps(options),
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=max(0.01, deadline - time.monotonic()),
                )
                if proc.returncode:
                    raise RuntimeError(proc.stderr[-800:])
                if time.monotonic() > deadline:
                    raise TimeoutError("Fixed answer arrived after the job deadline")
                record.update(json.loads(proc.stdout))
                if "error" in record["answer"]:
                    record["status"] = record["answer"]["error"]["code"]


if __name__ == "__main__":
    main()
