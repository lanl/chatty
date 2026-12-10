"""Run the registered tool-choice panel against an index built with the released installer."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path

from discovery import observe_job, prepare_job
from lab import digest, tree_digest, workspace
from laptop_choice import bounded_job, check_choice_prompt, chunk_handles
from laptop_choice_evidence import PROTOCOL
from laptop_coverage import verify_embeddings, verify_source_files
from laptop_study import BENCH, PREVIOUS, SERIES, SPEC, new_job, plan, verify_model
from pilot import active_run

REGISTRATION = BENCH / "series/2026-12-10-released-installer/registration.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Offline embedding cache")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", choices=SPEC["models"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    reg = json.loads(REGISTRATION.read_bytes())
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = BENCH / "v1/sources"
    verify_source_files(inputs)
    if (
        tree_digest(args.index) != reg["index_sha256"]
        or digest(PREVIOUS / "handles.json") != reg["handles_sha256"]
        or digest(SERIES / "questions.json") != reg["questions_sha256"]
    ):
        raise ValueError("Index, passage handles or questions differ from the registration")
    with active_run(args.out):
        verify_embeddings(args.models, args.out)
        model = verify_model(SPEC["models"][args.model], args.weights)
        receipt = args.out / f"model-{args.model}.json"
        if receipt.exists() and json.loads(receipt.read_bytes()) != model:
            raise ValueError("Loaded model changed within the run")
        receipt.write_text(json.dumps(model, indent=2))
        check_choice_prompt(args.out, inspect_sources=True)
        chunks = chunk_handles(args.index)
        for job in plan("choice", args.model):
            job["choice_protocol"] = PROTOCOL
            if job["arm"] == "mcp":
                job["inspect_sources"] = True
            with new_job(args.out, job) as result:
                if result is None:
                    continue
                with workspace(
                    "suite",
                    reg["mcp_image"],
                    ("none", BENCH),
                    inputs,
                    args.index,
                    args.models,
                    False,
                    trace_cli=True,
                ) as container:
                    trace = prepare_job(container)
                    try:
                        asyncio.run(bounded_job(result, container, args.out / job["id"], chunks))
                    finally:
                        result["cli"] = observe_job(container, trace)


if __name__ == "__main__":
    main()
