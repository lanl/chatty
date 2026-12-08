"""Exploratory regrade of complete JSON answer objects enclosed in one Markdown fence."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from score import report
from validate_pack import read


def fenced_object(raw: str) -> str | None:
    lines = raw.strip().splitlines(keepends=True)
    if (
        len(lines) < 3
        or lines[0].rstrip("\r\n").casefold() not in ("```", "```json")
        or lines[-1] != "```"
        or any(line.lstrip().startswith("```") for line in lines[1:-1])
    ):
        return None
    interior = "".join(lines[1:-1])

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key")
        return result

    def invalid(token: str) -> None:
        raise ValueError(token)

    try:
        value = json.loads(
            interior, object_pairs_hook=unique, parse_constant=invalid, parse_float=Decimal
        )
    except (ValueError, ArithmeticError, RecursionError):
        return None
    return interior if isinstance(value, dict) else None


def copy_records(run: Path, target: Path) -> dict[str, int]:
    manifest = read(run / "manifest.json")
    eligible: Counter[str] = Counter()
    for name in ("manifest.json", "handles.json"):
        shutil.copyfile(run / name, target / name)
    for job in manifest["jobs"]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", job["id"]):
            raise ValueError("Invalid registered job id")
        source = run / job["id"]
        eligible.setdefault(job["arm"], 0)
        if not source.is_dir():
            continue
        dest = target / job["id"]
        dest.mkdir()
        for name in ("result.json", "transcript.jsonl"):
            if (source / name).is_file():
                shutil.copyfile(source / name, dest / name)
        for path in source.glob("receipt-*.json"):
            receipt = read(path)
            answer = fenced_object(receipt["answer"])
            if answer is None:
                shutil.copyfile(path, dest / path.name)
                continue
            eligible[job["arm"]] += 1
            (dest / path.name).write_text(
                json.dumps({**receipt, "answer": answer}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    return dict(eligible)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        run = Path(temp)
        eligible = copy_records(args.run, run)
        scores = report(run, args.sealed, read(args.decisions) if args.decisions else {})
    print(json.dumps({"eligible_receipts": eligible, **scores}, indent=2, allow_nan=False))
    raise SystemExit(2 if scores["needs_review"] else 0)
