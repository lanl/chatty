"""Check the frozen benchmark originals, questions and grading keys."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

from evidence import locate, normalized

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "benchmarks/v1"
CURRENT_MEASUREMENT_POLICY = 2


def measurement_policy_version(manifest: dict[str, Any], *, default: int = 1) -> int:
    version = manifest.get("measurement_policy", default)
    if type(version) is not int or version not in (1, CURRENT_MEASUREMENT_POLICY):
        raise ValueError(f"Unsupported measurement_policy: {version!r}")
    return version


def read(path: Path) -> Any:
    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path}")
        return result

    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def string(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected a nonempty string")
    return value


def names(values: Any) -> set[str]:
    if not isinstance(values, list) or not values:
        raise ValueError("Expected a nonempty list")
    result = {string(v) for v in values}
    if len(result) != len(values):
        raise ValueError("Duplicate list entry")
    return result


def number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def check_conditions(measurement: dict[str, Any]) -> None:
    required = measurement["conditions"]
    optional = measurement.get("optional_conditions", {})
    aliases = measurement.get("condition_aliases", {})
    for mapping in (required, optional, aliases):
        if not isinstance(mapping, dict):
            raise ValueError("Expected a measurement condition mapping")
        for name, term in mapping.items():
            string(name)
            string(term)
    canonical = required.keys() | optional.keys()
    if required.keys() & optional.keys() or aliases.keys() & canonical:
        raise ValueError("Ambiguous measurement condition name")
    if not set(aliases.values()) <= canonical:
        raise ValueError("Alias for an unknown measurement condition")


def jats_ids(path: Path) -> set[str]:
    ids = set()
    for node in ET.parse(path).findall("./{*}front/{*}article-meta/{*}article-id"):
        kind = node.get("pub-id-type")
        value = string(node.text).strip()
        if kind in ("pmc", "pmcid"):
            ids.add("pmc" + value.upper().removeprefix("PMC"))
        elif kind == "pmid":
            ids.add("pmid:" + value)
        elif kind == "doi":
            ids.add(value.casefold())
    return ids


def check_sources(sources: list[dict[str, Any]]) -> None:
    identifiers: set[str] = set()
    digests: set[str] = set()
    for source in sources:
        path = Path(source["path"])
        digest = source["sha256"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source digest mismatch: {source['id']}")
        if digest in digests or source["split"] not in {"pilot", "held_out"}:
            raise ValueError("Duplicated original or invalid source split")
        digests.add(digest)
        string(source["license"])
        string(source["provenance"])
        aliases = {string(a).casefold() for a in source.get("aliases", [])}
        if path.suffix in {".xml", ".nxml"} and aliases != jats_ids(path):
            raise ValueError(f"Identifiers disagree with original: {source['id']}")
        owner = string(source["id"]).casefold()
        if owner in aliases or identifiers.intersection(aliases | {owner}):
            raise ValueError("Ambiguous source identity")
        identifiers.update(aliases | {owner})


def check_key(task: dict[str, Any], key: dict[str, Any], sources: dict[str, Any]) -> set[str]:
    passages: set[str] = set()
    available = {
        i for i, s in sources.items() if (s["split"] == "held_out") == (task["split"] == "held_out")
    }
    category = task["category"]
    expected = {"absence": "not_found", "collection": "collection"}.get(category, "answer")
    if key["status"] != expected:
        raise ValueError("Wrong grading key type")
    if expected == "not_found":
        string(key["rationale"])
        if not names(key["coverage"]) <= available:
            raise ValueError("Invalid absence coverage")
    elif expected == "collection":
        catalog = names(task["catalog"])
        date.fromisoformat(task["cutoff"])
        if not names(key["reference"]) <= catalog <= available:
            raise ValueError("Invalid collection catalog or reference")
        if not all(0 <= number(key[k]) <= 1 for k in ("precision", "recall")):
            raise ValueError("Invalid collection thresholds")
    else:
        if not isinstance(key["claims"], list) or not key["claims"]:
            raise ValueError("Expected answer claims")
        for claim in key["claims"]:
            if claim["source"] not in available:
                raise ValueError("Evidence crosses the split")
            original = Path(sources[claim["source"]]["path"])
            text = locate(original, claim["locator"])
            passages.add(normalized(text).casefold())
            if normalized(string(claim["quote"])) not in normalized(text):
                raise ValueError(f"Missing expected evidence for {task['id']}")
            string(claim["answer"])
            if "measurement" in claim:
                m = claim["measurement"]
                number(m["value"])
                string(m["unit"])
                if number(m["absolute_tolerance"]) < 0:
                    raise ValueError("Invalid measurement tolerance")
                check_conditions(m)
    return passages


def source_paths(root: Path, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    root = root.resolve()
    for row in records:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Source outside the registered pack")
        row["path"] = str(path)
    return records


def load_pack(
    private: Path | None = None, root: Path = ROOT
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    pack = root / "benchmarks/v1"
    sources = source_paths(root, read(pack / "sources.json"))
    tasks = read(pack / "tasks.json")
    if any(r["split"] != "pilot" for r in sources) or any(
        t["split"] not in {"pilot", "scale"} for t in tasks
    ):
        raise ValueError("Only pilot sources and public questions belong in the public pack")
    keys = {}
    if private is not None:
        commitments = read(private / "commitments.json")
        if set(commitments) != {"keys.json", "sources.json", "tasks.json"}:
            raise ValueError("Incomplete private commitments")
        for name, expected in commitments.items():
            if hashlib.sha256((private / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Sealed benchmark file changed: {name}")
        held_sources = source_paths(private, read(private / "sources.json"))
        held_tasks = read(private / "tasks.json")
        if any(r["split"] != "held_out" for r in [*held_sources, *held_tasks]):
            raise ValueError("Private originals and requests require the held-out split")
        sources.extend(held_sources)
        tasks.extend(held_tasks)
        keys = read(private / "keys.json")
    check_sources(sources)
    by_id = {s["id"]: s for s in sources}
    by_task = {string(t["id"]): t for t in tasks}
    if len(by_task) != len(tasks) or (private is not None and set(by_task) != set(keys)):
        raise ValueError("Duplicate tasks or incomplete grading keys")
    counts = Counter(t["split"] for t in tasks)
    if counts["pilot"] != 10 or set(counts) != (
        {"pilot", "held_out", "scale"} if private is not None else {"pilot", "scale"}
    ):
        raise ValueError("Expected ten pilot tasks plus held-out and scale cases")
    seen: set[str] = set()
    passages: dict[str, set[str]] = {"pilot": set(), "held_out": set(), "scale": set()}
    for task in tasks:
        if task["category"] == "collection":
            date.fromisoformat(task["cutoff"])
            if not names(task["catalog"]) <= {
                k for k, v in by_id.items() if v["split"] == task["split"]
            }:
                raise ValueError("Unknown catalog source for this split")
        question = normalized(string(task["request"])).casefold()
        if task["split"] == "scale":
            pair = by_task.get(task.get("paired_with"), {})
            if (
                pair.get("split") != "pilot"
                or pair.get("request") != task["request"]
                or (private is not None and keys[pair["id"]] != keys[task["id"]])
            ):
                raise ValueError("Invalid pilot/scale pair")
        elif question in seen:
            raise ValueError("Duplicate question")
        else:
            seen.add(question)
        if private is not None:
            passages[task["split"]].update(check_key(task, keys[task["id"]], by_id))
    if passages["pilot"] & passages["held_out"]:
        raise ValueError("Held-out evidence repeats a pilot passage")

    return tasks, by_id, keys


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sealed", type=Path, help="Directory containing the private evaluator pack"
    )
    args = parser.parse_args()
    tasks, sources, keys = load_pack(args.sealed)
    print(
        f"Verified {len(sources)} sources and {len(tasks)} tasks. Grading keys checked: {len(keys)}."
    )
