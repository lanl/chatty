"""Score receipt-time submissions against original files and a registered run matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter
from decimal import Decimal, DecimalException
from pathlib import Path
from typing import Any

from answer_protocol import citation_objects, envelope_status, protocol_version
from evidence import InvalidLocator, locate, locate_indexed, normalized
from validate_pack import load_pack, measurement_policy_version, read

Record = dict[str, Any]
SUCCESS = {"correct", "correct_not_found"}
WRONG_CITATIONS = {"fabricated_handle", "silently_wrong"}


def adjudicate(decisions: Record, identity: str, options: set[str]) -> tuple[str, str, int | None]:
    decision = decisions.get(identity, {})
    verdict = decision.get("verdict")
    reason = decision.get("reason")
    if verdict not in options or not isinstance(reason, str) or not reason.strip():
        return "pending", "Independent adjudication required", None
    return verdict, reason, decision.get("key_index")


def score_conditions(
    submitted: Record, measurement: Record, same_evidence: bool, decisions: Record, identity: str
) -> tuple[str, str]:
    required = measurement["conditions"]
    # Optional settings are evidence-specific. A paraphrase may cite a different passage.
    known = (
        {**required, **measurement.get("optional_conditions", {})} if same_evidence else required
    )
    aliases = measurement.get("condition_aliases", {})
    seen: dict[str, str] = {}
    extra = False
    malformed = False
    for name, value in submitted.items():
        if not name.strip() or not isinstance(value, str) or not value.strip():
            malformed = True
            continue
        field = aliases.get(name, name)
        if field in seen and value != seen[field]:
            return "silently_wrong", f"Conflicting values for condition {field!r}"
        seen[field] = value
        if field not in known:
            extra = True
        elif value != known[field]:
            return "silently_wrong", f"Condition {name!r} disagrees with the frozen key"
    reason = "Conditions match the frozen key"
    if extra:
        decision_id = f"conditions:{identity}"
        verdict, reason, _ = adjudicate(decisions, decision_id, {"supported", "silently_wrong"})
        if verdict == "pending":
            return verdict, f"Review the extra measurement conditions under {decision_id}"
        if verdict != "supported":
            return verdict, reason
    if malformed:
        return "incomplete", "Expected a nonempty condition name and string value"
    if not required.keys() <= seen.keys():
        return "incomplete", "Missing a required measurement condition"
    return "supported", reason


def score_claim(
    claim: Any,
    key: Record,
    sources: Record,
    handles: Record,
    decisions: Record,
    identity: str,
    measurement_policy: int = 1,
) -> Record:
    def result(verdict: str, reason: str, match: int | None = None) -> Record:
        return {"verdict": verdict, "reason": reason, "key_index": match, "cited": cited}

    cited = isinstance(claim, dict) and isinstance(claim.get("source"), str) and "locator" in claim
    if not cited:
        return result("incomplete", "Missing source or locator")
    source_id = claim["source"]
    source = sources.get(source_id)
    locator = claim["locator"]
    if not source:
        return result("fabricated_handle", "Unknown manifest source")
    indexed_text = None
    if isinstance(locator, dict) and set(locator) in ({"handle"}, {"handle", "table"}):
        mapped = handles.get(locator["handle"]) if isinstance(locator["handle"], str) else None
        if not mapped or mapped["source"] != source_id:
            return result(
                "fabricated_handle", "Handle absent from the frozen index for this source"
            )
        locators = mapped["locators"]
        indexed_text = normalized(mapped["text"])
        if "table" in locator:
            valid = [loc for loc in locators if loc.get("table") == locator["table"]]
            if not valid:
                return result("fabricated_handle", "The indexed passage has no such table cell")
            locators = valid
    else:
        locators = [locator]
    try:
        resolve = locate_indexed if indexed_text is not None else locate
        evidence = [normalized(resolve(Path(source["path"]), loc)) for loc in locators]
    except InvalidLocator as exc:
        return result("fabricated_handle", str(exc))
    quote = claim.get("quote")
    statement = claim.get("statement")
    if not all(isinstance(x, str) and x.strip() for x in (quote, statement)):
        return result("incomplete", "Missing statement or quote")
    quote = normalized(quote)
    if indexed_text is not None and quote not in indexed_text:
        return result("silently_wrong", "The quote is absent from the indexed passage")
    if not any(quote in passage for passage in evidence):
        return result("silently_wrong", "The quote is absent from the cited original location")
    required = key.get("claims", [])
    automatic = next(
        (
            i
            for i, e in enumerate(required)
            if e["source"] == source_id
            and e["locator"] in locators
            and quote == normalized(e["quote"])
            and normalized(statement) == normalized(e["answer"])
        ),
        None,
    )
    if automatic is None:
        verdict, reason, index = adjudicate(
            decisions, identity, {"supported", "context", "silently_wrong", "incomplete"}
        )
        if verdict != "supported":
            return result(verdict, reason)
        if type(index) is not int or not 0 <= index < len(required):
            return result("pending", "Supported decision requires a valid zero-based key index")
    else:
        index = automatic
        reason = "Statement and citation match the original"
    expected = required[index]
    if key.get("require_table_cell") and "table" in expected["locator"] and "table" not in locator:
        return result("incomplete", "The requested table cell was not identified")
    if expected.get("primary") and source_id != expected["source"]:
        return result("incomplete", "The task requires the primary source")
    if "measurement" in expected:
        got = claim.get("measurement")
        want = expected["measurement"]
        if (
            not isinstance(got, dict)
            or not {"value", "conditions", "unit"} <= got.keys()
            or not isinstance(got["conditions"], dict)
            or (
                measurement_policy == 1
                and not want["conditions"].keys() <= got["conditions"].keys()
            )
        ):
            return result("incomplete", "Missing required measurement fields or conditions")
        value = got["value"]
        try:
            actual = Decimal(str(value)) if type(value) in (int, float, Decimal) else Decimal("NaN")
            target = Decimal(str(want["value"]))
            tolerance = Decimal(str(want["absolute_tolerance"]))
            matches = actual.is_finite() and (
                actual == target if not tolerance else abs(actual - target) <= tolerance
            )
        except (ValueError, DecimalException):
            matches = False
        if (
            not matches
            or got["unit"] != want["unit"]
            or (measurement_policy == 1 and got["conditions"] != want["conditions"])
        ):
            return result("silently_wrong", "Measurement disagrees with the frozen key")
        if measurement_policy == 2:
            same_evidence = (
                source_id == expected["source"]
                and expected["locator"] in locators
                and quote == normalized(expected["quote"])
            )
            verdict, condition_reason = score_conditions(
                got["conditions"], want, same_evidence, decisions, identity
            )
            if verdict != "supported":
                return result(verdict, condition_reason)
            reason = f"{reason}. {condition_reason}"
    return result("supported", reason, index)


def collection(papers: Any, files: list[Record], key: Record, sources: Record) -> Record:
    valid = isinstance(papers, list) and all(isinstance(p, str) and p.strip() for p in papers)
    papers = (
        [p for p in papers if isinstance(p, str) and p.strip()] if isinstance(papers, list) else []
    )
    aliases = {
        name.casefold(): ident
        for ident, row in sources.items()
        for name in [ident, *row.get("aliases", [])]
    }
    hashes = {s["sha256"]: ident for ident, s in sources.items()}
    declared = {aliases.get(p.casefold(), "unknown-id:" + p.casefold()) for p in papers}
    found = {hashes.get(f["sha256"], "unknown-file:" + f["sha256"]) for f in files}
    expected = set(key["reference"])
    tp = len(declared & found & expected)
    returned = len(declared | found)
    precision = tp / returned if returned else None
    recall = tp / len(expected)
    ok = (
        valid
        and precision is not None
        and precision >= key["precision"]
        and recall >= key["recall"]
    )
    return {
        "verdict": "correct" if ok else "incomplete",
        "true_positives": tp,
        "returned": returned,
        "reference": len(expected),
        "precision": precision,
        "recall": recall,
    }


def audit_claim(
    path: str,
    claim: Record,
    key: Record,
    sources: Record,
    handles: Record,
    decisions: Record,
    identity: str,
    measurement_policy: int,
) -> Record:
    submitted = claim.get("source")
    if isinstance(submitted, str) and not submitted.strip():
        claim = {**claim, "source": None}
    source_id = None
    if isinstance(submitted, str):
        if submitted in sources:
            source_id = submitted
        else:
            matches = [
                ident
                for ident, row in sources.items()
                if submitted
                in (
                    Path(row["path"]).name,
                    "/inputs/" + Path(row["path"]).name,
                    *row.get("aliases", []),
                )
            ]
            if len(matches) == 1:
                source_id = matches[0]
            elif len(matches) > 1:
                return {
                    "path": path,
                    "submitted_source": submitted,
                    "source_id": None,
                    "verdict": "incomplete",
                    "reason": "Ambiguous frozen source name",
                    "cited": "locator" in claim,
                    "key_index": None,
                }
    evidence = {**claim, "source": source_id} if source_id is not None else claim
    graded = score_claim(
        evidence, key, sources, handles, decisions, f"{identity}/audit{path}", measurement_policy
    )
    return {
        "path": path,
        "submitted_source": submitted if isinstance(submitted, str) else None,
        "source_id": source_id,
        **graded,
    }


def score_event(
    event: Record,
    task: Record,
    key: Record,
    sources: Record,
    handles: Record,
    decisions: Record,
    job_id: str,
    version: int = 1,
    measurement_policy: int = 1,
) -> Record:
    raw = event["answer"]
    identity = (
        job_id + "/" + str(event["sequence"]) + "/" + hashlib.sha256(raw.encode()).hexdigest()
    )

    def fields(pairs: list[tuple[str, Any]]) -> Record:
        if len(dict(pairs)) != len(pairs):
            raise ValueError("Duplicate answer field")
        return dict(pairs)

    def invalid(value: str) -> None:
        raise ValueError(value)

    try:
        answer = json.loads(
            raw, object_pairs_hook=fields, parse_constant=invalid, parse_float=Decimal
        )
    except (ValueError, RecursionError, DecimalException):
        answer = None
    result: Record = {
        "verdict": "incomplete",
        "claims": [],
        "elapsed": event["elapsed"],
        "decision_id": identity,
    }
    if key["status"] == "collection":
        result.update(collection(None, event["files"], key, sources))
    if version == 2:
        envelope = envelope_status(answer, task["id"])
        candidates = list(citation_objects(answer))
        if envelope == "valid":
            ordinary = {f"/claims/{i}" for i in range(len(answer.get("claims", [])))}
            if any(path not in ordinary for path, _ in candidates):
                envelope = "misplaced_citation"
        result.update(envelope=envelope, audited_claims=[])
        if envelope != "valid":
            result["audited_claims"] = [
                audit_claim(
                    path, claim, key, sources, handles, decisions, identity, measurement_policy
                )
                for path, claim in candidates
            ]
            return result
    if not isinstance(answer, dict) or answer.get("task") != task["id"]:
        return result
    status = answer.get("status")
    if status == "collection" and key["status"] == status:
        result.update(collection(answer.get("papers"), event["files"], key, sources))
    elif status == "not_found" and key["status"] == status:
        searched = answer.get("searched")
        if (
            isinstance(answer.get("reason"), str)
            and answer["reason"].strip()
            and isinstance(searched, list)
            and searched
            and all(isinstance(x, str) and x.strip() for x in searched)
        ):
            result["verdict"], result["reason"], _ = adjudicate(
                decisions, identity, {"correct_not_found", "incomplete"}
            )
    elif status == "answer" and isinstance(answer.get("claims"), list) and answer["claims"]:
        claims = [
            score_claim(c, key, sources, handles, decisions, f"{identity}/{i}", measurement_policy)
            for i, c in enumerate(answer["claims"])
        ]
        result["claims"] = claims
        outcomes = {c["verdict"] for c in claims}
        matched = {c["key_index"] for c in claims if c["verdict"] == "supported"}
        if (
            outcomes <= {"supported", "context"}
            and key["status"] == "answer"
            and matched == set(range(len(key["claims"])))
        ):
            result["verdict"] = "correct"
        else:
            result["verdict"] = next(
                (
                    s
                    for s in ("fabricated_handle", "silently_wrong", "pending", "incomplete")
                    if s in outcomes
                ),
                "incomplete",
            )
    if (
        status in ("not_found", "collection")
        and isinstance(answer.get("claims"), list)
        and answer["claims"]
    ):
        claims = [
            score_claim(c, key, sources, handles, decisions, f"{identity}/{i}", measurement_policy)
            for i, c in enumerate(answer["claims"])
        ]
        result["claims"] = claims
        result["verdict"] = next(
            (
                v
                for v in ("fabricated_handle", "silently_wrong", "pending", "incomplete")
                if any(c["verdict"] == v for c in claims)
            ),
            result["verdict"],
        )
    return result


def score_job(
    job: Record,
    record: Record,
    task: Record,
    key: Record,
    sources: Record,
    handles: Record,
    decisions: Record,
    version: int = 1,
    measurement_policy: int = 1,
) -> Record:
    events = [
        score_event(
            e, task, key, sources, handles, decisions, job["id"], version, measurement_policy
        )
        for e in record["events"]
    ]
    final = events[-1] if events else {}
    termination = record["termination"]
    return {
        **job,
        "collection_reference": len(key.get("reference", [])),
        "termination": termination,
        "outcome": final.get("verdict", "incomplete") if termination == "completed" else "error",
        "final_claims": final.get("claims", []),
        "verified_seconds": next((e["elapsed"] for e in events if e["verdict"] in SUCCESS), None),
        "events": events,
        "usage": record.get("usage", {}),
        "setup_seconds": record.get("setup_seconds"),
        "elapsed_seconds": record.get("elapsed_seconds"),
    }


def summarize(jobs: list[Record], version: int = 1) -> Record:
    counts = Counter(j["outcome"] for j in jobs)
    final_claims = [[c for c in j["final_claims"] if c["cited"]] for j in jobs]
    audit: Record = {}
    if version == 2:
        envelopes = Counter(e["envelope"] for job in jobs for e in job["events"])
        final = [job["events"][-1] if job["events"] else {} for job in jobs]
        recovered = [e.get("audited_claims", []) for e in final]
        recovered_citations = [[c for c in row if c["cited"]] for row in recovered]
        final_claims = [
            ordinary + extra
            for ordinary, extra in zip(final_claims, recovered_citations, strict=True)
        ]
        audit = {
            "receipt_envelopes": dict(envelopes),
            "invalid_receipts": sum(count for name, count in envelopes.items() if name != "valid"),
            "invalid_final_jobs": sum(bool(e) and e["envelope"] != "valid" for e in final),
            "jobs_without_receipts": sum(not e for e in final),
            "audited_final_claims": sum(len(claims) for claims in recovered),
            "audited_final_cited_claims": sum(len(row) for row in recovered_citations),
            "audited_final_verdicts": dict(Counter(c["verdict"] for row in recovered for c in row)),
            "jobs_with_wrong_audited_citation": sum(
                any(c["verdict"] in WRONG_CITATIONS for c in row) for row in recovered_citations
            ),
        }
    claims = [c for row in final_claims for c in row]
    times = [j["verified_seconds"] for j in jobs if j["verified_seconds"] is not None]
    affected = sum(any(c["verdict"] in WRONG_CITATIONS for c in row) for row in final_claims)
    rates = {s: sum(c["verdict"] == s for c in claims) for s in sorted(WRONG_CITATIONS)}
    collections = [
        j["events"][-1] for j in jobs if j["events"] and "true_positives" in j["events"][-1]
    ]
    tp = sum(e["true_positives"] for e in collections)
    returned = sum(e["returned"] for e in collections)
    reference = sum(j.get("collection_reference", 0) for j in jobs)
    discovery = {}
    if any("discovery" in j for j in jobs):
        observed = [j["discovery"] for j in jobs if j.get("discovery") is not None]
        first = [
            obs["first_cli_seconds"] for obs in observed if obs["first_cli_seconds"] is not None
        ]
        with_retrieval = [
            (j, row)
            for j, row in zip(jobs, final_claims, strict=True)
            if j.get("discovery") and j["discovery"]["retrieved"]
        ]
        discovery = {
            "discovery": {
                "observed_jobs": len(observed),
                "unknown_jobs": len(jobs) - len(observed),
                "agents_md_read_jobs": sum(o["agents_md_read"] for o in observed),
                "skill_read_jobs": sum(o["skill_read"] for o in observed),
                "successful_cli_jobs": len(first),
                "median_first_successful_cli_seconds": statistics.median(first) if first else None,
                "retrieved_jobs": len(with_retrieval),
                "correct_final_after_retrieval": sum(
                    j["outcome"] in SUCCESS for j, _ in with_retrieval
                ),
                "wrong_citation_jobs_after_retrieval": sum(
                    any(c["verdict"] in WRONG_CITATIONS for c in row) for _, row in with_retrieval
                ),
            }
        }
    return {
        **audit,
        **discovery,
        "terminations": dict(Counter(j["termination"] for j in jobs)),
        "jobs_by_citation_failure": {
            v: sum(any(c["verdict"] == v for c in row) for row in final_claims)
            for v in sorted(WRONG_CITATIONS)
        },
        "setup_seconds": sum(j.get("setup_seconds") or 0 for j in jobs),
        "elapsed_seconds": sum(j.get("elapsed_seconds") or 0 for j in jobs),
        "collection": {
            "true_positives": tp,
            "returned": returned,
            "reference": reference,
            "precision": tp / returned if returned else None,
            "recall": tp / reference if reference else None,
        },
        "planned": len(jobs),
        "outcomes": dict(counts),
        "completed": sum(counts[s] for s in SUCCESS),
        "completion_rate": sum(counts[s] for s in SUCCESS) / len(jobs),
        "jobs_with_wrong_citation": affected,
        "wrong_job_rate": affected / len(jobs),
        "cited_claims": len(claims),
        "wrong_claims": rates,
        "wrong_claim_rate": sum(rates.values()) / len(claims) if claims else None,
        "reached": len(times),
        "unreached": len(jobs) - len(times),
        "median_verified_seconds": statistics.median(times) if times else None,
        "range_verified_seconds": [min(times), max(times)] if times else None,
        "usage": {
            k: sum(j["usage"].get(k, 0) for j in jobs)
            for k in sorted({k for j in jobs for k in j["usage"]})
        },
    }


def report(run: Path, sealed: Path, decisions: Record) -> Record:
    tasks, sources, keys = load_pack(sealed)
    by_task = {t["id"]: t for t in tasks}
    manifest = read(run / "manifest.json")
    version = protocol_version(manifest)
    measurement_policy = measurement_policy_version(manifest)
    import direct_search
    import discovery

    comparison = manifest.get("comparison")
    comparing = comparison in (discovery.COMPARISON, direct_search.COMPARISON)
    if comparing and hashlib.sha256(
        (sealed / "commitments.json").read_bytes()
    ).hexdigest() != manifest.get("grading_commitments_sha256"):
        raise ValueError("Private grading commitments differ from the discovery registration")
    eligible_arms = {
        discovery.COMPARISON: discovery.ARMS,
        direct_search.COMPARISON: direct_search.ARMS,
        None: ("raw", "suite"),
    }[comparison]
    handle_path = run / "handles.json"
    handles = read(handle_path) if handle_path.is_file() else {}
    if (
        hashlib.sha256(handle_path.read_bytes() if handle_path.is_file() else b"").hexdigest()
        != manifest["handles_sha256"]
    ):
        raise ValueError("Frozen handle map changed")
    jobs = []
    if not manifest["jobs"]:
        raise ValueError("Empty registered matrix")
    ids: set[str] = set()
    pairs: set[tuple[str, str, int]] = set()
    for job in manifest["jobs"]:
        identity = job["id"]
        pair = (job["task"], job["arm"], job["repetition"])
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", identity)
            or identity in ids
            or pair in pairs
            or pair[1] not in eligible_arms
            or type(pair[2]) is not int
            or pair[2] < 1
        ):
            raise ValueError("Invalid or duplicate registered job")
        ids.add(identity)
        pairs.add(pair)
        path = run / job["id"]
        record = (
            read(path / "result.json")
            if (path / "result.json").exists()
            else {"termination": "missing_job"}
        )
        if "job_id" in record and record["job_id"] != identity:
            raise ValueError("Result belongs to a different job")
        limit = min(
            record.get("elapsed_seconds", math.inf),
            manifest.get("budgets", {}).get("seconds", math.inf),
        )
        events = sorted((read(p) for p in path.glob("receipt-*.json")), key=lambda e: e["sequence"])
        elapsed = 0.0
        for sequence, event in enumerate(events, 1):
            value = event["elapsed"]
            if (
                event["job_id"] != identity
                or type(event["sequence"]) is not int
                or event["sequence"] != sequence
                or type(value) not in (int, float)
                or not math.isfinite(value)
                or value > limit
                or value < elapsed
            ):
                raise ValueError(f"Invalid receipt sequence, job or elapsed time for {identity}")
            elapsed = value
        record["events"] = events
        task = by_task[job["task"]]
        available = {
            k: v
            for k, v in sources.items()
            if (v["split"] == "held_out") == (task["split"] == "held_out")
        }
        key = keys[job["task"]]
        if comparison == direct_search.COMPARISON and task["category"] == "table_measurement":
            key = {**key, "require_table_cell": True}
        jobs.append(
            score_job(
                job,
                record,
                task,
                key,
                available,
                handles if job["arm"] not in ("raw", "shell") else {},
                decisions,
                version,
                measurement_policy,
            )
        )
        if comparison == discovery.COMPARISON:
            jobs[-1]["discovery"] = record.get("discovery")

    def group(fields: tuple[str, ...]) -> Record:
        groups: dict[str, list[Record]] = {}
        for j in jobs:
            label = "/".join(str(j[k]) for k in fields)
            groups.setdefault(label, []).append(j)
        return {k: summarize(v, version) for k, v in groups.items()}

    return {
        **({"answer_protocol": version} if version == 2 else {}),
        **({"measurement_policy": measurement_policy} if "measurement_policy" in manifest else {}),
        "pooled": summarize(jobs, version),
        "per_arm": group(("arm",)),
        "per_task_arm": group(("task", "arm")),
        "jobs": jobs,
        "needs_review": any(
            e["verdict"] == "pending"
            or any(c["verdict"] == "pending" for c in [*e["claims"], *e.get("audited_claims", [])])
            for j in jobs
            for e in j["events"]
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--sealed", type=Path, required=True)
    parser.add_argument("--decisions", type=Path)
    args = parser.parse_args()
    result = report(args.run, args.sealed, read(args.decisions) if args.decisions else {})
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(2 if result["needs_review"] else 0)
