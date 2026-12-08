"""Reduce the custodian's two score reports to arm and matched-pair aggregates."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

Record = dict[str, Any]
PUBLIC_METRICS = (
    "planned",
    "terminations",
    "receipt_envelopes",
    "invalid_receipts",
    "invalid_final_jobs",
    "jobs_without_receipts",
    "outcomes",
    "completed",
    "cited_claims",
    "wrong_claims",
    "jobs_with_wrong_citation",
    "wrong_claim_rate",
    "reached",
    "unreached",
    "median_verified_seconds",
    "range_verified_seconds",
)


def correct_final(job: Record) -> bool:
    return job["outcome"] in {"correct", "correct_not_found"}


def wrong_final(job: Record) -> bool:
    final = job["events"][-1] if job["events"] else {}
    return any(
        claim["cited"] and claim["verdict"] in {"silently_wrong", "fabricated_handle"}
        for claim in [*final.get("claims", []), *final.get("audited_claims", [])]
    )


def reduce_report(scores: Record) -> Record:
    if scores["needs_review"]:
        raise ValueError("Unresolved judgments")
    pairs: dict[tuple[str, int], dict[str, Record]] = {}
    groups: dict[str, list[Record]] = {"shell": [], "search": []}
    for job in scores["jobs"]:
        groups[job["arm"]].append(job)
        pairs.setdefault((job["task"], job["repetition"]), {})[job["arm"]] = job
    if (
        len(pairs) != 27
        or any(len(rows) != 27 for rows in groups.values())
        or any(len(p) != 2 for p in pairs.values())
    ):
        raise ValueError("Expected the registered 27 matched pairs")
    matched = {}
    labels = {
        (True, True): "both",
        (True, False): "shell_only",
        (False, True): "search_only",
        (False, False): "neither",
    }
    for metric, classify in (
        ("correct_final", correct_final),
        ("wrong_final_citation", wrong_final),
    ):
        counts = dict.fromkeys(labels.values(), 0)
        for pair in pairs.values():
            label = labels[classify(pair["shell"]), classify(pair["search"])]
            counts[label] += 1
        matched[metric] = counts
    per_arm = {}
    for arm, rows in groups.items():
        summary = scores["per_arm"][arm]
        per_arm[arm] = {
            **{key: summary[key] for key in PUBLIC_METRICS},
            "jobs_with_a_successful_call": sum(
                j["usage"].get("successful_calls", 0) > 0 for j in rows
            ),
            "jobs_with_chatty_passages": sum(
                j["usage"].get("passages_returned", 0) > 0 for j in rows
            ),
            "median_elapsed_seconds": statistics.median(j["elapsed_seconds"] for j in rows),
            "provider_cost_usd": summary["usage"]["provider_cost_usd"],
        }
    return {
        "pooled": {key: scores["pooled"][key] for key in PUBLIC_METRICS},
        "per_arm": per_arm,
        "matched_pairs": matched,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("registered", type=Path)
    parser.add_argument("fence_audit", type=Path)
    args = parser.parse_args()
    primary = json.loads(args.registered.read_bytes())
    audit = json.loads(args.fence_audit.read_bytes())
    print(
        json.dumps(
            {
                "registered": reduce_report(primary),
                "exploratory_fence_audit": {
                    "eligible_receipts": audit["eligible_receipts"],
                    **reduce_report(audit),
                },
            },
            indent=2,
            allow_nan=False,
        )
    )
