"""Reduce independently graded private laptop receipts to arm and matched-pair aggregates."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from laptop_grading import accepted_requests, checked_refs, collect
from laptop_study import SPEC, Record


def check_decisions(cases: Record, decisions: Record) -> None:
    if set(decisions) != set(cases):
        raise ValueError("Decisions must cover exactly the blinded cases")
    for key, item in cases.items():
        d = decisions[key]
        if (
            not isinstance(d.get("reason"), str)
            or not d["reason"].strip()
            or type(d.get("complete")) is not bool
            or type(d.get("correct_abstention")) is not bool
            or not isinstance(d.get("claims"), list)
            or len(d["claims"]) != len(item["claims"])
            or any(
                type(c.get(k)) is not bool
                for c in d["claims"]
                for k in ("resolvable", "quote_in_source", "supported")
            )
        ):
            raise ValueError("Incomplete blinded decision")
        if (
            d["correct_abstention"]
            and (
                item["claims"] or not item["absence_sources"] or not item["evidence_for_abstention"]
            )
            or d["complete"]
            and (
                not item["requirements"]
                or not item["claims"]
                or not all(
                    all(c[k] for k in ("resolvable", "quote_in_source", "supported"))
                    for c in d["claims"]
                )
            )
        ):
            raise ValueError("Inconsistent factual or abstention decision")


def is_retrieval(call: Record) -> bool:
    args = call.get("args", [])
    options = args[: args.index("--")] if "--" in args else args
    return bool(
        call.get("tool") == "chatty" and args and args[0] == "retrieve" and "--help" not in options
    )


def summarize_arm(
    study: str, rows: list[Record], cases: Record, grades: Record
) -> tuple[Record, list[bool]]:
    counts: Counter[str] = Counter()
    status: Counter[str] = Counter()
    first: Counter[str] = Counter()
    routes: Counter[str] = Counter()
    elapsed: list[float] = []
    verified_times: list[float] = []
    finals = []
    for row in rows:
        r, events, key = row["result"], row["events"], row["key"]
        status[r["status"]] += 1
        d = grades.get(key)
        valid = (
            isinstance(r.get("answer"), dict)
            and "error" not in r["answer"]
            and r["status"] == "completed"
        )
        counts["valid"] += valid
        if study == "choice":
            recovered = row.get("recovered_quote_fields", 0)
            counts["audited_claims_with_alternate_quote_field"] += recovered
            counts["jobs_with_alternate_quote_field"] += bool(recovered)
        claims = d["claims"] if d else []
        counts["claims"] += len(claims)
        counts["jobs_with_claims"] += bool(claims)
        counts["claims_audited_from_invalid_answers"] += len(claims) if not valid else 0
        counts["jobs_with_audited_invalid_answer"] += bool(claims and not valid)
        for field in ("resolvable", "quote_in_source", "supported"):
            counts[field] += sum(c[field] for c in claims)
        wrong = sum(
            not all(c[k] for k in ("resolvable", "quote_in_source", "supported")) for c in claims
        )
        counts["wrong_citation_claims"] += wrong
        counts["wrong_citation_jobs"] += wrong > 0
        counts["abstentions"] += bool(valid and d and not cases[key]["claims"])
        verified = bool(valid and d and (d["complete"] or d["correct_abstention"]))
        counts["factual_finals"] += bool(valid and d and d["complete"])
        counts["verified_abstentions"] += bool(valid and d and d["correct_abstention"])
        counts["verified_finals"] += verified
        finals.append(verified)
        if r.get("elapsed") is not None:
            elapsed.append(r["elapsed"])
        if verified:
            verified_times.append(r["elapsed"] if study == "fixed" else r["receipt_seconds"])
        for field in (
            "input_tokens",
            "output_tokens",
            "provider_requests",
            "requests_with_reported_usage",
            "http_or_transport_errors",
        ):
            counts[field] += r.get(field, 0)
        timeout = (
            r["status"] == "timeout"
            or "timeout" in str(r.get("error", "")).lower()
            or any("timeout" in e.get("transport_error", "").lower() for e in events)
        )
        counts["jobs_with_timeout"] += timeout
        if study == "fixed":
            requests = accepted_requests(events)
            corrections = sum(
                bool(json.loads(req["messages"][-1]["content"]).get("correction"))
                for req in requests
            )
            counts["generated_corrections"] += corrections
            counts["jobs_with_generated_correction"] += bool(corrections)
            counts["jobs_with_repeated_http_request"] += r.get("provider_requests", 0) > 1
        else:
            choice = r.get("first_choice") or "unobserved"
            first[
                choice
                if choice in ("unobserved", "no_action", "shell", "retrieve", "answer")
                or (choice == "read_source" and r.get("inspect_sources"))
                else "invalid"
            ] += 1
            actions = r.get("actions", [])
            native = [a for a in actions if a["tool"] == "retrieve"]
            cli = r.get("cli", {})
            shell = [c for c in cli.get("calls", []) if is_retrieval(c)]
            routes["shell_telemetry_missing_jobs"] += not bool(cli)
            routes["native_attempts"] += len(native)
            routes["native_successes"] += sum(a["success"] for a in native)
            routes["shell_retrieve_attempts"] += len(shell)
            routes["shell_retrieve_successes"] += sum(c["exit"] == 0 for c in shell)
            routes["native_attempt_jobs"] += bool(native)
            routes["native_success_jobs"] += any(a["success"] for a in native)
            routes["shell_retrieve_attempt_jobs"] += bool(shell)
            routes["shell_retrieve_success_jobs"] += any(c["exit"] == 0 for c in shell)
            routes["any_retrieve_attempt_jobs"] += bool(shell or native)
            success = any(a["success"] for a in native) or any(c["exit"] == 0 for c in shell)
            routes["any_retrieve_success_jobs"] += success
            routes["verified_among_successful_retrieval_jobs"] += success and verified
            routes["jobs_with_failed_action"] += any(not a["success"] for a in actions)
            routes["jobs_without_recorded_action_attempts"] += not bool(actions)
            routes_offered = ["shell", "retrieve"]
            if r.get("inspect_sources"):
                inspections = [a for a in actions if a["tool"] == "read_source"]
                routes["source_inspection_attempt_jobs"] += bool(inspections)
                routes["source_inspection_success_jobs"] += any(a["success"] for a in inspections)
                routes_offered.append("read_source")
            for route in routes_offered:
                shown = [a for a in actions if a["tool"] == route and a.get("shown")]
                displays = [h for a in shown for h in a.get("shown_handles", [])]
                routes[f"{route}_jobs_with_displayed_passages"] += bool(displays)
                routes[f"{route}_identifiable_passage_displays"] += len(displays)
                if route == "shell":
                    routes["shell_jobs_with_output_without_identifiable_passages"] += any(
                        a.get("success") and not a.get("shown_handles") for a in shown
                    )
    summary: Record = {
        "planned": len(rows),
        "counts": dict(counts),
        "terminal_status": dict(status),
        "elapsed_jobs": len(elapsed),
        "median_total_seconds": statistics.median(elapsed) if elapsed else None,
        "median_seconds_to_verified_final": statistics.median(verified_times)
        if verified_times
        else None,
        "wrong_citation_claim_rate": counts["wrong_citation_claims"] / counts["claims"]
        if counts["claims"]
        else None,
        "wrong_citation_job_rate": counts["wrong_citation_jobs"] / len(rows) if rows else None,
    }
    if study == "choice":
        summary.update(first_choice=dict(first), retrieval=dict(routes))
        current = [row["result"] for row in rows if row["result"].get("choice_protocol")]
        if current:
            summary["research_clarifications"] = sum("clarification_reason" in r for r in current)
            summary["synthesis_reasons"] = dict(
                Counter(r["final_reason"] for r in current if "final_reason" in r)
            )
            summary["terminal_reasons"] = dict(
                Counter(r.get("terminal_reason", r["status"]) for r in current)
            )
            for field in ("reported_reasoning_tokens", "requests_reporting_reasoning_tokens"):
                summary[field] = sum(r[field] for r in current if field in r)
    return summary, finals


def reduce(study: str, rows: list[Record], cases: Record, grades: Record) -> Record:
    check_decisions(cases, grades)
    summary: Record = {}
    arms = ("stock", "candidate") if study == "fixed" else ("shell", "mcp")
    for model in SPEC["models"]:
        outcomes: dict[str, dict[tuple[str, int], bool]] = {}
        bucket: Record = {}
        for arm in arms:
            group = [r for r in rows if r["job"]["model"] == model and r["job"]["arm"] == arm]
            bucket[arm], finals = summarize_arm(study, group, cases, grades)
            outcomes[arm] = {
                (r["job"]["task"], r["job"]["rep"]): outcome
                for r, outcome in zip(group, finals, strict=True)
            }
            if len(outcomes[arm]) != len(group):
                raise ValueError("Duplicate matched observation")
        a, b = arms
        if outcomes[a].keys() != outcomes[b].keys():
            raise ValueError("Unmatched planned observations")
        pairs = {"both": 0, a + "_only": 0, b + "_only": 0, "neither": 0}
        for k, ok in outcomes[a].items():
            other = outcomes[b][k]
            label = (
                ("both" if other else a + "_only") if ok else (b + "_only" if other else "neither")
            )
            pairs[label] += 1
        bucket["paired_verified_finals"] = pairs
        summary[model] = bucket
    report: Record = {"study": study, "usd": 0, "models": summary}
    if study == "choice":
        protocols = {
            row["result"].get("choice_protocol", "historical")
            for row in rows
            if row["result"].get("status") != "missing"
        }
        if len(protocols) > 1:
            raise ValueError("Cannot pool jobs from different choice worker protocols")
        if protocols and protocols != {"historical"}:
            report["choice_protocol"] = protocols.pop()
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--recover-quote-aliases",
        action="store_true",
        help="Use decisions from the supplementary quote-alias audit.",
    )
    p.add_argument("--study", choices=["choice", "fixed"], required=True)
    for name in ("run", "references", "decisions"):
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    cases, rows = collect(
        args.study,
        args.run,
        checked_refs(args.references),
        recover_aliases=args.recover_quote_aliases,
    )
    grades: dict[str, Any] = json.loads(args.decisions.read_bytes())
    result = reduce(args.study, rows, cases, grades)
    if args.study == "choice":
        result["citation_scoring"] = (
            "supplementary_quote_alias_audit"
            if args.recover_quote_aliases
            else "strict_quote_field"
        )
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
