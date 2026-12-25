"""Plan a bounded literature collection and resume it from corpus-local receipts."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing
from dataclasses import asdict, dataclass, replace
from itertools import zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from xml.etree.ElementTree import ParseError

from chatty.cli_json import EXIT_CONFIRMATION_REQUIRED, EXIT_OFFLINE, StructuredCLIError
from chatty.corpora.registry import (
    CorpusAlreadyExistsError,
    CorpusNotFoundError,
    CorpusReadOnlyError,
    CorpusRegistry,
    _write_json_atomic,
    open_readonly_db,
    validate_corpus_name,
)
from chatty.rag.background import read_job, start
from chatty.rag.indexing import _command
from chatty.rag.litkit_provider import database_path
from chatty.rag.models import is_offline_mode

SOURCES = ("europepmc", "pmc", "arxiv", "osti", "biorxiv", "medrxiv", "chemrxiv")
Paper = dict[str, Any]


@dataclass(frozen=True)
class Request:
    topic: str
    seeds: tuple[str, ...]
    sources: tuple[str, ...]
    expand: tuple[str, ...]
    depth: int
    max_papers: int
    reference_handle: str = ""

    @property
    def fingerprint(self) -> str:
        fields = asdict(self)
        if not self.reference_handle:
            del fields["reference_handle"]  # Retain existing saved collection keys.
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


def _aliases(paper: Paper) -> set[str]:
    keys = {f"{paper['source']}:{paper['id']}".casefold(), *paper.get("aliases", ())}
    for field in ("doi", "pmcid", "pmid"):
        if value := paper.get(field):
            keys.add(f"{field}:{value}".casefold())
    return keys


def _coalesce(papers: list[Paper]) -> list[Paper]:
    """Join records transitively when a catalog supplies both DOI and PMC identifiers."""
    parents: dict[str, str] = {}

    def root(key: str) -> str:
        while key != parents.setdefault(key, key):
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for paper in papers:
        aliases = _aliases(paper)
        first = root(next(iter(aliases)))
        for alias in aliases:
            parents[root(alias)] = first
    groups: dict[str, Paper] = {}
    for paper in papers:
        aliases = _aliases(paper)
        representative = groups.setdefault(root(next(iter(aliases))), dict(paper))
        representative["aliases"] = sorted(_aliases(representative) | aliases)
        for field in ("pmcid", "pmid", "doi", "title"):
            if not representative.get(field) and paper.get(field):
                representative[field] = paper[field]
    return list(groups.values())


def _indexed(workspace: Path) -> set[str]:
    db_path = database_path(workspace)
    keys: set[str] = set()
    if db_path.is_file():
        with closing(open_readonly_db(db_path)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(papers)")}
            for field in ("pmcid", "doi", "pmid"):
                if field in columns:
                    keys.update(
                        f"{field}:{row[0]}".casefold()
                        for row in db.execute(
                            f"SELECT {field} FROM papers WHERE {field} IS NOT NULL AND {field} != ''"
                        )
                    )
    for receipt in (workspace / "sources/receipts").glob("*.json"):
        record = json.loads(receipt.read_bytes())
        if (workspace / "sources/valid" / record["filename"]).is_file():
            keys.update(_aliases(record["paper"]))
    return keys


def _article(article: Any) -> Paper:
    from text_fetch.preview import europepmc_sample

    return {**europepmc_sample(article), "source": "europepmc"}


def _source_pages(
    source: str, topic: str, size: int, client: Any
) -> Iterator[tuple[int | None, list[Paper]]]:
    """Walk metadata pages without downloading a publication."""
    from text_fetch.preview import sample
    from text_fetch.query import SearchConfig

    search = SearchConfig(keywords=[topic], sources=[source])
    if source in {"europepmc", "biorxiv", "medrxiv"}:
        if source == "europepmc":
            query = f"({topic}) AND OPEN_ACCESS:Y AND IN_EPMC:Y"
        else:
            from text_fetch.biorxiv import BiorxivClient

            query = BiorxivClient(server=source).europepmc_query(topic, None, None)
        cursor: str | None = "*"
        while cursor:
            rows, following, matched = client.search(
                query, page_size=size, cursor=cursor, result_type="lite", raise_on_error=True
            )
            if source == "europepmc":
                papers = [_article(row) for row in rows if row.pmcid]
            else:
                papers = [
                    {**_article(row), "id": row.doi, "source": source} for row in rows if row.doi
                ]
            yield matched, papers
            if not rows or cursor == following:
                return
            cursor = following
    elif source == "arxiv":
        from text_fetch.arxiv import ArxivClient

        arxiv = ArxivClient()
        offset = 0
        while offset < arxiv.RESULT_WINDOW:
            rows, received, total = arxiv._search_page(
                search.to_arxiv_query(), offset, min(size, arxiv.RESULT_WINDOW - offset)
            )
            yield (
                total,
                [
                    sample(row.arxiv_id, title=row.title, doi=row.doi, date=row.published)
                    for row in rows
                ],
            )
            offset += received
            if not received or (total is not None and offset >= total):
                return
    elif source == "osti":
        from text_fetch.osti import OstiClient

        osti = OstiClient()
        params = osti.search_params(topic, None, None, None, None)
        page, received = 1, 0
        while True:
            rows, total = osti._search_page(params, page, size)
            papers = []
            for row in rows:
                record = osti.parse_record(row)
                papers.append(
                    sample(
                        record.osti_id,
                        title=record.title,
                        doi=record.doi,
                        date=record.publication_date,
                    )
                )
            yield total, papers
            received += len(rows)
            if not rows or received >= total:
                return
            page += 1
    elif source == "chemrxiv":
        from text_fetch.chemrxiv import ChemrxivClient

        chem = ChemrxivClient()
        cursor = "*"
        previous: list[str] = []
        received = 0
        while cursor:
            rows, total, following = chem._search_page(topic, None, None, None, size, cursor=cursor)
            identifiers = [str(row.get("DOI")) for row in rows]
            if identifiers and identifiers == previous:
                raise RuntimeError("Crossref repeated a metadata page.")
            previous = identifiers
            yield (
                total,
                [
                    sample(
                        article.item_id,
                        title=article.title,
                        doi=article.doi,
                        date=article.published_date,
                    )
                    for row in rows
                    if (article := chem._parse_item(row))
                ],
            )
            received += len(rows)
            if not rows or received >= total:
                return
            cursor = following
    else:
        from text_fetch.config import get_ncbi_api_key, get_ncbi_email, load_config
        from text_fetch.ncbi import NCBIClient

        config = load_config()
        with NCBIClient(
            email=get_ncbi_email(config=config), api_key=get_ncbi_api_key(config=config)
        ) as ncbi:
            seen: set[str] = set()
            limit = size
            while True:
                ids, total = ncbi.search_pubmed(
                    f"({search.to_pubmed_query()}) AND pmc[sb]", max_results=limit
                )
                new = [uid for uid in ids if uid not in seen]
                if not new:
                    yield total, []
                    return
                for start in range(0, len(new), 100):
                    records = ncbi.summarize_pubmed(new[start : start + 100])
                    yield (
                        total,
                        [
                            sample(
                                row["pmcid"],
                                pmcid=row["pmcid"],
                                pmid=row["pmid"],
                                doi=row["doi"],
                                title=row["title"],
                                date=row["date"],
                            )
                            for row in records
                            if row["pmcid"]
                        ],
                    )
                seen.update(ids)
                if len(ids) >= total:
                    return
                limit *= 2


def _source_matches(
    source: str, topic: str, window: int, client: Any, known: set[str]
) -> tuple[int | None, list[Paper]]:
    # Cap new publications after deduplication. Retain a bounded set of existing
    # seeds so expansion can start from an article that is already indexed.
    existing: list[Paper] = []
    fresh: list[Paper] = []
    seen: set[str] = set()
    total: int | None = 0
    for total, papers in _source_pages(source, topic, min(100, window), client):
        for item in papers:
            paper = {**item, "source": source}
            aliases = _aliases(paper)
            if not aliases.isdisjoint(seen):
                continue
            seen.update(aliases)
            if aliases.isdisjoint(known):
                fresh.append(paper)
            elif len(existing) < window:
                existing.append(paper)
            if len(fresh) == window:
                return total, existing + fresh
    return total, existing + fresh


def _neighbors(client: Any, seed: Paper, direction: str, limit: int) -> Iterator[Paper]:
    from text_fetch.common import normalize_pmcid

    pmcid = seed.get("pmcid")
    pmid = seed.get("pmid")
    if not (pmcid or pmid):
        return
    origin, identifier = ("MED", pmid) if pmid else ("PMC", pmcid)
    walk = client.get_references if direction == "references" else client.get_citations
    size = min(100, max(10, limit))
    page = 1
    received = 0
    last: list[tuple[Any, Any]] = []
    while True:
        links, total = walk(origin, identifier, page=page, page_size=size)
        if client.last_error:
            raise RuntimeError(f"Europe PMC could not read {direction}: {client.last_error}")
        ids = [(row.get("source"), row.get("id")) for row in links]
        if ids and ids == last:
            raise RuntimeError(f"Europe PMC repeated a {direction} page for {identifier}.")
        last = ids
        pmids = [
            str(row["id"])
            for row in links
            if row.get("source") == "MED" and row.get("id") and not row.get("pmcid")
        ]
        by_pmid, failed = client.lookup_pmids(pmids) if pmids else ({}, [])
        if failed:
            raise RuntimeError(
                f"Europe PMC could not resolve {len(failed)} linked PMID(s). Retry the collection."
            )
        for row in links:
            article = by_pmid.get(str(row.get("id")))
            if article and article.pmcid:
                yield _article(article)
            elif candidate := row.get("pmcid") or (
                row.get("id") if row.get("source") == "PMC" else None
            ):
                pmcid = normalize_pmcid(str(candidate))
                yield {
                    "source": "europepmc",
                    "id": pmcid,
                    "pmcid": pmcid,
                    "title": row.get("title"),
                    "doi": row.get("doi"),
                }
            elif row.get("id") and row.get("source"):
                source_id = str(row["id"])
                handle = (
                    f"pmid:{source_id}"
                    if row["source"] == "MED"
                    else f"{row['source']}:{source_id}"
                )
                yield {"source": "europepmc", "id": handle, "title": row.get("title")}
        received += len(links)
        if (total is not None and received >= total) or (total is None and len(links) < size):
            return
        if not links:
            raise RuntimeError(f"Incomplete {direction} list for {identifier}.")
        page += 1


def _resolve_reference(client: Any, ref: Paper) -> tuple[str, Paper | None]:
    from chatty.corpora.citations import _identifiers

    expected = dict(key.split(":", 1) for key in _identifiers(ref))
    terms = []
    for key, value in expected.items():
        if key == "pmcid" and re.fullmatch(r"PMC[0-9]+", value, re.I):
            terms.append(f"PMCID:{value}")
        elif key == "pmid" and re.fullmatch(r"[0-9]+", value):
            terms.append(f"(EXT_ID:{value} AND SRC:MED)")
        elif key == "doi" and re.fullmatch(r'10\.[0-9]+/[^\s"\\]+', value, re.I):
            terms.append(f'DOI:"{value}"')
    if not terms:
        return "unresolvable", None
    rows, _, count = client.search(" OR ".join(terms), page_size=10, raise_on_error=True)
    if count > len(rows):
        return "ambiguous", None
    candidates: list[Paper] = []
    identities: list[set[str]] = []
    pmcids: set[str] = set()
    pmids: set[str] = set()
    for row in rows:
        comparisons = [
            str(getattr(row, key)).casefold() == value.casefold()
            for key, value in expected.items()
            if getattr(row, key, None)
        ]
        if comparisons and not all(comparisons):
            return "ambiguous", None
        if not comparisons:
            return "unresolvable", None
        keys = {f"{row.source}:{row.id}".casefold()}
        if row.pmid:
            pmids.add(str(row.pmid))
            keys.add(f"pmid:{row.pmid}")
        pmcid = (row.pmcid or "").upper()
        if pmcid and not re.fullmatch(r"PMC[0-9]+", pmcid):
            return "unresolvable", None
        if pmcid:
            pmcids.add(pmcid)
            keys.add(f"pmcid:{pmcid}")
            if row.has_full_text or row.is_open_access:
                candidates.append(_article(row))
        groups = [group for group in identities if group.isdisjoint(keys)]
        identities = groups + [keys.union(*(g for g in identities if not g.isdisjoint(keys)))]
    if len(identities) > 1 or len(pmcids) > 1 or len(pmids) > 1:
        return "ambiguous", None
    if not candidates:
        return "unresolvable", None
    return "selected", candidates[0]


def _reference_plan(
    listing: dict[str, Any], request: Request, known: set[str], client: Any
) -> dict[str, Any]:
    papers: list[Paper] = []
    skipped: dict[str, int] = {}
    seen = set(known)
    selected_by_key: dict[str, Paper] = {}
    for pos, ref in enumerate(listing["references"]):
        reason = ref["resolution"]
        if reason == "missing" and len(papers) >= request.max_papers:
            reason = "over_budget"
        elif reason == "missing":
            reason, paper = _resolve_reference(client, ref)
            if paper is not None:
                key = f"pmcid:{paper['pmcid']}".casefold()
                if key not in seen:
                    paper["source_references"] = [pos]
                    selected_by_key[key] = paper
                    papers.append(paper)
                    seen.add(key)
                    continue
                if key in selected_by_key:
                    selected_by_key[key]["source_references"].append(pos)
                reason = "already_selected_or_present"
        skipped[reason] = skipped.get(reason, 0) + 1
    return {
        "matched_by_source": {"europepmc": len(papers)},
        "selected": len(papers),
        "from_expansion": 0,
        "papers": papers,
        "edges": [],
        "reference_summary": {
            "handle": request.reference_handle,
            "bibliography": listing["bibliography"],
            "total": listing["total"],
            "skipped": skipped,
        },
    }


def plan(
    request: Request, known: set[str], listing: dict[str, Any] | None = None
) -> dict[str, Any]:
    from text_fetch.europepmc import EuropePMCClient
    from text_fetch.ncbi import NCBIError

    client = EuropePMCClient()
    counts: dict[str, int | None] = {}
    groups = []
    selected: list[Paper] = []
    seeds: list[Paper] = []
    edges: list[dict[str, str]] = []
    seen = set(known)
    try:
        if request.reference_handle:
            if listing is None:
                raise ValueError("Fetching references requires an existing corpus.")
            return _reference_plan(listing, request, known, client)
        if request.seeds:
            hits = []
            for identifier in request.seeds:
                article = client.get_by_pmcid(identifier)
                if client.last_error:
                    raise RuntimeError(f"Europe PMC seed lookup failed: {client.last_error}")
                if article and article.pmcid:
                    hits.append(_article(article))
            counts["europepmc"] = len(hits)
            groups.append(hits)
        else:
            for source in request.sources:
                matched, hits = _source_matches(
                    source, request.topic, request.max_papers, client, known
                )
                counts[source] = matched
                groups.append(hits)
        seed_limit = (
            (request.max_papers + 1) // 2
            if request.expand and request.topic
            else request.max_papers
        )
        candidates = _coalesce([p for group in zip_longest(*groups) for p in group if p])
        for paper in candidates:
            if len(selected) >= seed_limit:
                break
            seeds.append(paper)
            if seen.isdisjoint(_aliases(paper)):
                selected.append(paper)
                seen.update(_aliases(paper))
        initial = len(selected)
        queue = deque((seed, 0) for seed in seeds)
        walked: set[str] = set()
        while request.expand and queue and len(selected) < request.max_papers:
            parent, level = queue.popleft()
            key = str(parent.get("pmcid") or "")
            if not key or key in walked or level >= request.depth:
                continue
            walked.add(key)
            for direction in request.expand:
                for paper in _neighbors(client, parent, direction, request.max_papers):
                    target = str(paper.get("pmcid") or paper["id"])
                    citing, cited = (key, target) if direction == "references" else (target, key)
                    edges.append({"citing": citing, "cited": cited})
                    if not paper.get("pmcid"):
                        continue
                    if seen.isdisjoint(_aliases(paper)):
                        selected.append({**paper, "via": "expansion"})
                    seen.update(_aliases(paper))
                    queue.append((paper, level + 1))
                    if len(selected) == request.max_papers:
                        break
                if len(selected) == request.max_papers:
                    break
        expanded = len(selected) - initial
        for paper in candidates:
            if len(selected) == request.max_papers:
                break
            if seen.isdisjoint(_aliases(paper)):
                selected.append(paper)
                seen.update(_aliases(paper))
        return {
            "matched_by_source": counts,
            "selected": len(selected),
            "from_expansion": expanded,
            "papers": selected,
            "edges": edges,
        }
    except (ParseError, NCBIError) as exc:
        raise StructuredCLIError("source_error", f"Could not read source metadata: {exc}") from exc
    finally:
        client.session.close()


def _download(paper: Paper, target: Path) -> Path:
    from text_fetch.europepmc import EuropePMCClient
    from text_fetch.pmc import save_pmc_article

    source, identifier = paper["source"], paper["id"]
    if source in {"europepmc", "pmc"}:
        client = EuropePMCClient()
        try:
            xml = client.get_full_text_xml(paper["pmcid"])
            if not xml:
                raise RuntimeError(
                    f"Full text unavailable for {identifier}: {client.last_error or 'no JATS'}"
                )
            path, _, _ = save_pmc_article(str(paper["pmcid"]), xml, target)
        finally:
            client.session.close()
        if path and Path(path).parent == target / "valid":
            return Path(path)
    else:
        selectors = {
            "arxiv": ("--query", f'id:"{identifier}"'),
            "osti": ("--osti-id", identifier),
            "chemrxiv": ("--item-id", identifier),
            "biorxiv": ("--doi", paper.get("doi")),
            "medrxiv": ("--doi", paper.get("doi")),
        }
        run = subprocess.run(
            [
                _command("text-fetch"),
                source,
                "fetch",
                *selectors[source],
                "--max-papers",
                "1",
                "--out",
                str(target),
                "--yes",
                "--json",
            ],
            capture_output=True,
            encoding="utf-8",
        )
        if run.returncode:
            raise RuntimeError(
                f"text-fetch {source} failed for {identifier}: {run.stderr.strip()[-2000:]}"
            )
        files = list((target / "valid").glob("*.xml"))
        if len(files) == 1:
            return files[0]
    raise RuntimeError(f"No validated JATS article for {source} {identifier}.")


def _acquire(workspace: Path, paper: Paper) -> None:
    source_dir = workspace / "sources"
    key = hashlib.sha256(f"{paper['source']}:{paper['id']}".encode()).hexdigest()
    receipt = source_dir / "receipts" / f"{key}.json"
    valid = source_dir / "valid"
    valid.mkdir(mode=0o700, parents=True, exist_ok=True)
    filename = f"{key}.xml"
    # An interrupted process may already have atomically published this paper.
    if not (valid / filename).is_file():
        with TemporaryDirectory(dir=source_dir) as tmp:
            path = _download(paper, Path(tmp))
            path.replace(valid / filename)
    _write_json_atomic(receipt, {"paper": paper, "filename": filename})


def collect(
    registry: CorpusRegistry,
    name: str,
    request: Request,
    *,
    create: bool,
    description: str,
    dry_run: bool,
    yes: bool,
    report: Callable[[str], None],
) -> dict[str, Any]:
    if is_offline_mode() or os.environ.get("TEXT_FETCH_OFFLINE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        raise StructuredCLIError(
            "offline_mode",
            "Literature collection needs online source metadata.",
            exit_code=EXIT_OFFLINE,
        )
    validate_corpus_name(name)
    if not yes and not dry_run:
        raise StructuredCLIError(
            "confirmation_required",
            "Preview with --dry-run, then pass --yes to fetch and index.",
            exit_code=EXIT_CONFIRMATION_REQUIRED,
        )
    from text_fetch.common import normalize_pmcid

    if sum(map(bool, (request.topic, request.seeds, request.reference_handle))) != 1:
        raise ValueError("Supply either --topic or one or more --seed PMC IDs.")
    if any(source not in SOURCES for source in request.sources) or not request.sources:
        raise ValueError(f"Choose --sources from {', '.join(SOURCES)}.")
    if request.seeds and request.sources != ("europepmc",):
        raise ValueError("Explicit PMC seeds use --sources europepmc.")
    if set(request.expand) - {"citations", "references"}:
        raise ValueError("Choose --expand references,citations.")
    request = replace(
        request, seeds=tuple(dict.fromkeys(normalize_pmcid(seed) for seed in request.seeds))
    )
    from chatty.hpc import collection_submission, collection_ticket, profile

    site = profile()
    operation = request.fingerprint
    planned_workspace = registry.corpora_dir / name

    def describe(data: dict[str, Any]) -> dict[str, Any]:
        return {
            "corpus": name,
            "max_papers": request.max_papers,
            "operation": operation,
            **(
                {
                    "index_plan": collection_submission(
                        site, planned_workspace, operation, dry_run=True
                    )
                }
                if dry_run and site.executor == "slurm"
                else {}
            ),
            "dry_run": dry_run,
            **(
                {"reference_summary": data["reference_summary"]}
                if "reference_summary" in data
                else {}
            ),
            "matched_by_source": data["matched_by_source"],
            "would_download": data["selected"],
            "from_expansion": data["from_expansion"],
            "samples": data["papers"][:10],
        }

    with ExitStack() as locks:
        if not dry_run:
            locks.enter_context(registry.collection_lock(name))
        try:
            record = registry.get(name)
        except CorpusNotFoundError:
            if not create:
                raise
            record = None
        if record:
            planned_workspace = record.path
        if record and not record.path.is_dir():
            raise CorpusNotFoundError(
                f"The directory for {name!r} is missing: {record.path}",
                corpus=name,
                path=record.path,
            )
        if record and record.read_only:
            raise CorpusReadOnlyError(name)
        if record and create and record.provenance.get("initial_collection") != operation:
            raise CorpusAlreadyExistsError(name)

        if record is None and dry_run:
            return describe(plan(request, set()))
        if record is None:
            record = registry.create(
                name, description=description, provenance={"initial_collection": operation}
            )
        workspace = record.path
        source_dir = workspace / "sources"
        if not dry_run and not record.managed:
            from filelock import FileLock, Timeout

            # A writable attachment may alias a managed corpus under another name.
            if (workspace / "corpus.json").is_file():
                locks.enter_context(
                    CorpusRegistry(workspace.parent).collection_lock(workspace.name)
                )
            source_dir.mkdir(mode=0o700, exist_ok=True)
            try:
                locks.enter_context(FileLock(source_dir / ".collection.lock", timeout=0))
            except Timeout as exc:
                raise StructuredCLIError(
                    "collection_in_progress",
                    f"Another attachment is collecting into {workspace}.",
                    exit_code=5,
                ) from exc
        listing = None
        if request.reference_handle:
            from chatty.corpora.citations import references

            # Check even a saved passage before resuming its downloads. Fingerprint
            # the bibliography independently of whether its targets have since arrived.
            listing = references(
                workspace, request.reference_handle, missing=False, limit=sys.maxsize, offset=0
            )
            provenance = [
                {
                    k: v
                    for k, v in ref.items()
                    if k not in {"paper_handle", "resolution", "in_corpus", "retracted"}
                }
                for ref in listing["references"]
            ]
            operation = hashlib.sha256(
                json.dumps([operation, provenance], sort_keys=True).encode()
            ).hexdigest()
        path = source_dir / "plans" / f"{operation}.json"
        data = json.loads(path.read_bytes()) if path.exists() else {}
        known = _indexed(workspace)
        previous = read_job(workspace)
        ticket = collection_ticket(workspace) if site.executor == "slurm" else {}
        held_retry = bool(
            ticket and not ticket.get("released") and ticket.get("operation") == operation
        )
        active = previous.get("state") in {"importing", "building"}
        if active and not dry_run and previous.get("executor") == "slurm" and not held_retry:
            if previous.get("operation") == operation and data:
                status = registry.status(name)
                return {
                    **describe(data),
                    "downloaded": 0,
                    "papers": status.papers_total,
                    "modes": status.modes,
                    "workspace": str(workspace),
                    "index_job": previous,
                }
            raise StructuredCLIError(
                "index_in_progress",
                "Wait for the active cluster index job.",
                exit_code=5,
                details={"job_id": previous.get("job_id")},
            )
        if not data or (data.get("complete") and not create):
            data = plan(request, known, listing)
            data.update(request=asdict(request), complete=False, run_id=uuid.uuid4().hex)
            if not dry_run:
                _write_json_atomic(path, data)
        if listing is not None:
            still_missing = {
                i for i, ref in enumerate(listing["references"]) if ref["resolution"] == "missing"
            }
            for paper in data["papers"]:
                positions = paper.get("source_references", ())
                if positions and still_missing.isdisjoint(positions):
                    reason = listing["references"][positions[0]]["resolution"]
                    skipped = data["reference_summary"]["skipped"]
                    skipped[reason] = skipped.get(reason, 0) + 1
            pending = [
                p
                for p in data["papers"]
                if f"pmcid:{p['pmcid']}".casefold() not in known
                and not still_missing.isdisjoint(p.get("source_references", ()))
            ]
        else:
            pending = [p for p in data["papers"] if known.isdisjoint(_aliases(p))]
        if dry_run:
            return {
                **describe(data),
                "would_download": len(pending),
                "from_expansion": sum(p.get("via") == "expansion" for p in pending),
                "samples": pending[:10],
            }
        if not data["complete"]:
            for position, paper in enumerate(pending, 1):
                report(f"Collecting {position}/{len(pending)}: {paper['id']}")
                _acquire(workspace, paper)
        previous = read_job(workspace)
        resume_vectors = (
            previous.get("exact_ready") or previous.get("executor") == "slurm"
        ) and previous.get("state") in {"failed", "interrupted"}
        index_job = None
        if ((data["papers"] and not data["complete"]) or held_retry or resume_vectors) and any(
            (source_dir / "valid").glob("*.xml")
        ):
            report("Indexing validated JATS articles.")
            if site.executor == "slurm":
                if (
                    previous.get("state") in {"importing", "building"}
                    and previous.get("executor") == "local"
                ):
                    raise StructuredCLIError(
                        "index_in_progress",
                        "Wait for the local index job before submitting to SLURM.",
                        exit_code=5,
                    )
                index_job = collection_submission(site, workspace, operation, dry_run=False)
            else:
                start(
                    source_dir / "valid",
                    workspace,
                    pdf_backend=None,
                    ocr_engine=None,
                    update=True,
                    jats=True,
                )
        if not data["complete"]:
            data["complete"] = True
            _write_json_atomic(source_dir / "history" / f"{data['run_id']}.json", data)
            _write_json_atomic(path, data)
        status = registry.status(name)
        return {
            **describe(data),
            **({"index_job": index_job} if index_job else {}),
            "downloaded": len(pending),
            "papers": status.papers_total,
            "modes": status.modes,
            "workspace": str(workspace),
        }
