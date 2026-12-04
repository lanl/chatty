"""LitKit operations for an isolated CLI child or a warm worker pinned to one corpus."""

from __future__ import annotations

import json
import os
import sys
from itertools import zip_longest
from typing import Any


def _to_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def read_chunks(conn: Any, chunk_ids: list[int]) -> list[dict[str, Any]]:
    from litkit.cli import get_chunks

    # get_chunks returns the available rows in the order requested.
    chunks_data = get_chunks(conn, chunk_ids)
    chunks = []
    for i, chunk_data in enumerate(chunks_data):
        if isinstance(chunk_data, dict):
            chunk_id = chunk_data.get("id", chunk_ids[i] if i < len(chunk_ids) else 0)
            paper_id = chunk_data.get("paper_id")
            chunk_ord = chunk_data.get("ord")
            text = chunk_data.get("text", "")
            paper_title = chunk_data.get("paper_title", chunk_data.get("title", ""))
            pmid = chunk_data.get("pmid")
            pmcid = chunk_data.get("pmcid")
            source_path = chunk_data.get("source_path")
            page = chunk_data.get("page")
            section = chunk_data.get("section")
            doi = chunk_data.get("doi")
            year = chunk_data.get("year")
            authors = chunk_data.get("authors")
            journal = chunk_data.get("journal")
            doc_id = chunk_data.get("doc_id")
        else:
            chunk_id = getattr(chunk_data, "id", chunk_ids[i] if i < len(chunk_ids) else 0)
            paper_id = getattr(chunk_data, "paper_id", None)
            chunk_ord = getattr(chunk_data, "ord", None)
            text = getattr(chunk_data, "text", "")
            paper_title = getattr(chunk_data, "paper_title", getattr(chunk_data, "title", ""))
            pmid = getattr(chunk_data, "pmid", None)
            pmcid = getattr(chunk_data, "pmcid", None)
            source_path = getattr(chunk_data, "source_path", None)
            page = getattr(chunk_data, "page", None)
            section = getattr(chunk_data, "section", None)
            doi = getattr(chunk_data, "doi", None)
            year = getattr(chunk_data, "year", None)
            authors = getattr(chunk_data, "authors", None)
            journal = getattr(chunk_data, "journal", None)
            doc_id = getattr(chunk_data, "doc_id", None)

        chunks.append(
            {
                "chunk_id": _to_int(chunk_id) or 0,
                "paper_id": _to_int(paper_id),
                "chunk_ord": _to_int(chunk_ord),
                "text": str(text),
                "paper_title": str(paper_title),
                "pmid": str(pmid) if pmid else None,
                "pmcid": str(pmcid) if pmcid else None,
                "source_path": source_path,
                "page": _to_int(page),
                "section": str(section) if section else None,
                "doi": str(doi) if doi else None,
                "year": _to_int(year),
                "authors": str(authors) if authors else None,
                "journal": str(journal) if journal else None,
                "doc_id": str(doc_id) if doc_id else None,
            }
        )

    return chunks


class Engine:
    def __init__(self, workspace: str, db_path: str, *, keep_models: bool) -> None:
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        os.environ["LITKIT_WORKSPACE"] = workspace
        from litkit.cli import deps, get_runtime

        get_runtime()
        self.resources = deps()
        self.db_path = db_path
        self.keep_models = keep_models
        self.paper_model: Any = None
        self.chunk_model: Any = None

    def query(self, request: dict[str, Any], top_papers: int, top_chunks: int) -> dict[str, Any]:
        from litkit.cli import shortlist_papers

        queries = request["queries"]
        if request.get("paper_ids"):
            shortlists = [request["paper_ids"]] * len(queries)
        else:
            if self.paper_model is None:
                self.paper_model, _ = self.resources.make_paper_embedder()
            shortlists = [
                [int(i) for i in shortlist_papers(q, top_papers, embedder=self.paper_model)]
                for q in queries
            ]
            if not self.keep_models:
                self.paper_model = None
        paper_ids = list(dict.fromkeys(i for group in shortlists for i in group))
        if request.get("papers_only"):
            return {"paper_ids": paper_ids}

        rankings = []
        if paper_ids:
            from litkit.cli import search_chunks_constrained
            from litkit.db import connect_db

            if self.chunk_model is None:
                self.chunk_model, _ = self.resources.make_chunk_embedder()
            conn = connect_db(self.db_path)
            try:
                for query, shortlist in zip(queries, shortlists, strict=True):
                    chunks = []
                    if shortlist:
                        ids, _ = search_chunks_constrained(
                            query, shortlist, top_chunks, embedder=self.chunk_model
                        )
                        chunks = read_chunks(conn, ids)
                    rankings.append(chunks)
            finally:
                if conn is not None:
                    conn.close()
        else:
            rankings = [[] for _ in queries]
        if request.get("separate"):
            return {
                "results": [
                    _result([chunks], ids) for chunks, ids in zip(rankings, shortlists, strict=True)
                ]
            }
        return _result(rankings, paper_ids)


def _result(rankings: list[list[dict[str, Any]]], ids: list[int]) -> dict[str, Any]:
    unique: dict[int, dict[str, Any]] = {}
    for hits in zip_longest(*rankings):
        for chunk in hits:
            if chunk is not None:
                unique.setdefault(chunk["chunk_id"], chunk)
    return {"chunks": list(unique.values()), "paper_ids": list(dict.fromkeys(ids))}


if __name__ == "__main__":
    try:
        engine = Engine(sys.argv[1], sys.argv[2], keep_models=False)
        print(json.dumps(engine.query(json.load(sys.stdin), int(sys.argv[3]), int(sys.argv[4]))))
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        sys.exit(1)
