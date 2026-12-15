# Working on Chatty

Read [CONTRIBUTING.md](CONTRIBUTING.md) before editing. This guide is for
contributors. For searching a document collection, run `chatty skill`.

## Find the code

- Start with `src/chatty/cli.py` for commands and `src/chatty/cli_json.py`
  for structured errors and suite exit codes. The MCP tools in
  `src/chatty/mcp_server.py` invoke the JSON CLI in subprocesses.
- Named corpora live in `src/chatty/corpora/`. Retrieval, indexing and
  citation checks live in `src/chatty/rag/`. Terminal UI code lives in
  `src/chatty/ui/`.
- Check the [architecture decisions](docs/adr/README.md) before changing
  contracts shared with LitKit or text-fetch.

## Develop and check

Use Python 3.12 or later and `uv sync --dev --locked`. Reproduce a bug in
a focused test before fixing it. Run the relevant tests first, then run
the following checks from the repository root.

```sh
uv run pytest -n auto --timeout=120
uv run ruff check .
uv run ruff format --check .
uv run mypy src
```

For MCP changes also run `uv run --locked --extra mcp pytest tests/test_mcp.py`.
Use `uv sync --python 3.12 --extra rag --extra litkit` for RAG development.

Tests start in a scratch directory with a temporary home. Resolve repository
fixtures relative to `__file__`. To test local configuration, change into
`tmp_path` with `monkeypatch.chdir` and write synthetic settings there.
Mock HTTP with `respx`. Never send test requests to real model endpoints
or include local credentials, transcripts or private documents in fixtures.

## Submit

Keep the PR focused and sign off each commit with `git commit -s`. Update
the README or configuration example for command or option changes. Use
the [PR template](.github/pull_request_template.md) for the issue reference,
test results, [independent review](CONTRIBUTING.md#reviewing-a-pr) and short
changelog entry. Leave `CHANGELOG.md` to the release maintainer.
