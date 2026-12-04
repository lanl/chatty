# ADR 0008 — Corpus modes

Proposed for the suite. Chatty owns the named corpus manifest and the installed agent guide.

## Decision

A named corpus has one mode. The first mode, `research`, describes the existing scientific paper workflow. It selects guidance for finding papers, reading primary sources, and checking a measurement against its passage, table, units and conditions. A corpus can contain a mixture of papers, manuals and notes. Its mode expresses the intended workflow for the collection as a whole.

`chatty corpus create NAME --mode research` writes `"mode": "research"` to `corpus.json`. Omitting the option uses research. Creation, list and status report the mode in JSON. An existing manifest or attached registry entry without a mode reads as research, without rewriting the workspace. Attachment copies the external manifest's mode into the local registry. A newer mode name can be inspected by an older reader.

The full `chatty skill` guide includes local document examples. `chatty skill --mode research` returns the common command and error guidance plus the research section. Both forms support `--out`.

## Defaults and compatibility

Research uses the current paper metadata, section filters, identifier and passage handles. Online acquisition still requires an explicit fetch. Explicit choices of source, PDF backend, OCR, retrieval mode, corpus and response budget keep their meaning. The same CLI, JSON error codes and read-only access rules apply to every corpus. A corpus mode does not trigger a conversion, download or rebuild.

Add another mode when a concrete collection can exercise its defaults. Record its guidance and metadata, along with how to read its results from a mixed collection. If a future mode changes ingestion or ranking, specify which component implements that default and how existing indices and handles remain usable.
