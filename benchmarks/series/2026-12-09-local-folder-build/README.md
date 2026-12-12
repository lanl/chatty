# Retest of unassisted local-folder corpus construction

> **Post-hoc version note:** Measured Chatty 0.6.0+35124c5 (unreleased build; its code first shipped in Chatty 0.7.0, laptop suite 2026.12.5), LitKit 0.5.0 and text-fetch 0.5.0 with Gemma 4 26B-A4B (Q4_K_M) and GPT-OSS 20B (MXFP4). Status: current. The latest release is laptop suite 2026.12.6 (Chatty 0.9.0). [Series index](../../README.md#series-index)

| Model | Earlier successful builds | Successful builds with revised CLI help |
| --- | ---: | ---: |
| Gemma 4 26B-A4B | 0/2 | 1/2 |
| GPT-OSS 20B | 0/2 | 2/2 |

Each attempt started in a fresh offline workspace with the same four local PubMed documents, original build request, ten shell actions and eight-minute limit. The CLI now showed the create and index commands in top-level help and in the unknown-corpus error. An audit checked the four source records, nonempty SQLite passages, matching FAISS identifiers and a real hybrid search with a resolvable handle. Every passing build had four documents and 110 passages. Gemma's unsuccessful attempt created the corpus and then tried to add the files with the publication-collection command. [CLI change](https://github.com/lanl/chatty/pull/155)

The retest ended at the build audit. The earlier study reports the separate build-to-answer workflow and the operator-index diagnostic. [Earlier study](../2026-12-09-agent-readiness/) · [Aggregate counts](aggregates.json) · [Build and protocol digest](spec.json)
