# Architecture Decision Records (ADRs)

Suite-level architectural decisions for the **Chatty / text-fetch / LitKit** stack live in `lanl/chatty` because this repository owns the cross-repo release manifest, per-user installers (`release/`), quickstart documentation, and end-to-end verification CI.

Each ADR lists the affected repositories (`lanl/chatty`, `lanl/text-fetch`, `lanl/litkit`) and defines the cross-repo contracts so implementation PRs in individual repos stay aligned.

| ADR | Title | Status | Affected Repos |
| --- | --- | --- | --- |
| [0001](0001-suite-installer-layout-and-lifecycle.md) | Cross-Platform Suite Installer Layout, Lifecycle, and Linux Support | Proposed | `chatty` |
| [0002](0002-pdf-conversion-and-ocr-architecture.md) | Local PDF Conversion, Multi-Engine OCR, and LaTeX/Table Extraction | Proposed | `text-fetch`, `chatty` |
| [0003](0003-jats-contract-for-equations-tables-and-general-documents.md) | JATS XML Contract for Equations, Tables, and Non-Academic Documents | Proposed | `litkit`, `text-fetch`, `chatty` |
| [0004](0004-single-command-non-developer-indexing-workflow.md) | Single-Command Corpus Indexing and Diagnostics for Non-Developers | Proposed | `chatty` |
| [0005](0005-hpc-scalability-distributed-ingestion-and-containers.md) | HPC Scalability, Distributed PDF Ingestion, and Air-Gapped Containers | Proposed | `litkit`, `text-fetch`, `chatty` |
| [0006](0006-agent-readiness-named-corpora-cli-and-executors.md) | AI-Agent Readiness, Named Corpora, Structured CLI, and Execution Backends | Partially implemented | `chatty`, `litkit`, `text-fetch` |
| [0007](0007-progressive-retrieval.md) | Progressive retrieval in the Chatty suite | Proposed | `chatty`, `litkit` |
| [0008](0008-corpus-modes.md) | Corpus modes and research guidance | Proposed | `chatty` |
| [0009](0009-chatty-recipes-job-library.md) | Chatty Recipes, a Library of Agent Job Guides | Partially implemented | `chatty`, `litkit`, `text-fetch` |
| [0010](0010-suite-identity-and-distribution.md) | Chatty Suite naming and distribution | Partially implemented | `chatty`, `text-fetch`, `litkit` |
