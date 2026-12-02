# ADR 0005: HPC Scalability, Distributed PDF Ingestion, and Air-Gapped Containers

- **Status:** Proposed
- **Date:** 2026-12-01
- **Affected Repositories:** `lanl/litkit` (`Dockerfile.lean`, `vector_build_multi.sbatch`, `LITKIT_CLUSTER_GUIDE.md`), `lanl/text-fetch` (`src/text_fetch/corpus.py`, SLURM templates), `lanl/chatty` (`scripts/`, `src/chatty/rag/models.py`, `src/chatty/cli.py`)

## Context

In addition to laptop deployments for non-developers (ADRs 0001–0004), the stack must operate at HPC cluster scale for:

1. **Full-corpus vector database builds** such as the entire PubMed Central Open Access (PMC OA) collection (~3.4M+ articles, ~185+ GB of XML) using `litkit`'s multi-node SLURM producer/consumer architecture (`--embed-producer`, `--parse-workers 16`, node-local SSD staging, `.npz` segments, and SQLite shard merging).
2. **Large-scale private PDF ingestion** (thousands to hundreds of thousands of scientific papers, scanned reports, and policy PDFs) using GPU compute nodes before vectorization.
3. **Air-gapped query and build operation** inside Charliecloud SquashFS containers (`Dockerfile.lean` + NVIDIA CDI) with `HF_HUB_OFFLINE=1`, `TRANSFORMERS_USE_SAFE_TENSORS=1`, and NFS/Lustre-safe SQLite locking (`journal_mode=TRUNCATE`).

Reviewing `lanl/litkit` (`Dockerfile.lean`, `vector_build_multi.sbatch`, `src/litkit/ingest/detection.py`), `lanl/text-fetch` (`src/text_fetch/corpus.py`), and `lanl/chatty` (`scripts/build-wheelhouse.sh`, `scripts/install-offline.sh`) identified four HPC-specific gaps that must be addressed alongside the laptop UX overhaul:

1. **`text-fetch corpus import` blocks `litkit` parallel XML parsing:** `litkit` requires **uncompressed `.tar`** shards to enable multi-threaded XML parsing (`--parse-workers 16`), whereas `corpus.py` currently only allows `.tar.gz`/`.tgz` (or single `.xml`) and has no sharding or multi-node work partitioning.
2. **CUDA dependency lock sensitivity:** `litkit/Dockerfile.lean` pins `torch==2.5.1+cu125` (built for `linux_aarch64`), `numpy<2`, `faiss-cpu>=1.8.0,<1.9`, `transformers==4.57.1`, `huggingface-hub==0.36.0`, and `pillow==12.0.0`. Unconstrained PDF/OCR dependencies (e.g., a full `docling` meta-package pulling `torch>=2.6` or `numpy>=2`) would break cluster container builds.
3. **Fragmented offline/HPC packaging:** `litkit` ships a Charliecloud container (without `text-fetch` or `chatty`), `chatty` ships a wheelhouse script (base `chatty` only), and `text-fetch` has no HPC/SLURM batch PDF ingestion workflow.
4. **Air-gapped runtime guarantees:** Laptop convenience helpers (`chatty index`, `chatty models`) must never silently attempt network fetches or break NFS/Lustre locking when run on HPC login/compute nodes.

## Decision

### 1. Make `text-fetch corpus import` HPC-ready (uncompressed `.tar`, sharding, and SLURM arrays)
- **Support uncompressed `.tar` output** in `text-fetch corpus import` (e.g., `--out shards/corpus.tar` or `--out-dir shards/ --format tar`) so generated archives immediately qualify for `litkit`'s parallel XML parser (`is_uncompressed_tar()`). Keep `.tar.gz`/`.tgz` supported for compact laptop archives.
- **Add deterministic sharding & rank partitioning:**
  - `--shard-size N` (or `--shard-bytes`) to emit multiple balanced `.tar` shards ready for `litkit --tar-manifest`.
  - `--rank K --world-size M` (defaulting automatically from `SLURM_ARRAY_TASK_ID` / `SLURM_ARRAY_TASK_COUNT` when requested via `--slurm-array`) to partition a large PDF directory deterministically across parallel GPU/CPU nodes without shared write contention.
- **Stage writes on node-local SSD:** Support `--tmp-dir` (respecting `$LOCAL_SSD` / `$TMPDIR`) so intermediate rasterized pages and `.tar` shards are built locally and moved atomically to shared NFS/Lustre only on completion.

### 2. Preserve strict CUDA container dependency compatibility for PDF/OCR backends
- Keep `Granite-Docling` and OCR dependencies as **optional extras** in `text-fetch` (`text-fetch[docling]`, `text-fetch[ocr]`) so base `text-fetch` stays lightweight everywhere.
- **Direct `transformers` execution for `Granite-Docling`:** Invoke `Granite-Docling` (`Idefics3ForConditionalGeneration`) directly via `transformers` + `pillow` + `pypdfium2` (or `mlx-vlm` on macOS Apple Silicon) rather than requiring heavy meta-packages that conflict with `torch==2.5.1+cu125`, `numpy<2`, or pull in `rapidocr`.
- **SafeTensors-first caching:** `Granite-Docling` ships native `.safetensors` weights on Hugging Face, matching `TRANSFORMERS_USE_SAFE_TENSORS=1` out of the box without `.bin` pickle conversion. Support prefetching it at pinned commit revisions in `Dockerfile.lean` alongside `SPECTER2_REV` and `MPNET_REV`.

### 3. Provide a unified HPC Charliecloud suite image & portable workspaces
- Offer a **suite container flavor** (extending `litkit`'s `Dockerfile.lean` pattern with NVIDIA CDI host CUDA bindings) that installs `litkit`, `text-fetch[docling,ocr]`, `chatty`, and system `tesseract-ocr` + `tesseract-ocr-eng` (via `apt-get` in the Debian Bookworm runtime stage) into one reproducible SquashFS image (`chatty-suite-vX.Y.Z-<arch>-lean.sqfs`).
- Keep the existing `litkit`-only lean image target working for minimal PMC OA build deployments.
- Provide a reference `pdf_ingest_array.sbatch` SLURM job-array template alongside `vector_build_multi.sbatch` demonstrating:
  1. Multi-node GPU PDF→JATS conversion (producing uncompressed `.tar` shards + manifest), followed by
  2. `litkit` multi-node producer/consumer vector build (`vector_build_multi.sbatch`), followed by
  3. Querying the finished workspace with `chatty` on a login node or after transferring the portable workspace (`indices/` + `sqlite/`) to a workstation/laptop.

### 4. Enforce air-gapped & cluster-safe defaults in `chatty` and `litkit`
- **Strict offline compliance:** When `HF_HUB_OFFLINE=1` or `TRANSFORMERS_OFFLINE=1` is set, `chatty index`, `chatty models`, and `text-fetch` must never attempt network calls; missing cached snapshots fail fast with the exact local `HF_HOME` path expected.
- **No accidental heavy indexing on login nodes:** `chatty index` remains a single-node workstation convenience wrapper; documentation and `chatty doctor` direct multi-gigabyte / PMC OA builds to `litkit`'s SLURM scripts.
- **SQLite & threading discipline:** Preserve `journal_mode=TRUNCATE` (NFS/Lustre safe) and respect existing OMP/BLAS/TOKENIZERS thread clamps during GPU/parallel container execution.
- **PMC OA scale guardrails in `litkit`:** As specified in ADR 0003, `<table-wrap>` extraction in `parse_jats()` must remain single-pass in `lxml` and configurable/bounded so 3.4M-article PMC OA builds do not experience unintended chunk or memory inflation.

## Consequences

### Positive
- The exact same JATS format, models (`SPECTER2`, `all-mpnet-base-v2`, `Granite-Docling`), and workspace layout scale seamlessly from a non-developer's laptop to multi-node GPU HPC clusters.
- Large private/scanned PDF collections can be converted on HPC GPUs at cluster speed into uncompressed `.tar` shards that feed straight into `litkit`'s parallel producer/consumer build.
- Avoids dependency conflicts with `litkit`'s CUDA `torch 2.5.1+cu125` + `numpy<2` container builds.
- Preserves full air-gapped `.safetensors` operation and zero regression on full PMC OA builds.

### Trade-offs & Follow-Up Work
- Implementing direct `transformers` inference for `Granite-Docling` (plus DocLang→JATS parsing) requires owning a small wrapper in `text-fetch` rather than delegating to the full `docling` package, in exchange for clean dependency isolation and guaranteed zero-`RapidOCR` provenance.
- Container CI / release docs need to track pinned Hugging Face revisions (`GRANITE_DOCLING_REV`) alongside `SPECTER2_REV` and `MPNET_REV`.
