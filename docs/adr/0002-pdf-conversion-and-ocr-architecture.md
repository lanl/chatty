# ADR 0002: Local PDF Conversion, Multi-Engine OCR, and LaTeX/Table Extraction

- **Status:** Proposed
- **Date:** 2026-12-01
- **Affected Repositories:** `lanl/text-fetch`, `lanl/chatty` (`src/chatty/rag/models.py`, `release/`)

## Context

The `text-fetch` / `litkit` / `chatty` stack was originally designed around PubMed Central Open Access (PMC OA) native JATS XML. Today, non-developer users across Linux, macOS, and Windows want to index their own private collections containing:

- Scientific papers in physics and other disciplines (dense inline/display equations, multi-column layouts, tables).
- Policy documents, manuals, and memos in PDF format (no formal abstract, numbered sections, tables).
- Scanned / image-only PDFs and mixed PDFs (digital text with scanned appendices).

Our codebase review identified two disconnected PDF paths in `text-fetch`, neither of which meets these needs:

1. `text-fetch corpus import` (`corpus.py` / `corpus_pdf.py`) uses `pdfminer.six`. It produces the exact JATS features `chatty` needs (`corpus-source` relative paths and physical page sections), but:
   - mangles physics equations and complex tables,
   - raises an error on scanned PDFs and aborts the entire directory batch when a single PDF fails,
   - checks `if not any(pages)` per file rather than per page, silently dropping scanned pages inside otherwise digital PDFs.
2. `text-fetch pdf batch` (`pdf.py` / `grobid.py`) requires Docker (`./scripts/start_grobid.sh`, ~2–5 GB images). There is no institutional GROBID server, non-developers cannot be expected to install/run Docker Desktop, GROBID does not reconstruct LaTeX from equations or scans well, and `tei2jats.xsl` omits `corpus-source` and physical page markers.

### Hard Constraints
- **Fully local on user laptops:** No institutional GROBID server, no cloud APIs, no Docker Desktop requirement.
- **No Chinese-origin OCR tools or base weights:** Excludes PaddleOCR, RapidOCR (wraps PaddleOCR), MinerU, UniMERNet, Pix2Text, GOT-OCR2.0, DeepSeek-OCR, MonkeyOCR, and **AllenAI `olmOCR`/`olmOCR-2`** (which is fine-tuned on Alibaba's `Qwen2-VL`/`Qwen2.5-VL` base weights).
- **No commercial OCR or restrictive weight licenses:** Excludes Mathpix and cloud OCR APIs; avoids non-commercial (`CC-BY-NC`, e.g., Meta Nougat) and revenue-capped weight licenses (e.g., Datalab Surya/Marker/Texify Modified Open RAIL-M >$5M cap) for the default stack.
- **Cross-platform:** Must work cleanly on Linux, macOS (Apple Silicon), and Windows x64.

## Decision

### 1. Unify local ingestion on `text-fetch corpus import` with pluggable PDF backends
All local PDF backends emit the same `litkit`-compatible JATS XML contract (defined in ADR 0003), including `corpus-source` relative paths and `<sec sec-type="page"><label>N</label>` physical page markers.

Support three selectable backends via `--pdf-backend auto|docling|fast|grobid` (and `~/.config/text-fetch/config.toml` / `~/.config/chatty/config.toml`):

1. **`docling` — IBM `Granite-Docling` (258M / V2 500M) *(Recommended for physics, equations, tables, and scans)***
   - **Provenance & License:** IBM Research (US/Zurich), built on Google `SigLIP2` + `IBM Granite` (Apache 2.0 weights; MIT toolkit code). Zero Chinese base weights; zero commercial restrictions.
   - **Why:** A single compact VLM handles **scanned PDFs, inline/display LaTeX equations, complex policy tables, and multi-column reading order** while preserving physical page provenance (`prov.page_no`).
   - **Runtime:** Uses `mlx-vlm` on Apple Silicon (fast unified-memory execution) and PyTorch/`transformers` (already in the suite) on Windows, Linux, and CUDA HPC nodes.
   - **Model distribution:** Ships native `.safetensors` weights downloaded and integrity-checked through the existing Hugging Face cache mechanism (`chatty models`, `HF_HOME` / `<workspace>/hf_cache`), working offline after prefetch with zero JVM and zero Docker.
   - **Supply-chain & HPC lock guard:** Do **not** install or invoke `rapidocr` / PaddleOCR (classic Docling's default OCR backend). Invoke `Granite-Docling` directly via `transformers` + `pillow` + `pypdfium2` (or `mlx-vlm` on macOS) as an optional `text-fetch` extra so it stays compatible with `litkit`'s HPC CUDA container pins (`torch==2.5.1+cu125`, `numpy<2`, `transformers==4.57.1`; see ADR 0005).

2. **`fast` — Enhanced `corpus_pdf.py` + Automatic Per-Page OCR *(Lightweight default when VLM isn't installed or speed is prioritized)***
   - Keep pure-Python text extraction for born-digital pages and detect image-only/low-text-density pages **individually** (per page, not per file).
   - Rasterize only image-only pages with `pypdfium2` (standard PyPI binary wheel—eliminates Ghostscript, Poppler, QPDF, and `ocrmypdf` system dependencies) and pass those pages to a pluggable OCR engine (`--ocr-engine auto|vision|tesseract|off`):
     - **`vision` (macOS 14+ built-in):** Apple's on-device `Vision.framework` (`VNRecognizeTextRequest`) via `pyobjc-framework-Vision` (PyPI wheels, ~5 MB, Neural Engine accelerated, zero extra downloads).
     - **`tesseract` (Linux, macOS, Windows):** Cross-platform, reproducible standard OCR. Ship a SHA-256-verified relocatable `tesseract` + `leptonica` + `eng.traineddata` bundle in `release/manifest.json` (same trust chain as `uv` and CPython), or detect an existing system `tesseract` binary.
     - On `auto`: select `vision` on macOS 14+ (or `tesseract` if configured), and `tesseract` on Linux and Windows.

3. **`grobid` — Optional Power-User / HPC Backend**
   - Retain existing `text-fetch pdf batch` / `GROBIDClient` for users who bring their own GROBID instance and specifically need parsed bibliographic metadata (`<contrib-group>`, affiliations, DOIs, `<ref-list>`).
   - Update `tei2jats.xsl` / `pdf.py` so GROBID-generated JATS can optionally carry `corpus-source` when fed into `chatty`.
   - Do **not** bundle Docker or a local Java/GROBID daemon in the default laptop installer.

### 2. Make batch ingestion fault-tolerant
Update `import_corpus()` in `text-fetch` so a corrupt, encrypted, or empty PDF never aborts an entire folder import:
- Record per-file outcomes (`imported`, `ocrd_pages`, `skipped`, `failed`) with actionable reasons (e.g., `password-protected`, `corrupt PDF`).
- Preserve the existing atomic temp-file swap for the output archive.
- Print a concise end-of-run summary (e.g., `Imported 142 documents (118 digital, 24 with OCR, 1 skipped: encrypted.pdf)`).
- Offer `--strict` for CI/automation that wants fail-fast behavior.
- Support uncompressed `.tar` output, sharding, and SLURM-array rank partitioning (`--rank`/`--world-size`) so `text-fetch corpus import` feeds directly into `litkit`'s parallel HPC builds (see ADR 0005).

## Alternatives Considered

| Option | Decision | Reason |
| --- | --- | --- |
| Local Docker GROBID (`-full` with Tesseract) | Rejected for default | Docker Desktop licensing/admin barriers on institutional laptops; poor equation/policy-table handling. |
| Self-contained JRE + local GROBID tarball | Deferred / Optional only | ~1.5–3 GB JVM + daemon complexity; still weak on LaTeX equations and non-academic policy PDFs compared to Granite-Docling. |
| AllenAI `olmOCR` / `olmOCR-2` | Rejected | Base weights derive from Alibaba `Qwen2-VL`/`Qwen2.5-VL` (violates non-Chinese provenance constraint). |
| RapidOCR / PaddleOCR / MinerU / Pix2Text | Rejected | Chinese-origin tools/weights. |
| Datalab Surya / Marker / Texify | Rejected for default | Weight license (Modified Open RAIL-M) imposes a $5M org revenue/funding cap for commercial use. |
| Meta Nougat | Rejected for default | `CC-BY-NC 4.0` weights; slower and prone to hallucination on non-arXiv/policy layouts. |
| `pix2tex` (LaTeX-OCR, MIT) | Fallback option | Clean MIT license, but requires a separate equation detector and lags Granite-Docling on noisy scans. |
| Mathpix / Cloud OCR APIs | Rejected | Commercial / sends private documents off-machine. |

## Consequences

### Positive
- Non-developer users on Linux, macOS, and Windows can index scanned PDFs, physics papers with equations, and policy PDFs with tables completely locally and offline after setup.
- Eliminates Docker, Java, Ghostscript, and Poppler from the laptop stack.
- Maintains strict US/Western permissive open-source provenance (Apache 2.0 / MIT).
- Multiple OCR/PDF options (`docling`, `vision`, `tesseract`, optional `grobid`) share one JATS output contract.

### Trade-offs & Follow-Up Work
- Requires implementing a `DoclingDocument -> JATS XML` serializer (~100–150 lines) and `pypdfium2` + `vision`/`tesseract` adapters in `text-fetch`.
- Requires packaging/verifying a relocatable `tesseract` bundle (or system package check) for Windows/Linux/macOS in `release/prepare.py` and `manifest.json`.
- Requires `litkit` JATS parser updates (ADR 0003) so emitted equations and tables are actually indexed.
