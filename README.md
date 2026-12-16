# chatty

Build a searchable corpus from papers, PDFs, Markdown or plain text. Retrieve passages with citations through the JSON CLI, or discuss them in a terminal chat UI connected to an OpenAI-compatible endpoint. Chatty runs on laptops and HPC systems.

Desktop chat clients can search a named corpus and reopen its cited passages through the optional `chatty mcp` stdio server. [Claude Desktop setup](docs/laptop-quickstart.md#use-a-named-corpus-in-claude-desktop)

If your agent has only a shell, [add a short search example to its tool description](#shell-tool-example). [First-command results](benchmarks/example-checks/README.md#help-a-shell-agent-find-chatty)

For measured agent performance, see the results for corpus building, CLI discovery, MCP search, source inspection and verified answers. Each study identifies the models and Chatty build it tested. [Agent benchmark results by workflow](benchmarks/README.md#results-by-workflow)

## Installation

### Laptop release (Chatty, text-fetch and LitKit)

Run the command for your platform from any directory. The installer downloads uv,
provisions a private CPython 3.12.12, and verifies the release manifest, the platform
requirements file, and every wheel before exposing the three commands. A standard
user account and internet access are sufficient on a standard desktop installation.
Minimal Linux installations also need curl, CA certificates, tar, gzip, Perl and the standard GNU utilities.

On a Linux NFS home with remote locking enabled, lifecycle commands use a private writable lock file inside the suite prefix. Uninstall leaves `.chatty-suite-coordination/lifecycle` in place so a reinstall from another client uses the same lock. The coordination directory and file are restricted to the installing user.

**Linux x86_64 or arm64** (glibc 2.34 or later) **and macOS 14 or later on Apple Silicon**

<!-- install-macos-arm64 linux-x86_64 linux-arm64 -->
```bash
/bin/sh -c 'installer=$(curl -fsSL https://raw.githubusercontent.com/lanl/chatty/a356bb2a68cc543739ca882e29a5d3328b921d2f/release/install.sh) && /bin/sh -c "$installer" sh "$@"' sh
```

**Windows x64** (64-bit Windows PowerShell 5.1 or PowerShell 7)

<!-- install-windows-x64 -->
```powershell
& ([scriptblock]::Create((Invoke-RestMethod -ErrorAction Stop https://raw.githubusercontent.com/lanl/chatty/a356bb2a68cc543739ca882e29a5d3328b921d2f/release/install.ps1)))
```

The 2026.12.6 installer supplies Chatty 0.9.0, text-fetch 0.6.0 and LitKit 0.6.0. Follow its PATH instructions, then try the bundled history collection in a fresh terminal. These two commands work offline.

```sh
chatty corpus create demo --example
chatty retrieve '"Black Beauties"' --corpus demo --mode exact
```

The result names Gosling’s PDF and page 26. Open `sources/gosling-los-alamos-excerpt.pdf` inside the corpus directory printed by the first command. The kitchen photograph’s caption explains why Los Alamos residents used hotplates. The quickstart shows how to ask the same question with a model and index a folder of your own papers. [Laptop quickstart](docs/laptop-quickstart.md)

**Install layout, upgrades, and lifecycle.** On Linux and macOS, commands are linked into `~/.local/bin`
(`chatty`, `text-fetch`, `litkit`, refusing to overwrite unrelated files), and the private Python
and versioned runtimes live under `${XDG_DATA_HOME:-~/.local/share}/chatty-suite` (override with
`CHATTY_SUITE_HOME` / `--prefix`, `--bin-dir`, `--no-modify-path`, or `--verbose`; full install logs
are written to `install.log`). On Windows, runtimes live under `%LOCALAPPDATA%\ChattySuite`. Use `-NoModifyPath` to run them by their printed paths.
Rerun the command to check or repair the installed suite, or run the command for a newer release to
upgrade. Existing macOS installs under `~/Library/Application Support/ChattySuite` migrate
automatically on upgrade after the new runtime passes health checks. After activation, the installer
automatically prunes older runtimes (keeping the active runtime and at most one previous runtime).

If the installer detects Claude Code, Codex, or Gemini CLI, it offers the Chatty corpus guide.
Append `--install-agent-guides` to the install command on macOS or Linux, or `-InstallAgentGuides` on Windows, to accept.
Claude Code uses its configuration directory's `skills/chatty-corpus/SKILL.md`. Codex and Gemini CLI share
`~/.agents/skills/chatty-corpus/SKILL.md`. The installer preserves existing copies, including your edits.
The 2026.12.6 suite exports an unversioned guide. On newer builds that list `--check` in
`chatty skill --help`, exported guides identify the Chatty version. After an upgrade, run
`chatty skill --check PATH` with the displayed filename. It exits 1 for a missing or different copy.
Compare any edits before replacing a saved copy with `chatty skill --out PATH`.

Pass `--status`, `--clean`, or `--uninstall` to inspect the installation, remove inactive runtimes,
or uninstall suite-owned files while preserving other files in the installation prefix, `~/.config/chatty` and user workspaces:

```bash
# Linux and macOS (replace --status with --clean or --uninstall)
/bin/sh -c 'installer=$(curl -fsSL https://raw.githubusercontent.com/lanl/chatty/a356bb2a68cc543739ca882e29a5d3328b921d2f/release/install.sh) && /bin/sh -c "$installer" sh "$@"' sh --status
```

```powershell
# Windows (replace -Status with -Clean or -Uninstall)
& ([scriptblock]::Create((Invoke-RestMethod -ErrorAction Stop https://raw.githubusercontent.com/lanl/chatty/a356bb2a68cc543739ca882e29a5d3328b921d2f/release/install.ps1))) -Status
```

Keep your corpus and LitKit workspace (including its indices) in your own working
directory. Chatty reads user settings from `~/.config/chatty/config.toml` and saves
sessions in `./sessions` by default. To share sessions across working directories,
set `session_path = "~/.config/chatty/sessions"` in that config. These locations
are independent of the installed runtime.

The [laptop-2026.12.6 manifest](https://github.com/lanl/chatty/releases/download/laptop-2026.12.6/manifest.json)
records the source revisions and wheel hashes. See the [maintainer release guide](release/README.md)
to reproduce the suite.

### Existing Python 3.14 on Linux

Starting with laptop suite 2026.12.6, each release also publishes requirements files for installing the suite into a CPython 3.14 you already have on Linux x86_64 or arm64, such as a container image's system Python. Every line names a wheel URL and its SHA-256. pip downloads exactly the published wheels, needs no package index, and refuses a file that doesn't match. The wheels need glibc 2.34 or later, as in Ubuntu 22.04, Debian 12 and RHEL 9, and the standard CPython 3.14 build rather than the free-threaded `python3.14t`. On Debian and Ubuntu, install `python3-venv` first.

**Linux x86_64**

<!-- system-python-linux-x86_64 -->
```bash
python3 -m venv /opt/chatty-suite
/opt/chatty-suite/bin/pip install --no-index --no-deps --require-hashes -r https://github.com/lanl/chatty/releases/download/laptop-2026.12.6/linux-x86_64-cp314.txt
```

**Linux arm64**

<!-- system-python-linux-arm64 -->
```bash
python3 -m venv /opt/chatty-suite
/opt/chatty-suite/bin/pip install --no-index --no-deps --require-hashes -r https://github.com/lanl/chatty/releases/download/laptop-2026.12.6/linux-arm64-cp314.txt
```

Put `/opt/chatty-suite/bin` on `PATH`. Searching an existing corpus needs no network after that. Semantic search and vector indexing need the embedding models, so download them while you still have a network:

```bash
export HF_HOME=/opt/chatty-models
chatty models --download
```

Add `--with-pdf` to also download Granite-Docling for converting PDFs. Wherever the suite runs, set `HF_HOME` to the same directory and set `HF_HUB_OFFLINE=1`, so the models are found and nothing tries to reach Hugging Face.

These commands use the network on purpose:

- `text-fetch` downloads papers and their metadata. `chatty corpus create` with `--topic` or `--seed` (including `--dry-run`), `chatty corpus add`, `chatty refs --missing --fetch` and the MCP tools that collect papers and fetch references run it.
- `chatty ask`, `chatty chat`, `chatty census`, `chatty doctor` and the MCP `ask` tool call the chat endpoint you configure. Any OpenAI-compatible endpoint works:
  - Set its address with `OPENAI_BASE_URL` or `CHATTY_BASE_URL`, and the model name with `CHATTY_MODEL` (the default is `gpt-4.1`).
  - Supply the key with `OPENAI_API_KEY`, `CHATTY_API_KEY` or `api_key_file` in `chatty.toml`. Chatty sends it as a bearer token and requires one. If a gateway adds the credential for you, any placeholder value works.
  - Use `CHATTY_CA_BUNDLE` for an endpoint signed by a private certificate authority.
- `chatty index --pdf-backend grobid` sends PDFs to the GROBID service at `GROBID_URL`.
- Indexing (`chatty index`, `chatty corpus index`, `chatty corpus create --from-folder` and paper collection) and `chatty models --download` fetch any missing models, unless `HF_HUB_OFFLINE=1` is set.
- Token counting in `chatty ask`, chat and conversation compression downloads tiktoken's vocabularies the first time a process needs them. Without a network, Chatty estimates instead, sizing prompts at about one token per byte. To count exactly offline, add the vocabularies while you still have a network, as [Offline (air-gapped HPC)](#offline-air-gapped-hpc) describes. Chat then counts exactly. `chatty ask` still estimates while `HF_HUB_OFFLINE=1` is set.
- `litkit search-vectors` fetches the full text of matching papers when it searches a vector release.

Release verification runs the install commands above in Ubuntu 26.04's `python3` and downloads the models into `/opt/chatty-models`. Then it removes the container's network and searches the bundled example with exact and semantic retrieval, with `HF_HUB_OFFLINE=1`.

### Base Chatty from source (Python 3.12 to 3.14)

```bash
git clone https://github.com/lanl/chatty.git
cd chatty
uv sync
```

### Offline (air-gapped HPC)

```bash
# On a matching OS and architecture with uv and Python 3.12 installed
scripts/build-wheelhouse.sh

# Transfer wheelhouse/ and scripts/install-offline.sh, keeping this layout

# On air-gapped machine: install from wheelhouse
scripts/install-offline.sh
.venv/bin/chatty --help
```

This bundle installs base Chatty. The optional LitKit retrieval stack requires a separate installation.

The build also downloads tiktoken's `o200k_base` and `cl100k_base` vocabularies from `openaipublic.blob.core.windows.net`, so chat can count tokens without a network instead of estimating. `o200k_base` serves models tiktoken knows, such as the default `gpt-4.1`, and `cl100k_base` serves RAG passages and other models. If the build can't reach that host, it warns and leaves them out. The install puts them in `.venv/share/chatty/tiktoken`. `chatty` reads vocabularies from `share/chatty/tiktoken` in the Python environment it runs from, unless `TIKTOKEN_CACHE_DIR` is set. `chatty ask` still estimates when `HF_HUB_OFFLINE` or `TRANSFORMERS_OFFLINE` is set, or the HPC profile sets `offline = true`.

To add the vocabularies to another installation, such as a virtual environment in a container image, run its Python while you still have a network:

```bash
/opt/chatty-suite/bin/python -c 'import os, sys, tiktoken; os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(sys.prefix, "share", "chatty", "tiktoken"); [tiktoken.get_encoding(n) for n in ("o200k_base", "cl100k_base")]'
```

## Configuration

### Basic (laptop)

Set environment variables:

```bash
export OPENAI_BASE_URL="https://your-endpoint/v1"
export OPENAI_API_KEY="your-api-key"
export CHATTY_MODEL="gpt-4.1"  # optional
```

> **Note:** Environment variables are fine for personal laptops. On shared systems (HPC, servers), use `api_key_file` instead—see HPC section below.

Or create `~/.config/chatty/config.toml`:

```toml
base_url = "https://your-endpoint/v1"
model = "gpt-4.1"
temperature = 0.2
stream = true
system_prompt = "You are a helpful assistant."
```

Chatty defaults to `context_window = "auto"`. It asks your endpoint's `/models`
for the selected model's token limit at startup and when you switch models with
`Ctrl+G`. A request already in progress finishes with its original model.
This works for unfamiliar model names when the server reports a limit.
Run `chatty doctor` to see what your endpoint reports. If the limit is unavailable,
Chatty warns and uses 128,000 tokens. Set `context_window` to your deployment's
actual limit if you know it. An explicit value applies to every model you select.

### HPC / Institutional Networks

For single-node document builds on SLURM, install the suite on the login node and in a Charliecloud image accessible from compute nodes. Set the site paths in `~/.config/chatty/hpc.toml`. Administrators can install a default at `/etc/chatty/hpc.toml`. `CHATTY_HPC_CONFIG` selects an explicit profile.

```toml
executor = "slurm"
partition = "gpu"
account = "research"
gpus_per_node = 1
container_image = "/shared/images/chatty-suite.sqfs"
ch_run = "/usr/bin/ch-run"
cdi_spec_dir = "/shared/cdi"
cuda_lib_a = "/opt/cuda/targets/x86_64-linux/lib"
cuda_lib_b = "/opt/cuda/lib64"
hf_cache = "/shared/chatty/hf_cache"
local_ssd = "/local/scratch"
offline = true
```

```bash
chatty index ./field-notes --corpus weather --dry-run --json
chatty index ./field-notes --corpus weather --json
chatty job status 12345 --json
```

Create the named corpus before submission. The input, workspace, and model cache need paths visible from the compute node. The preview prints the submission command, resources, and batch script. The job runs conversion and vector indexing with private node-local staging. A terminal scheduler state comes from `sacct`. The included checkpoint describes the workspace at the time of the status call. For an air-gapped build, prepopulate the configured model cache and set `offline = true`. Use LitKit’s distributed scripts for multi-node builds.

The compute script sets `TRANSFORMERS_USE_SAFE_TENSORS=1`. Stage safetensors for both SPECTER2 and all-MPNet, along with their tokenizer and configuration files. Some SPECTER2 snapshots ship only PyTorch weights. Supply a vetted safetensors copy in that snapshot before going offline. Run `HF_HOME=/shared/chatty/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_USE_SAFE_TENSORS=1 chatty models --json` to check readiness on the login node.

On shared systems, **do not use environment variables for API keys** (they appear in shell history, job logs, `/proc`).

```toml
# ~/.config/chatty/config.toml

# Use api_key_file instead of api_key
api_key_file = "/home/user/.secrets/chatty-api-key"  # chmod 600

# TLS: custom CA bundle for institutional endpoints
ca_bundle = "/etc/pki/tls/certs/institutional-ca.pem"
verify_tls = true  # default; set false only for controlled dev

# Proxy (if required by network)
http_proxy = "http://proxy.internal:8080"
no_proxy = "localhost,127.0.0.1"
```

Create the key file:
```bash
echo "your-api-key" > ~/.secrets/chatty-api-key
chmod 600 ~/.secrets/chatty-api-key
```

## Usage

```bash
# Start the chat UI
chatty chat

# Start with a query file (for long committee queries)
chatty chat --query-file committee-query.txt

# Test connectivity and configuration
chatty doctor

# Show resolved configuration (secrets redacted)
chatty print-config
```

## Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Ctrl+P` | Submit query |
| `Ctrl+O` | Load file |
| `Esc` | Interrupt / Close search |
| `Ctrl+F` | Find (search in chat) |
| `Ctrl+C` | Copy last response |
| `Ctrl+S` | Save session |
| `Ctrl+L` | Load session |
| `Ctrl+N` | New session |
| `Ctrl+Q` | Quit |
| `Enter` | Insert newline |
| `F1` | Help |

**Power user shortcuts** (hidden from footer):
- `Ctrl+E` — Export Markdown
- `Ctrl+R` — Regenerate last response
- `Ctrl+T` — Toggle streaming mode
- `Ctrl+G` — Switch model

**Search mode:** `Ctrl+F` opens search. Press again to jump to next match. `Esc` to close.

**Help:** Press `F1` to open the in-app help showing all shortcuts, current config, and tips.

## Features

- **Markdown rendering** with syntax-highlighted code blocks
- **Context tracking** — status bar shows token usage (e.g., "12K / 128K")
- **Search in chat** — `Ctrl+F` to find text in conversation history with word highlighting
- **File loading** — load long queries from files (`Ctrl+O` or `--query-file`)
- **Streaming** — real-time token display with cancellation support
- **Copy to clipboard** — `Ctrl+C` copies last response (file fallback for HPC)
- **Session management** — save and resume conversations across runs
- **Transcript logging** — save conversations to JSONL files for review
- **Context compression** — `Ctrl+J` compresses long conversations, `Ctrl+Y` undoes
- **RAG support** — query pre-built scientific literature corpora via litkit (v0.4+)
- **Offline-friendly** — works without RAG, graceful errors with RAG

## Session Management

Save conversations and resume them later. Sessions store the full conversation state including messages and system prompt.

**Keyboard shortcuts:**
- `Ctrl+S` — Save current session (prompts for name on first save)
- `Ctrl+L` — Browse and load saved sessions
- `r` — Rename selected session (in session browser)
- `d` — Delete selected session (in session browser, with confirmation)

**CLI option:**
```bash
chatty chat --session ./sessions/session-abc123.json
```

**Configuration:**
```toml
# In chatty.toml
session_path = "./sessions"  # default: repo-local
```

**Environment variable:**
```bash
export CHATTY_SESSION_PATH="~/.config/chatty/sessions"
```

**Supported locations:**
- `./sessions` — repo-local (default, good for development)
- `~/.config/chatty/sessions` — user config dir
- `~/.local/share/chatty/sessions` — XDG data dir

Session names are auto-generated from the first user message. Files are JSON format:
```json
{
  "version": "1.0",
  "metadata": {"name": "Tell me about Python", "message_count": 4, ...},
  "messages": [...]
}
```

---

## Transcript Logging

Save conversations to JSONL files for later review, auditing, or debugging.

```toml
# In chatty.toml or ~/.config/chatty/config.toml
transcript_enabled = true
transcript_path = "./transcripts"  # or any path
```

**Supported locations:**
- `./transcripts` — repo-local (good for development)
- `~/.config/chatty/transcripts` — user config dir (default)
- `~/.local/share/chatty/transcripts` — XDG data dir

**Output format:** One JSON object per line:
```json
{"timestamp": "2026-01-09T10:32:15.123", "role": "user", "content": "Hello"}
{"timestamp": "2026-01-09T10:32:18.456", "role": "assistant", "content": "Hi!", "model": "gpt-4.1", "response_time_s": 2.3}
```

When transcript logging is enabled, chatty shows the transcript file path on startup.

---

## RAG Mode (Retrieval-Augmented Generation)

chatty can query a pre-built scientific literature corpus to ground LLM responses in source documents. This feature is **optional** and requires:

1. **[litkit](https://github.com/lanl/litkit)** — The retrieval engine (separate package)
2. **A pre-built vector store** — FAISS indices + SQLite database

Build an index with `chatty index YOUR_FOLDER` using the [laptop quickstart](docs/laptop-quickstart.md). For a custom pipeline, follow the [standalone LitKit instructions](#building-a-vector-store).


With a SLURM profile, a confirmed literature collection acquires its JATS files
on the submitting host and queues the index build. The collection preview includes
the batch script and resource request. The confirmed result includes the scheduler
job ID. Check `chatty job status JOB --json` or `chatty corpus status NAME --json`;
exact searches become available when the compute job finishes importing text.
The scheduler holds the job until Chatty records it against the corpus. Resubmitting
the same active collection returns its job ID.

### Installing RAG Dependencies

RAG works on Python 3.12, 3.13 and 3.14. Python 3.12 keeps NumPy 1 and FAISS 1.8,
as the laptop installers do. Python 3.13 and later install NumPy 2 and FAISS 1.9 or
later, which need macOS 15 or later on a Mac and glibc 2.28 or later on Linux.
Run this command from your chatty checkout, or change `--python` to use 3.13 or 3.14.

```bash
uv sync --python 3.12 --extra rag --extra litkit
```

For litkit development, install a local clone in editable mode.

```bash
git clone https://github.com/lanl/litkit.git ~/Code/litkit
uv sync --python 3.12 --extra rag
uv pip install --python .venv -e ~/Code/litkit
```

### Configuring RAG

Add to your `chatty.toml`:

```toml
rag_provider = "litkit"
rag_workspace = "~/litkit/workspace"
rag_top_papers = 500
rag_top_chunks = 30
```

Or use environment variables:

```bash
export CHATTY_RAG_PROVIDER="litkit"
export CHATTY_RAG_WORKSPACE="~/litkit/workspace"
```

### Building a Vector Store

chatty requires a pre-built vector store. Build one using litkit:

```bash
# 1. Prepare your papers (JATS/NXML XML in tar archives)
mkdir -p ~/litkit/workspace/tar_shards
cp your-papers.tar ~/litkit/workspace/tar_shards/

# 2. Build the index (Mac/workstation)
cd ~/Code/litkit
source .venv/bin/activate
litkit --build-only --faiss-writer \
       --tar-dir workspace/tar_shards \
       --papers-index flat \
       --chunks-index flat

# 3. Verify the build
ls ~/litkit/workspace/indices/
# Should show: papers.faiss, chunks.faiss
ls ~/litkit/workspace/sqlite/
# Should show: litkit.sqlite3
```

For detailed litkit documentation, see:
- [LITKIT_MAC_GUIDE.md](https://github.com/lanl/litkit/blob/main/LITKIT_MAC_GUIDE.md) — Mac/workstation setup
- [LITKIT_CLUSTER_GUIDE.md](https://github.com/lanl/litkit/blob/main/LITKIT_CLUSTER_GUIDE.md) — HPC cluster deployment

### Using RAG

Once configured, chatty automatically retrieves relevant documents for each query:

```bash
chatty chat
# Or target a specific named corpus directly:
chatty chat --corpus kras-signaling
```

### Named Corpora & Structured `--json` CLI (AI-Agent Ready)

Manage multiple isolated topic corpora under `~/Chatty/corpora/<name>/` (configurable via `corpora_dir` / `CHATTY_CORPORA_DIR`) while sharing a single global Hugging Face model cache (`~/.cache/chatty-suite/hf_cache`, unless `HF_HOME` is explicitly set):

```bash
chatty corpus create kras-signaling --description "Mutant KRAS MAPK/PI3K signaling"
chatty corpus attach pmc-oa --path /mnt/pmc-oa --read-only
chatty corpus list --json
chatty corpus status kras-signaling --json
chatty index ./papers --corpus kras-signaling --json
chatty corpus delete kras-signaling --yes --json
```

Use the exact spelling of a managed corpus name. If you rename its directory by hand,
`corpus list` skips the mismatched entry and `corpus status` on the new name reports
`corrupt_corpus`. Restore the directory name recorded in `corpus.json` to use it again.

On builds that list `--from-folder` in `chatty corpus create --help`, create and index a new named corpus in one command with `chatty corpus create my-papers --from-folder ./papers --json`. On a local executor it waits for indexing and reports paper and passage counts and hybrid readiness. On SLURM it returns the submitted job ID.

For a local build, add `--background` to `chatty index` to return when the imported text is searchable. The response gives the job ID and passage count. Check `chatty corpus status NAME --json` for exact, semantic and hybrid readiness and vector progress. Hybrid retrieval uses exact matches while the vectors build. The workspace's `job_status.json` records completion or an error. Repeat the indexing command after an interruption to resume the existing batches.

All progressive-disclosure retrieval commands support `--corpus <name>` and `--json` (with deterministic exit codes and structured JSON errors on stderr):

```bash
chatty search papers "KRAS G12C" --corpus kras-signaling --limit 20 --json
chatty retrieve "KRAS G12C k_off" --corpus kras-signaling --mode hybrid --section Methods --limit 10 --max-chars 8000 --json
chatty context 'paper:1#chunk:14' --window 2 --corpus kras-signaling --json
chatty paper pmcid:PMC1234567 --corpus kras-signaling --section Methods --tables --json
chatty doctor --retrieval --corpus kras-signaling --json
```

When a command returns a JSON error, branch on `error.code`. See the [suite exit statuses](docs/agent-skill/SKILL.md#suite-exit-statuses) for Chatty, text-fetch and LitKit.

Chatty CLI JSON reports, structured errors and MCP structured results carry `response_schema_version`. The [version 1 JSON Schema](src/chatty/response-v1.schema.json) ships in the Python package. Its definitions describe the core fields of each response. Each MCP tool advertises its own report and the shared error format in `outputSchema`. Clients should accept additional fields within a version. Removing a required field or changing its type requires a new version. A missing version indicates a legacy response. The separate `schema_version` in corpus metadata describes the on-disk manifest.

Run `chatty workspace --corpus NAME --json` for the absolute workspace path or `chatty print-config --json` for redacted display values in `config` and their origins in `sources`.

The CLI and MCP default to 8,000 characters of passage text for `retrieve` and `context`, 8,000 across titles and abstracts for `search papers`, and 16,000 of chunk text for `paper`. Metadata and JSON formatting add to these sizes. Set a larger `--max-chars` for longer excerpts. For exact retrieval, follow `next_offset` with `--offset` to read the remaining matches.

With indices present but LitKit unavailable, hybrid `retrieve` and `search papers` return exact matches and a warning. Check `effective_mode` before interpreting the result. Explicit semantic searches still require LitKit. If `paper --section` matches no passages, check `warnings` and `paper.available_sections`.

Pass a chunk or evidence handle directly to `context` to read its neighbors. A physical page handle such as `file:report.pdf#p:6` returns the indexed passages on that page. Include an ordinal to read a window centered on a passage from the page.

Piped JSON output uses one compact line. Add `--provenance` to `corpus status --json` or `corpus create --json` for the document manifest. For local folder imports, `provenance.documents` lists relative filenames and paper IDs from the index, including later additions. Check readiness separately in `modes`. For large manifests that exceed the MCP limit of 64 KiB, use `chatty corpus status NAME --json --provenance`. With `context --json`, request the paper abstract with `--abstract`.

When an MCP `ask` report would exceed 64 KiB, Chatty can omit the individual
passage handles and lengths. If `coverage.visible_passages_omitted` is true,
`visible_passages` is empty and the coverage counts still describe what the
model saw. Check verification and citations even when MCP marks the result
as an error. For the full list, run `chatty ask QUESTION --corpus NAME --json`
with the same mode, source budget and `--extractive` setting. This runs a new
inference. An answer that still exceeds the limit returns `output_too_large`.

Save the passage's `evidence_handle` with a citation. On a later index, `context` and `paper` check it against the full stored passage. A `stale_handle` error includes a replacement when the same passage moved to a unique new ordinal.

Ask the configured model one question with `chatty ask 'What were the Black Beauties?' --corpus demo --json`. The command sends the question and numbered passages to the configured endpoint, then checks each returned quotation locally against its cited passage. It accepts a bare JSON object or a single JSON Markdown block. An invalid reply or citation gets one correction attempt with the same evidence if it fits. The correction requests schema-constrained JSON when the endpoint supports it. When you set an endpoint timeout, both attempts share it. The usual output limit is a quarter of the context window, capped at 2,048 tokens. If the model uses that allowance without returning any text, Chatty spends its one retry on the same prompt with up to twice the allowance (at most 4,096 tokens), provided the context window has room. The JSON contains the numbered answer, its citations, and the same literal verification report used by `chatty verify`. Exit status 7 means a quotation failed verification or the retrieved passages supplied insufficient evidence. Scripts can read the report on stdout in either case. Use `--mode exact` for a keyword search or `--max-chars` to adjust the passage text budget. Each object in `citations` can be saved as one JSONL record for `chatty verify --claims`.

When a citation needs repair, Chatty retains the verified statements and asks the model to correct the citations for the remaining statements. The `repair.retained_supported_claims` list contains their original verified citation numbers. Read `verification.claims` for individual verdicts if a repair leaves any citation unresolved. For a table measurement, quote the cell value and copy its row and column labels. When a unit comes from the column heading, the report sets `measurement_unit_in_column` to true.

For factual questions that can be answered with source text, use `chatty ask 'Which instrument measured the primary outcome?' --corpus trial --extractive --json`. Chatty asks the model to select the original report for each question part, offers numbered excerpts from those reports, and copies the selected sentences or labeled table cells. A separate model call checks relevance and coverage. Chatty then resolves each citation against the current index and checks the exact text locally. Abstract-only papers are eligible when their abstracts are indexed as passages.

In extractive mode, exit 0 means every identified part passed both checks. Exit 7 can include verified excerpts for answered parts. Read `parts` for their citation numbers and `missing_parts` for what still needs evidence. Invalid model replies and endpoint failures have separate error codes. The local check establishes that a passage contains the quotation. The model still judges which population, outcome and time point answer the question.

For a short named file, extractive mode offers excerpts throughout the document when the character and context budgets allow. On success or exit 7, `coverage.status` reports `full`, `partial` or `unknown`. For one resolved file, compare `passages_shown_in_full` with `indexed_passages` and check `abstract_only`. Each entry in `visible_passages` counts the quotation characters offered for one evidence handle. Previews and table labels do not count. Even full coverage describes only the indexed text. The original may contain additional material.

Chatty waits for inference until the model finishes or you cancel. The endpoint chooses its reasoning level unless you set `reasoning_effort` or `CHATTY_REASONING_EFFORT`. To bound a job, set `timeout_s` in your configuration or `CHATTY_TIMEOUT_S` in its environment. For ordinary and extractive `ask`, the model calls share that deadline. For `census`, it applies per passage. Interactive chat uses the configured timeout between response reads. Connections, writes, pool acquisition and model metadata requests retain finite timeouts.

When the ranked passages exceed `retrieve --max-chars`, Chatty reserves up to half the text budget for complete passages below the first hit. It considers them in rank order, skipping those too long for the reserve. It spends the rest from the top of the ranking and can include a prefix of one passage. Results retain their original ranks and citation handles. `chatty ask` also applies this policy when fitting the evidence to the model context, after accounting for instructions and space for the reply.

Run `chatty census "Which widths were measured?" --corpus manuals --terms terms.txt --schema fields.json --out census --json` to screen every exact match. The command records verified extractions and exclusions in `census/ledger.jsonl` and coverage in `census/report.json`. Repeat it to resume or include newly indexed documents. Use `--dry-run` for candidate counts, `--max-passages N` to cap new decisions, or `--candidates-only` to export the passages for a calling agent. [Census recipe and input formats](docs/recipes/census.md)

Check a quotation with `chatty verify HANDLE --quote 'Level the base.' --corpus manuals --json`. For many quotations, use `--claims claims.jsonl` and supply one object per line, for example `{"handle":"file:manuals/gauge.pdf#p:2","quote":"Level the base."}`. Optional `value` and `unit` fields check the stated measurement within the quote. The report identifies exact and normalized matches with half-open character offsets into the original chunk. Verification runs offline on SQLite and exits 7 if any claim lacks support.

For table measurements, add `--table-row North --table-column Wet` to check the quoted cell against the indexed row label and column heading. Repeat `--condition '20 °C'` for each condition you want located in the passage or its immediate neighbors in the same paper. The JSONL fields are `table_row`, `table_column`, and `conditions` (a list of strings). Missing conditions or a mismatched cell make the claim unsupported.

For matched quotes, `citation_context` lists the indexed bibliography entries for the passage. It reports indexed references in a single-sentence passage. For a multi-sentence passage, it marks the attribution as inferred when a visible bracketed bibliography label occurs only within the matched sentence. Other markers remain at passage scope, since the index records cited IDs per chunk. A citation marker invites a check of the original source. The report checks literal evidence and leaves its interpretation to the reader.


`search papers` also takes `--year-from` and `--year-to`. Use them when the index contains publication years. Check `metadata_columns.papers` in the corpus status report. Older indexes without a `year` column return an empty result and a warning for year filters.

With `--json`, invalid command arguments exit 2 and write an `invalid_argument` error to stderr. For example, `--mode exakt` reports the supplied value and the allowed modes. An unknown corpus, paper or passage exits 3 and includes `error.details.close_matches`. Inspect `error.remedies` for suggested option values, corpus names or passage identifiers before retrying.

New named corpora default to `research`. Set it explicitly with `chatty corpus create NAME --mode research`, inspect it with `chatty corpus status NAME`, and use `chatty skill --mode research` for its paper workflow. Older corpora use the same default.

Starting with Chatty 0.7.0, `chatty corpus create` places an `AGENTS.md` in the new workspace with a search command for that corpus, including corpora created with `--example`.

Run `chatty skill --recipes` for the [recipe menu](docs/recipes/SKILL.md). Export the complete offline library with `chatty skill --recipes --out ~/.agents/skills/chatty-recipes`. Choose a new directory to preserve existing guides. Use `chatty skill --recipes --check DIR` to check a saved library. These options require a build that lists them in `chatty skill --help`.

Run `chatty skill` to print the agent guide for your installed version, or write it to a skill directory with `chatty skill --out ~/.claude/skills/chatty-corpus/SKILL.md`. Laptop suite 2026.12.3 lacks this command. For that release, read the [bundled guide](https://github.com/lanl/chatty/blob/laptop-2026.12.3/docs/agent-skill/SKILL.md).

#### Shell tool example

Run `chatty skill --shell-hint --corpus demo` with your corpus name to get a single
bounded search command. It validates the name and prints the hint without opening
the corpus or writing any files. Give the agent access to the same corpus registry.

In a Python host using the Chat Completions tools format, append the hint to the
existing shell function description before sending the tools to the model.

```python
import subprocess

hint = subprocess.check_output(
    ["chatty", "skill", "--shell-hint", "--corpus", "demo"], text=True
).strip()
shell = next(tool["function"] for tool in tools if tool["function"]["name"] == "shell")
shell["description"] += "\n" + hint
```

If the client fixes its shell description, paste the output into its project
instructions or your question. The example asks for one passage. Refine the
terms or follow the evidence handle with `chatty context` to check nearby text.

With `chatty retrieve --mode exact --json`, `total_matches` counts every matching passage. Pass `next_offset` as `--offset` until it is null. Semantic and hybrid searches return ranked shortlists.

### Warm retrieval across commands

The first hybrid or semantic search starts a private local worker for the corpus.
Paper search and passage retrieval reuse its embedding models. The worker exits
after 60 seconds idle. An index change, a different corpus, or a different model
environment starts a fresh retrieval context. Exact search reads SQLite directly.

The worker uses authenticated loopback connections. Its private discovery
directory is outside the corpus, including for read-only attachments. Requests
and retrieved passages stay in memory. Set `CHATTY_RETRIEVAL_SERVICE=0` to use
a fresh isolated child process for each command. Chatty also uses that path if
the host cannot start the worker. On Windows, a corpus with its own model cache
also uses a fresh process so it can be moved or deleted immediately after a
query. A shared model cache keeps the usual warm behavior. Set
`CHATTY_RETRIEVAL_SERVICE=1` to keep a corpus-local cache warm until the worker
exits.

**RAG Keyboard Shortcuts (v0.4+):**

| Key | Action |
|-----|--------|
| `Ctrl+I` | Toggle inspect mode (preview context before LLM) |

---

Use `chatty corpus index NAME --dry-run --json` to preview local documents placed
in that corpus’s `sources` directory. Supply `--yes` to append them to the index.

### Follow citations

Use `chatty refs HANDLE --corpus NAME --json` on a paper or passage. Use
`chatty cited-by HANDLE --corpus NAME --json` to find citing papers and their
evidence handles. Export directed edges with `chatty corpus graph NAME --format csv`.
To add identifiable missing papers, preview
`chatty refs HANDLE --missing --fetch --max-papers 5 --corpus NAME --dry-run --json`
and repeat with `--yes`. The collection reports ambiguous, unresolved, and over-budget references.

All three read commands accept `--limit` and `--offset`. The bibliography state
identifies older indexes or sources with missing reference data.

## Tips

### Adjusting Font Size

Font size is controlled by your terminal emulator, not chatty. To increase readability:

**macOS Terminal / iTerm2:**
- `Cmd +` to zoom in, `Cmd -` to zoom out
- Or: Preferences → Profiles → Text → Font size (14-16pt recommended)

**VS Code integrated terminal:**
- `Cmd +` to zoom in
- Or: Settings → Terminal › Integrated: Font Size

**Linux terminals:**
- `Ctrl + Shift +` typically
- Or: Preferences → Profile → Font

### Local Endpoints (LM Studio, Ollama)

When using local endpoints, make sure your `base_url` includes `/v1`:

**LM Studio:**
```toml
base_url = "http://localhost:1234/v1"
```

**Ollama:**
```toml
base_url = "http://localhost:11434/v1"
```

> **Note:** These are the default ports. If you've configured a different port, adjust accordingly.

## Complete Example Config

Create `chatty.toml` in your project directory or `~/.config/chatty/config.toml`:

<details>
<summary>📄 Click to expand full example</summary>

```toml
# chatty configuration
# Config file search order:
#   1. CHATTY_CONFIG env var (explicit override)
#   2. ./chatty.toml (repo-local)
#   3. ~/.config/chatty/config.toml (user default)

# ===============================================================
# REQUIRED: API Endpoint
# ===============================================================

# Base URL for OpenAI-compatible API
base_url = "https://your-endpoint/v1"

# API Key (use ONE of these methods):
# Option 1: Direct key (OK for personal laptop, not for shared systems)
api_key = "your-api-key-here"

# Option 2: Key file (recommended for HPC/shared systems)
# api_key_file = "/home/user/.secrets/chatty-api-key"

# ===============================================================
# MODEL SETTINGS
# ===============================================================

# Model name (depends on your endpoint)
model = "gpt-4.1"

# Ask the endpoint for the selected model's token limit
context_window = "auto"

# Temperature (0.0 = deterministic, 1.0+ = creative)
temperature = 0.2

# ===============================================================
# BEHAVIOR
# ===============================================================

# Enable streaming responses (show tokens as they arrive)
stream = true

# System prompt (sets assistant behavior)
system_prompt = "You are a helpful assistant."

# Optional inference timeout in seconds. CHATTY_TIMEOUT overrides TOML and takes
# precedence over CHATTY_TIMEOUT_S when both environment variables are set.
# timeout_s = 300

# ===============================================================
# TLS / NETWORK (for institutional endpoints)
# ===============================================================

# Custom CA bundle for institutional endpoints
# ca_bundle = "/etc/pki/tls/certs/institutional-ca.pem"

# Disable TLS verification (only for controlled dev environments!)
# verify_tls = false

# HTTP proxy (if required by your network)
# http_proxy = "http://proxy.internal:8080"

# Hosts that bypass the proxy
# no_proxy = "localhost,127.0.0.1"

# ===============================================================
# SESSION PERSISTENCE
# ===============================================================

# Session location options (Ctrl+S to save, Ctrl+L to load):
#   "./sessions"                        # repo-local (default)
#   "~/.config/chatty/sessions"         # user config dir
#   "~/.local/share/chatty/sessions"    # XDG data dir
# session_path = "./sessions"

# ===============================================================
# COPY FALLBACK (for headless HPC)
# ===============================================================

# Where to save copied content when clipboard is unavailable:
#   "./copies"                          # repo-local (default)
#   "~/.config/chatty/copies"           # user config dir
# copy_fallback_path = "./copies"

# ===============================================================
# MARKDOWN EXPORT
# ===============================================================

# Where to save exported Markdown files (Ctrl+E):
#   "./exports"                         # repo-local (default)
#   "~/.config/chatty/exports"          # user config dir
# export_path = "./exports"

# ===============================================================
# TRANSCRIPT LOGGING
# ===============================================================

# Enable JSONL transcript logging (saves all conversations)
# transcript_enabled = false

# Transcript location options:
#   "./transcripts"                     # repo-local (good for development)
#   "~/.config/chatty/transcripts"      # user config dir (default)
#   "~/.local/share/chatty/transcripts" # XDG data dir (for large archives)
# transcript_path = "~/.config/chatty/transcripts"
```

</details>

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) for the contribution policy (DCO sign-off, tests, review) and [CONTRIBUTORS.md](CONTRIBUTORS.md) for contributor credits.

```bash
uv sync --dev
pre-commit install
pytest
```

## Known Limitations

### Reasoning / Thinking Models

Models that expose chain-of-thought reasoning (DeepSeek R1, QwQ, Apriel Thinker, etc.) will output their internal reasoning directly in the response. Chatty does not filter or hide this content because:

- There is no standard format across providers (some use `<think>` tags, others use markers like `[BEGIN FINAL RESPONSE]`, etc.)
- Parsing free-form text for thinking markers is brittle and breaks when models update
- The only robust approach is using structured API responses, which most local/open models don't support

**Workaround:** Use non-reasoning variants of models (e.g., `gpt-4.1` instead of `o3-mini`) if you want cleaner output.

## Windows Support (Experimental)

Chatty should work on Windows, but **has not been tested**. Feedback and bug reports from Windows users are welcome.

### Requirements

- Windows 10 or 11
- **Windows Terminal** (required for proper rendering — legacy `cmd.exe` won't work)
- PowerShell 7+ (recommended) or Windows PowerShell 5.1

### Installation

Use the [Windows x64 laptop installer](#laptop-release-chatty-text-fetch-and-litkit)
above. To develop Chatty from a checkout, follow the base source installation instructions.

### Configuration

**Environment variables** (PowerShell syntax):

```powershell
$env:OPENAI_BASE_URL = "https://your-endpoint/v1"
$env:OPENAI_API_KEY = "your-api-key"
$env:CHATTY_MODEL = "gpt-4.1"
```

**Config file location:**

```
%USERPROFILE%\.config\chatty\config.toml
```

Or use `chatty.toml` in the project directory.

### Known Caveats

1. **Not tested** — There may be edge cases with terminal I/O, keyboard shortcuts, or clipboard handling
2. **Offline install scripts are bash-only** — For air-gapped Windows systems, use WSL or use a wheelhouse built for native Windows and the same Python minor version:
   ```powershell
   $bundle = Join-Path wheelhouse (Get-Content wheelhouse/current)
   python -m pip install --no-index --find-links="$bundle" --require-hashes --force-reinstall -r "$bundle/requirements.lock"
   python -c "import shutil, sys; shutil.copytree(sys.argv[1], sys.prefix + '/share/chatty/tiktoken', dirs_exist_ok=True)" "$bundle/tiktoken"
   ```
3. **Keyboard shortcuts** — Some shortcuts may conflict with PowerShell defaults (e.g., `Ctrl+C` for copy vs interrupt)
4. **Path separators** — Config file paths in `chatty.toml` should use forward slashes (`/`) or escaped backslashes (`\\`)

### Troubleshooting

| Issue | Solution |
|-------|----------|
| Garbled display / missing colors | Use Windows Terminal, not `cmd.exe` |
| Clipboard not working | Chatty will fallback to file-based copy (see `copy_fallback_path` config) |
| `chatty` command not found | Close and reopen Windows Terminal after running the laptop installer |

## License

chatty is released under the MIT License. See [LICENSE](LICENSE) for the full text.

**LANL Copyright Assertion O5064**

© 2026. Triad National Security, LLC. All rights reserved.
This program was produced under U.S. Government contract 89233218CNA000001 for Los Alamos
National Laboratory (LANL), which is operated by Triad National Security, LLC for the U.S.
Department of Energy/National Nuclear Security Administration. All rights in the program are
reserved by Triad National Security, LLC, and the U.S. Department of Energy/National Nuclear
Security Administration. The Government is granted for itself and others acting on its behalf a
nonexclusive, paid-up, irrevocable worldwide license in this material to reproduce, prepare
derivative works, distribute copies to the public, perform publicly and display publicly, and to permit
others to do so.
