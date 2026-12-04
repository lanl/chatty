# Index a folder and retrieve your first passage

The [published laptop installer](../README.md#laptop-release-chatty-text-fetch-and-lanl-litkit) supplies the indexing and retrieval commands below, starting with laptop suite 2026.12.3. To work from a checkout instead, install the indexing tools with Python 3.12 and uv (`uv sync --locked --python 3.12 --extra index`), then activate the environment (`source .venv/bin/activate` or `.venv\Scripts\Activate.ps1`). Earlier suites lack `chatty index`. For those, follow [Advanced / Custom Pipelines](#advanced--custom-pipelines).

## Index and search

With a source build after laptop suite 2026.12.3, run `chatty corpus create demo --example --json` for an offline first search. The wheel includes three open-access computing papers, an excerpt from the NIST guide to SI units, the original source attribution and a prepared index. Run `chatty retrieve '"numerical value and the unit symbol"' --corpus demo --mode exact --json`. On physical page 28, NIST directs the reader to put a space between the numerical value and its unit symbol. A second query, `chatty retrieve '"a README file"' --corpus demo --mode exact --json`, finds the project documentation advice in *Good enough practices in scientific computing*. Exact mode needs no embedding models. Semantic and hybrid modes use the same index once the models are cached.

Run `chatty index "/path/to/your folder"` for your own PDFs, Markdown or UTF-8 text files. To try the bundled three-document example, run these two commands from any directory:

```sh
chatty index --example
chatty retrieve "How do I level the base?"
```

Look for **Rain gauge setup**, **manuals/gauge.pdf, p. 2**, and the passage “Level the base.” Open the second physical page of the PDF to check the citation. Retrieval works without an API key.

For the corresponding JSON commands and citation workflow, run `chatty skill` in a source build after laptop suite 2026.12.3. To save the installed guide, run `chatty skill --out PATH` with your agent's destination filename. For suite 2026.12.3, use its [bundled guide](https://github.com/lanl/chatty/blob/laptop-2026.12.3/docs/agent-skill/SKILL.md).

The first build downloads SPECTER2 and all-MPNet-base-v2 (about 880 MB together). Chatty stores them in a shared Hugging Face cache under `~/.cache/chatty-suite/hf_cache` by default (override with `HF_HOME`), so models are downloaded once across all workspaces and named corpora. A workspace indexed by an earlier release keeps using its own `hf_cache` folder until the shared cache exists. To choose another default workspace, set the top-level `rag_workspace` in `~/.config/chatty/config.toml`. An explicit `CHATTY_RAG_WORKSPACE` takes precedence over `LITKIT_WORKSPACE` and the configured path. `chatty workspace` prints the selection. To manage multiple isolated topic corpora, use `chatty corpus create <name>` and pass `--corpus <name>` to `chatty index`, `chatty retrieve`, `chatty search papers`, `chatty context`, `chatty paper`, `chatty doctor`, and `chatty chat`.

- For scientific PDFs, use `chatty index YOUR_FOLDER --rich` to download IBM Granite-Docling and extract equations, tables and scans. The managed model uses PyTorch. With the pinned PyTorch 2.6 runtime on macOS, PDF conversion runs on CPU and LitKit can still use MPS for embeddings. To prefetch it and both embedding models, run `chatty models --download --with-pdf`. Set `HF_HUB_OFFLINE=1` to require cached models.
- For fast conversion and per-page OCR, use `--pdf-backend fast`. Apple Vision is available on supported Macs. Tesseract requires a local executable and language data. Select an engine with `--ocr-engine vision`, `tesseract`, `auto` or `off`. The importer reports unreadable files and skipped scans.
- To append new documents, run `chatty index YOUR_FOLDER --update`. You can also add a different folder. Keep each source folder at its original path. Existing documents and their citations stay in the index. To index edits or remove deleted documents, build in a fresh workspace.
- Local builds from this checkout index extracted table headers and cells by default. With laptop suite 2026.12.3, set `LITKIT_INCLUDE_TABLES=1` before indexing to enable them. Use `chatty paper <paper-id> --tables --json` to read them. For documents indexed before tables were enabled, build a fresh workspace from the originals. To skip tables in a new build, set `LITKIT_INCLUDE_TABLES=0`.
- Run `chatty doctor --retrieval` to inspect OCR, models and indices offline. `chatty doctor` also checks the configured LLM and, if configured, the text-fetch GROBID endpoint.

## Chat with the corpus

Set the following top-level options in `~/.config/chatty/config.toml`. Create the directory and file if needed. Use your provider's base URL and model ID.

```toml
rag_provider = "litkit"
base_url = "https://api.openai.com/v1"
model = "gpt-4.1"
api_key_file = "~/.config/chatty/api-key"
```

Store the key on its own line in that file. On Linux or macOS, run `chmod 600 ~/.config/chatty/api-key`. To use `OPENAI_API_KEY` instead, omit `api_key_file`. Run `chatty chat` and ask the same question.

## Use a named corpus in Claude Desktop

Install the desktop integration from a checkout with `uv sync --locked --python 3.12 --extra mcp --extra index`. Create and index a named corpus with the same Chatty installation. This integration is available in source builds after laptop suite 2026.12.3.

Download and open the [Chatty desktop extension](../integrations/chatty.mcpb?raw=1) in Claude Desktop. Select the checkout's `.venv/bin/chatty` executable on macOS or `.venv\Scripts\chatty.exe` on Windows. The extension uses the read-only tools. Ask the app to search a corpus, verify a quotation against its evidence handle, or identify the earlier papers cited by a passage.

For a client that accepts an MCP configuration file, use an absolute command path. This example limits the server to the corpus named `manuals`.

```json
{"mcpServers":{"chatty":{"command":"/absolute/path/to/.venv/bin/chatty","args":["mcp","--corpus","manuals"]}}}
```

Repeat `--corpus` to allow more names. Each call has a 120-second time limit, adjustable with `--timeout`. An administrator can add `--allow-writes` to expose creation, collection, missing-reference acquisition, indexing of documents under the corpus’s own sources directory, and deletion. The write tools preview by default and take a boolean confirmation to apply.

## Advanced / Custom Pipelines

The standalone commands below work with laptop suite 2026.11.4 or later (2026.12.2 on Linux) and with the source installation above. They build the same example in a fresh workspace. Use them to customize the importer, archive layout or LitKit indexing parameters.

**Linux or macOS**

```bash
workspace="$(chatty workspace --example)"
export LITKIT_WORKSPACE="$workspace"
export HF_HOME="${HF_HOME:-$HOME/.cache/chatty-suite/hf_cache}"
export LITKIT_FORCE_DEVICE=cpu
```

**Windows PowerShell**

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$env:PYTHONIOENCODING = 'utf-8'
$workspace = chatty workspace --example
$env:LITKIT_WORKSPACE = $workspace
if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $HOME '.cache\chatty-suite\hf_cache' }
$env:LITKIT_FORCE_DEVICE = 'cpu'
```

**All platforms**

```sh
chatty models
chatty models --download
text-fetch corpus import "$workspace/example/documents" --out "$workspace/example/tars/sample.tar.gz"
litkit --build-only --faiss-writer --tar-dir "$workspace/example/tars" --papers-index flat --chunks-index flat
chatty doctor --retrieval
chatty retrieve "How do I level the base?"
```

Replace the sample input with your document folder. Scanned PDF pages need an OCR engine: Apple Vision on macOS 14 or later, or a local Tesseract installation. Suites before 2026.12.3 import only PDFs with a searchable text layer. For native JATS, use `text-fetch tarball create --xml-dir YOUR_XML_FOLDER --out YOUR_ARCHIVE.tar.gz` and pass its containing directory to LitKit.
