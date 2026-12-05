# Index a folder and retrieve your first passage

The [published laptop installer](../README.md#laptop-release-chatty-text-fetch-and-lanl-litkit) supplies the Los Alamos demo and everything else on this page except Tesseract and the desktop integration, starting with laptop suite 2026.12.4. To work from a checkout instead, install the indexing tools with Python 3.12 and uv (`uv sync --locked --python 3.12 --extra index`), then activate the environment (`source .venv/bin/activate` or `.venv\Scripts\Activate.ps1`).

Laptop suite 2026.12.3 includes the earlier rain-gauge demo. If you installed that suite, follow its [versioned quickstart](https://github.com/lanl/chatty/blob/3612d5be0421546940b5701525a4d8cb9f212e5a/docs/laptop-quickstart.md).

## Index and search

F. G. Gosling’s 31-page selection follows the Einstein letter, daily life at Oak Ridge, Hanford and Los Alamos, and the transition to the civilian Atomic Energy Commission. Edith C. Truslow’s 70-page selection covers land acquisition, the town’s housing and services, schools, recreation, and personnel. The PDFs preserve the selected pages in original order. The manifest lists each section and maps the physical pages of each selection to the original PDF and printed page.

### Search the prepared demo offline

Run `chatty corpus create demo --example`. It installs the PDFs and a searchable index. You can explore the collection without downloading models or installing an OCR engine.

| Search | What to look for |
| --- | --- |
| `chatty retrieve '"Black Beauties"' --corpus demo --mode exact` | Why residents used hotplates in their kitchens. Gosling selection p. 26, original PDF p. 77. |
| `chatty retrieve '"ice skating pond"' --corpus demo --mode exact` | Two campsites that came with the Ranch School. Truslow selection p. 59, original PDF p. 105. |
| `chatty retrieve '"Pee Wee PX"' --corpus demo --mode exact` | What the town’s smaller post exchange sold. Truslow selection p. 43, original PDF p. 87. |

### Build the demo and try OCR

Install Tesseract with English language data. Run the commands below from a fresh workspace. Chatty reads Gosling’s digital PDF, then runs OCR on the original page images in the Truslow selection. That scan already has an old text layer that mixes columns and splits words. The import reports the engine and number of pages on which it recognized text. On a supported Mac you can also try `chatty index --example --ocr-engine vision` in a fresh workspace.

```sh
chatty index --example
chatty retrieve "What were the Black Beauties in Los Alamos kitchens?"
```

Open page 26 of `gosling-los-alamos-excerpt.pdf` in the workspace’s `example/los-alamos` directory to compare the passage with the caption. For your own scan with an unreliable text layer, run `chatty index YOUR_SCAN.pdf --pdf-backend fast --ocr force --ocr-engine tesseract` in a fresh workspace.

For the corresponding JSON commands and citation workflow, run `chatty skill`. To save the installed guide, run `chatty skill --out PATH` with your agent's destination filename. For suite 2026.12.3, use its [bundled guide](https://github.com/lanl/chatty/blob/laptop-2026.12.3/docs/agent-skill/SKILL.md).

The first build downloads SPECTER2 and all-MPNet-base-v2 (about 880 MB together). Chatty stores them in a shared Hugging Face cache under `~/.cache/chatty-suite/hf_cache` by default (override with `HF_HOME`), so models are downloaded once across all workspaces and named corpora. A workspace indexed by an earlier release keeps using its own `hf_cache` folder until the shared cache exists. To choose another default workspace, set the top-level `rag_workspace` in `~/.config/chatty/config.toml`. An explicit `CHATTY_RAG_WORKSPACE` takes precedence over `LITKIT_WORKSPACE` and the configured path. `chatty workspace` prints the selection. To manage multiple isolated topic corpora, use `chatty corpus create <name>` and pass `--corpus <name>` to `chatty index`, `chatty retrieve`, `chatty search papers`, `chatty context`, `chatty paper`, `chatty doctor`, and `chatty chat`.

- For scientific PDFs, use `chatty index YOUR_FOLDER --rich` to download IBM Granite-Docling and extract equations, tables and scans. The managed model uses PyTorch. With the pinned PyTorch 2.6 runtime on macOS, PDF conversion runs on CPU and LitKit can still use MPS for embeddings. To prefetch it and both embedding models, run `chatty models --download --with-pdf`. Set `HF_HUB_OFFLINE=1` to require cached models.
- For fast conversion and per-page OCR, use `--pdf-backend fast`. Apple Vision is available on supported Macs. Tesseract requires a local executable and language data. Select an engine with `--ocr-engine vision`, `tesseract`, `auto` or `off`. The importer reports unreadable files and skipped scans.
- To append new documents, run `chatty index YOUR_FOLDER --update`. You can also add a different folder. Keep each source folder at its original path. Existing documents and their citations stay in the index. To index edits or remove deleted documents, build in a fresh workspace.
- Chatty indexes extracted table headers and cells by default, starting with laptop suite 2026.12.4. With suite 2026.12.3, set `LITKIT_INCLUDE_TABLES=1` before indexing to enable them. Use `chatty paper <paper-id> --tables --json` to read them. For documents indexed before tables were enabled, build a fresh workspace from the originals. To skip tables in a new build, set `LITKIT_INCLUDE_TABLES=0`.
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

Install the desktop integration from a checkout with `uv sync --locked --python 3.12 --extra mcp --extra index`. Create and index a named corpus with the same Chatty installation. The laptop suite doesn't include the `mcp` extra, so the integration needs a checkout.

Download and open the [Chatty desktop extension](../integrations/chatty.mcpb?raw=1) in Claude Desktop. Select the checkout's `.venv/bin/chatty` executable on macOS or `.venv\Scripts\chatty.exe` on Windows. The extension uses the read-only tools. Ask the app to search a corpus, verify a quotation against its evidence handle, or identify the earlier papers cited by a passage.

For a client that accepts an MCP configuration file, use an absolute command path. This example limits the server to the corpus named `manuals`.

```json
{"mcpServers":{"chatty":{"command":"/absolute/path/to/.venv/bin/chatty","args":["mcp","--corpus","manuals"]}}}
```

Repeat `--corpus` to allow more names. Each call has a 120-second time limit, adjustable with `--timeout`. An administrator can add `--allow-writes` to expose creation, collection, missing-reference acquisition, indexing of documents under the corpus’s own sources directory, and deletion. The write tools preview by default and take a boolean confirmation to apply.

## Advanced / Custom Pipelines

The standalone commands below build the history example in a fresh workspace. They embed both papers and passages on the CPU, eight passages at a time to limit memory use. Use them to customize the importer, archive layout or LitKit indexing parameters.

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
text-fetch corpus import "$workspace/example/los-alamos/gosling-los-alamos-excerpt.pdf" --pdf-backend fast --ocr off --out "$workspace/example/tars/gosling-los-alamos-excerpt.tar.gz"
text-fetch corpus import "$workspace/example/los-alamos/truslow-project-y-excerpt.pdf" --pdf-backend fast --ocr force --ocr-engine tesseract --out "$workspace/example/tars/truslow-project-y-excerpt.tar.gz"
litkit --build-only --faiss-writer --tar-dir "$workspace/example/tars" --papers-index flat --chunks-index flat --embed-devices cpu --chunk-embed-bs 8
chatty doctor --retrieval
chatty retrieve "What were the Black Beauties in Los Alamos kitchens?"
```

Replace the sample input with your document folder. Scanned PDF pages need an OCR engine: Apple Vision on macOS 14 or later, or a local Tesseract installation. Suites before 2026.12.3 import only PDFs with a searchable text layer. For native JATS, use `text-fetch tarball create --xml-dir YOUR_XML_FOLDER --out YOUR_ARCHIVE.tar.gz` and pass its containing directory to LitKit.
