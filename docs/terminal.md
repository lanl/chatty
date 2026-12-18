# Chatty TUI

[Configure your endpoint](configuration.md) and open the terminal chat interface with `chatty chat`. To discuss a collection, use `chatty chat --corpus demo`.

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

## Known Limitations

### Reasoning / Thinking Models

Models that expose chain-of-thought reasoning (DeepSeek R1, QwQ, Apriel Thinker, etc.) will output their internal reasoning directly in the response. Chatty does not filter or hide this content because:

- There is no standard format across providers (some use `<think>` tags, others use markers like `[BEGIN FINAL RESPONSE]`, etc.)
- Parsing free-form text for thinking markers is brittle and breaks when models update
- The only robust approach is using structured API responses, which most local/open models don't support

**Workaround:** Use non-reasoning variants of models (e.g., `gpt-4.1` instead of `o3-mini`) if you want cleaner output.

## Windows terminal setup

The suite installer supports Windows x64. These notes cover the interactive terminal.

### Requirements

- Windows 10 or 11
- **Windows Terminal** (required for proper rendering — legacy `cmd.exe` won't work)
- PowerShell 7+ (recommended) or Windows PowerShell 5.1

### Installation

Use the [Windows x64 installer](https://github.com/lanl/chatty#installation). To develop Chatty from a checkout, follow the base source installation instructions.

### Configuration

Set `api_key_file` as described in [Configure Chatty](configuration.md).
To override the endpoint and model in PowerShell, use the following variables.

```powershell
$env:OPENAI_BASE_URL = "https://your-endpoint/v1"
$env:CHATTY_MODEL = "gpt-4.1"
```

**Config file location:**

```
%USERPROFILE%\.config\chatty\config.toml
```

Or use `chatty.toml` in the project directory.

### Known Caveats

1. **Offline install scripts are Bash-only** — For air-gapped Windows systems, use WSL or a wheelhouse built for native Windows and the same Python minor version. Run these commands in a fresh virtual environment. Older bundles install the `chatty` distribution, which shares files with `chatty-cli`.
   ```powershell
   $bundle = Join-Path wheelhouse (Get-Content wheelhouse/current)
   python -m pip install --no-index --find-links="$bundle" --require-hashes --force-reinstall -r "$bundle/requirements.lock"
   python -c "import shutil, sys; shutil.copytree(sys.argv[1], sys.prefix + '/share/chatty/tiktoken', dirs_exist_ok=True)" "$bundle/tiktoken"
   ```
2. **Keyboard shortcuts** — Some shortcuts may conflict with PowerShell defaults (e.g., `Ctrl+C` for copy vs interrupt)
3. **Path separators** — Config file paths in `chatty.toml` should use forward slashes (`/`) or escaped backslashes (`\\`)

### Troubleshooting

| Issue | Solution |
|-------|----------|
| Garbled display / missing colors | Use Windows Terminal, not `cmd.exe` |
| Clipboard not working | Chatty will fallback to file-based copy (see `copy_fallback_path` config) |
| `chatty` command not found | Close and reopen Windows Terminal after running the suite installer |
