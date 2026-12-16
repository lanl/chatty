# Configure Chatty

## Model endpoint

Exact searches of the example collection work offline. To use `chatty chat` or `chatty ask`, configure an OpenAI-compatible endpoint. These commands send the prompt and selected context to the configured service.

Store the key in a private file outside your project. On macOS or Linux,
prepare the file before entering the key. These commands refuse to replace
an existing key file.

```bash
(
  umask 077
  set -C
  mkdir -p "$HOME/.config/chatty/keys" &&
    : > "$HOME/.config/chatty/keys/endpoint"
)
```

Check that only your account can read the file (mode `600` on macOS or Linux).
Use a local editor to save the key on a single line. Keep the key out of
shell commands, history and job scripts. On Windows, use a file in your
user profile that only your account can read.

Set your provider’s URL, model and key file path in `~/.config/chatty/config.toml`.
An existing key file can also be used directly.

```toml
base_url = "https://your-endpoint/v1"
api_key_file = "~/.config/chatty/keys/endpoint"
model = "gpt-4.1"
temperature = 0.2
stream = true
system_prompt = "You are a helpful assistant."
```

For a single shell, you can override the endpoint and model with
`OPENAI_BASE_URL` and `CHATTY_MODEL`.

Chatty defaults to `context_window = "auto"`. It asks your endpoint's `/models`
for the selected model's token limit at startup and when you switch models with
`Ctrl+G`. A request already in progress finishes with its original model.
This works for unfamiliar model names when the server reports a limit.
Run `chatty doctor` to see what your endpoint reports. If the limit is unavailable,
Chatty warns and uses 128,000 tokens. Set `context_window` to your deployment's
actual limit if you know it. An explicit value applies to every model you select.

## HPC and institutional networks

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
api_key_file = "~/.config/chatty/keys/endpoint"

# TLS: custom CA bundle for institutional endpoints
ca_bundle = "/etc/pki/tls/certs/institutional-ca.pem"
verify_tls = true  # default; set false only for controlled dev

# Proxy (if required by network)
http_proxy = "http://proxy.internal:8080"
no_proxy = "localhost,127.0.0.1"
```

## Local Endpoints (LM Studio, Ollama)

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

# Store the key in a private file outside the project.
api_key_file = "~/.config/chatty/keys/endpoint"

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
