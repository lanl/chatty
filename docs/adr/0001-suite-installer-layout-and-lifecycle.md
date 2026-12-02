# ADR 0001: Cross-Platform Suite Installer Layout, Lifecycle, and Linux Support

- **Status:** Proposed
- **Date:** 2026-12-01
- **Affected Repositories:** `lanl/chatty` (`release/`, `README.md`, `.github/workflows/laptop-*.yml`)

## Context

The laptop suite installer (`release/install.sh` and `release/install.ps1`) currently installs verified wheels for `chatty`, `text-fetch`, and `litkit` along with a private CPython 3.12 runtime on `macos-arm64` and `windows-x64`. Under the hood, its supply-chain verification (SHA-256 chain from manifest to every wheel), zero-admin footprint, and atomic symlink switching work well.

However, real-world usage by non-developer researchers reveals several UX problems:

1. **Confusing macOS install location:** `install.sh` installs into `~/Library/Application Support/ChattySuite/bin`. On macOS, `~/Library` is hidden in Finder, `Application Support` is conventionally for GUI app state rather than CLI binaries on `PATH`, the directory name contains a space (a shell quoting hazard for external scripts), and it clashes with Chatty's own XDG/Unix paths (`~/.config/chatty/config.toml` and `~/Chatty/workspace`).
2. **Unbounded disk growth & no uninstall path:** Every upgrade or repair creates a new `runtimes/suite.XXXXXXXX` environment (~1–2+ GB each with PyTorch, FAISS, and Transformers) and never prunes older runtimes. Neither the installer nor the README provides a status, cleanup, or uninstall mechanism.
3. **Opaque output & noisy shell edits:** `curl --silent` and `uv venv --quiet` pause silently during large downloads, then dump raw `shasum`/`pip` output. The installer unconditionally creates `~/.bash_profile` and `~/.bashrc` even on zsh-only Macs, offers no `fish` or `--no-modify-path` support, and ends with a single line that omits `text-fetch`/`litkit`, modified files, and immediate same-shell activation.
4. **No Linux laptop installer:** Users run Linux desktops/workstations in addition to macOS and Windows, but `release/prepare.py` and `release/install.sh` currently reject non-Darwin Unix hosts.
5. **Intimidating install/upgrade invocation:** The README command embeds a 40-character raw Git commit SHA and requires manually finding a new commit-pinned command for every upgrade.

## Decision

### 1. Adopt a standard, space-free XDG layout on macOS and Linux
Separate user-invoked commands from private runtime internals, matching `~/.config/chatty`:

- **Commands on `PATH`:** `~/.local/bin/{chatty,text-fetch,litkit}` (individual symlinks pointing into `$CHATTY_SUITE_HOME/current/<cmd>`, refusing to overwrite unrelated files).
- **Private runtime & managed Python:** `${XDG_DATA_HOME:-$HOME/.local/share}/chatty-suite/` containing:
  - `python/` (managed CPython)
  - `runtimes/suite.<id>/` (immutable versioned venvs)
  - `current` (atomically swapped symlink → `runtimes/suite.<id>/commands`)
  - `tools/` (optional pinned native binaries such as Tesseract, per ADR 0002)
  - `install.log` (full verbose output from the most recent install/upgrade)
- **Overrides:** Support `CHATTY_SUITE_HOME` / `--prefix` and `--bin-dir` for custom/institutional locations.
- **Windows:** Continue using `%LOCALAPPDATA%\ChattySuite` (no spaces in default paths on standard profiles) with matching lifecycle commands and concise progress/summary output.
- **Migration from `Application Support`:** On macOS upgrade, detect existing `~/Library/Application Support/ChattySuite`, replace the legacy `# Chatty laptop suite commands` profile block with `~/.local/bin` (if needed), and remove or offer to clean up the legacy directory after the new runtime passes health checks.

### 2. Extend the suite installer to Linux (`linux-x86_64` and `linux-arm64`)
Linux release and verification work is tracked in [#61](https://github.com/lanl/chatty/issues/61). The macOS and Windows lifecycle changes are tracked in [#60](https://github.com/lanl/chatty/issues/60).
- Generalize `release/install.sh` to support:
  - `Darwin arm64` (macOS 14+)
  - `Linux x86_64` and `Linux aarch64` (glibc-based standard desktop distributions)
- Extend `release/prepare.py`, `manifest.json`, and `release/verify.py` to resolve, pin, and verify Linux platform requirements alongside `macos-arm64` and `windows-x64`.
- Replace macOS-only `plutil` JSON extraction in `install.sh` with a minimal portable fallback (or bootstrap via the verified `uv` + managed Python once fetched, using `plutil`/`python3`/`awk` only for the pre-`uv` manifest tag check).

### 3. Add lifecycle management: pruning, status, cleanup, and uninstall
- Install, clean, and uninstall take an exclusive lock for the suite home. Windows records the selected runtime independently of the user PATH, including installations made with `-NoModifyPath`.
- **Automatic runtime pruning:** After an atomic switch succeeds, retain the newly active runtime plus at most 1 previous runtime (for rollback / in-flight sessions) and delete older `runtimes/suite.*` directories automatically.
- **Lifecycle subcommands / flags:** Provide `install.sh --uninstall` (and expose `chatty-suite status | clean | uninstall` or `chatty doctor --install`):
  - `status`: reports suite tag, tool versions, install paths, and disk footprint.
  - `clean`: removes inactive older runtimes and reports reclaimed space.
  - `uninstall`: removes verified suite-owned entries and deletes the suite home if empty, removes only `~/.local/bin` symlinks owned by Chatty Suite, strips the `# Chatty laptop suite commands` block from shell rc files, and explicitly confirms user config (`~/.config/chatty`) and data (`~/Chatty/workspace`) were preserved.

### 4. Improve installer output, diagnostics, and shell hygiene
- **Structured progress:** Display 5 concise progress steps on stdout; write verbose `shasum`/`ensurepip`/`pip` logs to `install.log` and print the tail automatically on failure (or stream live with `--verbose`).
- **Actionable summary:** Print installed versions for all three tools (`chatty`, `text-fetch`, `litkit`), install paths, modified rc files, and an immediate current-shell `export PATH="$HOME/.local/bin:$PATH"` line (or report "ready now" if `~/.local/bin` is already on `PATH`).
- **Shell hygiene:**
  - Skip rc file edits completely if `~/.local/bin` is already in `$PATH` or `--no-modify-path` is passed.
  - Always configure the user's login shell (`$SHELL`); only update other shells' rc files if those files already exist (stop creating `~/.bash_profile` and `~/.bashrc` on zsh-only Macs).
  - Add `fish` support (`~/.config/fish/conf.d/chatty-suite.fish`) when `~/.config/fish` exists.
  - Do not create user dotfiles under `umask 077`.
- **Pre-flight diagnostics:**
  - Detect Rosetta (`sysctl -n sysctl.proc_translated`) on Apple Silicon and print the exact remediation (`arch -arm64` / Terminal Get Info).
  - Check available disk space before downloading wheels (~3 GB minimum).
  - Hint at `HTTPS_PROXY` / `CURL_CA_BUNDLE` if initial `curl` fetches fail.

### 5. Simplify installer distribution URLs
- Pin bootstrap commands to the full installer commit while release assets are mutable. The native release jobs compare the pinned bytes with the reviewed installers and run the published commands.
- When immutable release publication is enabled and verified for the target release, publish `install.sh` and `install.ps1` as immutable release assets on each GitHub Release tag (verified by `release/promote.py` alongside `manifest.json`) so users run a readable tag URL (`.../releases/download/laptop-YYYY.MM.N/install.sh`) instead of a 40-character raw Git commit SHA.
- *(Follow-up option)* Maintain a Homebrew tap (`brew install lanl/tap/chatty-suite`) for macOS/Linux users who already use Homebrew, while keeping `install.sh` as the zero-prerequisite universal path.

## Consequences

### Positive
- Eliminates hidden `Application Support` paths and spaces in `$PATH`.
- Prevents silent multi-GB disk accumulation across upgrades.
- Brings first-class, uniform installation UX to Linux, macOS, and Windows non-developers.
- Preserves all existing security guarantees (SHA-256 verification, `--no-index --require-hashes`, zero admin rights, atomic switch).

### Trade-offs & Follow-Up Work
- `release/verify.py` must be updated for the new paths, symlink collision checks in `~/.local/bin`, migration from `Application Support`, runtime pruning, uninstall, and Linux CI runners.
- Removing `plutil` as a hard requirement in `install.sh` requires a small portable JSON parsing step for Linux compatibility.
