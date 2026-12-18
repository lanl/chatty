# Chatty Suite releases

Chatty hosts the three application wheels, six pip requirements files (one for each installer
platform, plus two for an existing CPython 3.14 on Linux x86_64 and arm64), the JSON
manifest, the self-contained installers (`install.sh`, `install.ps1`) and runner
evidence together. A suite tag such as `chatty-suite-1.0.0`
identifies one set of bytes independently of the three Python package versions.
The tag points at the Chatty application revision in the manifest. Each release's
notes link the revision of the release tooling and the build and verification runs.

Releases through 2026.12.6 retain their original `laptop-` tags and download
URLs. Keep all published manifests and assets intact. New releases use
`chatty-suite-MAJOR.MINOR.PATCH` with a bare `MAJOR.MINOR.PATCH` in the
manifest. For example, `chatty-suite-1.0.0` appears as **Chatty Suite 1.0.0**.
GitHub's prerelease flag lets us test the final tag and asset URLs before
promotion.

## Reproduce a published release

Use the copy of this directory linked in the release notes. The SHA-256 in
`manifest.sha256` anchors the manifest, which in turn identifies the source commit,
wheel URL and digest of every application, and the exact wheel of every runtime
dependency on each platform. The README pins both self-contained installers to a full Git commit. The release also carries copies whose digests are checked before promotion. Each installer verifies its uv archive, the suite manifest
and its platform requirements file before invoking pip. `--no-index` and explicit
wheel URLs select the intended projects even when the same names exist on PyPI. From 1.0.0 onward,
all six locks must include MCP. The suite requests `chatty[rag,mcp]` and supplies
the suite's LitKit wheel explicitly. For Chatty wheels that provide the indexing command, the resolver enables the pinned
text-fetch wheel’s Docling and OCR extras. In a source checkout, uv reads Git pins from `tool.uv.sources`.

For a future GitHub release built from the renamed distributions, keep the
repository keys in `sources.json` and set `distribution` alongside each
`revision` and `version`. Use `chatty-cli` for `chatty`, `chatty-text-fetch`
for `text-fetch` and `chatty-litkit` for `litkit`. Omitting this field reproduces
the original wheel names. The [package index rehearsal](../packages/README.md)
builds the metapackage separately.

To rebuild the application wheels on Ubuntu 24.04, start in the Chatty repository
at the release-tooling revision. Use the CPython patch version in `.python-version`
and a fresh build environment. For example, for the first suite:

```bash
uv venv --managed-python --python 3.12.12 /tmp/chatty-wheel-build
uv pip install --python /tmp/chatty-wheel-build --only-binary=:all: -r release/build-requirements.txt
gh release download laptop-2026.11.1 -R lanl/chatty -p manifest.json -D dist
/tmp/chatty-wheel-build/bin/python release/prepare.py reproduce dist
```

The builder checks out each full Git SHA in a fresh directory, uses the commit's
timestamp for `SOURCE_DATE_EPOCH`, and builds with pinned backends and disabled
build isolation. Installing a released set only downloads wheels. Resolving against
today's package index is only part of cutting a **new** set.

## Cut the next suite

1. Read each project's contributor and release instructions. Select the source
   revisions and verify that each wheel's metadata version agrees with its CLI.
   Update the application versions and full SHAs in `sources.json`. In `upgrade_from`,
   record the previous tag, manifest digest, and a README commit containing its published
   installer commands. For the first SemVer release, use `laptop-2026.12.6`
   as the upgrade baseline. Select a version using the
   [compatibility policy](../docs/releases.md#compatibility-from-10). Use 0.x
   if the stable contract is still evolving. Set `tag` in `sources.json` and
   update the manifest link and both system-Python lock URLs in the README.
   Update `benchmarks/series/release-features.json` and run
   `python benchmarks/series_index.py`. Keep the measured versions in historical
   registrations. Keep the shell profile marker `# Chatty laptop suite commands`
   so upgrades recognize existing PATH entries and uninstall can remove them.
   If Python changes, update `.python-version`, the POSIX bootstrap's `python_version`, and the README version. Review the starter
   constraints against the upstream locks, especially the Windows FAISS and CPU
   Torch requirements. `SYSTEM_PYTHON` and the `-cp314` CPU Torch wheels in `prepare.py`
   set the system-Python locks; keep `SYSTEM_PYTHON` equal to the `python` entries in
   the preparation workflow.
2. Run **Prepare Chatty Suite release** on the release branch. It runs on PRs that
   change the build inputs and can also be dispatched after the workflow lands
   on main. Linux builds the wheels once. Native runners for Linux x86_64, Linux arm64, macOS arm64 and Windows x64 resolve from
   those wheels with binary-only pip. Linux uses the SHA-256-pinned CPU Torch wheels from PyTorch.
   Two more Linux jobs resolve with CPython `SYSTEM_PYTHON` for the system-Python locks
   (`linux-x86_64-cp314.txt`, `linux-arm64-cp314.txt`).
   Check that the locked manylinux wheel tags support the glibc minimums in the installer and README.
   The assemble job checks all six reports
   against the built wheels and emits `suite-release`.
3. Download that artifact to a new directory. Set the suite tag and manifest
   SHA-256 in `release/install.sh` and `release/install.ps1` (and update uv's
   version and archive SHA-256 if changing uv). Record the manifest digest in
   `release/manifest.sha256` and stage the twelve files (wheels, six locks, manifest,
   and both installers) together as a public GitHub prerelease so the native
   verification jobs can use the advertised tag URLs. The following commands
   use Bash with `prepare_run` set to the successful Actions run ID:

   ```bash
   gh run download "$prepare_run" -R lanl/chatty -n suite-release -D candidate
   (cd candidate && shasum -a 256 manifest.json) > release/manifest.sha256
   tag=$(jq -r .tag candidate/manifest.json)
   revision=$(jq -r '.projects.chatty.revision' candidate/manifest.json)
   gh release create "$tag" candidate/*.whl candidate/*.txt candidate/manifest.json \
     release/install.sh release/install.ps1 \
     -R lanl/chatty --target "$revision" --prerelease --title "Chatty Suite ${tag#chatty-suite-}" \
     --notes "Chatty Suite release candidate. Build run $prepare_run."
   ```

4. Commit the updated installers and manifest digest with `git commit -s`.
   In the next commit, point every README install and lifecycle command to
   `https://raw.githubusercontent.com/lanl/chatty/<full-installer-commit>/release/<installer>`.
   Keep the manifest URL on the suite tag. If the installers change during
   review, repeat the pin update and refresh both copies on the candidate
   prerelease before promotion.
   **Verify published Chatty Suite wheels** runs the literal commands from outside a
   checkout as standard users on all four targets. Only OS tools are on the install
   PATH. The workflow installs Tesseract with English data, as a user would for scanned
   PDFs, and adds only Tesseract to the PATH of the quickstart check. The verifier checks the published installer bytes, all reported wheels,
   symlink collision guards in `~/.local/bin`, shell hygiene (no unsolicited
   Bash dotfiles on zsh-only Macs, fish support, normal dotfile umask),
   fresh-shell command discovery, the managed Python and Chatty's LitKit imports.
   On a fresh install it runs the guide with an empty model cache, builds the
   index from the bundled Markdown, TXT and PDF folder and retrieves a short passage with its PDF filename and physical page, verifies `--status` and `--uninstall`, then installs
   the previous published suite, creates a separate index, user settings and a
   session, and retrieves the same passage before and after upgrade (including
   macOS migration from `~/Library/Application Support/ChattySuite`). It checks
   the file hashes, reopens the session and checks the paths, document counts and
   citations in a managed collection and a read-only attachment. It checks that
   a differently cased name fails and the attachment refuses indexing. It exercises retrieval with an IVF-PQ
   index, and checks reinstall, repair, automatic runtime pruning, and `--clean`. For the first Linux release, the verifier uses the verified candidate with a synthetic prior
   manifest marker to exercise upgrade and data preservation. Evidence identifies this fixture.
   Future releases use the published baseline once it contains the target. All four jobs retain their logs
   as Actions artifacts on failure.
   Two more jobs check the system-Python locks. On Linux x86_64 and arm64, each runs the
   README's commands for its lock in Ubuntu 26.04's own `python3` in a container. It checks
   every installed version against the manifest, runs `pip check` and the three CLIs, and
   downloads the embedding models into the `HF_HOME` the README names. It then disconnects
   the container's network, checks that the network is unreachable, and runs the Torch,
   FAISS and LitKit import probe and the bundled-example check (exact and semantic
   retrieval, a quotation check and an index update).
   All six installations run an MCP client over stdio. Each client checks the
   server version, read-only tools and output schemas, verifies a quotation
   found by exact search and checks that a disallowed corpus is refused.

5. Add release notes to the prerelease with the installer instructions, quickstart,
   manifest digest, source revisions and preparation run URL. Review the release PR
   and its verification results. To promote, dispatch the verification workflow on
   the reviewed revision with the promotion input enabled. For example, after merge:

   ```bash
   gh workflow run laptop-verify.yml -R lanl/chatty --ref main -f promote=true
   ```

   The promotion job runs after the Linux rebuild, all four native verifiers and both
   system-Python checks pass.
   It checks the public asset digests (wheels, locks, manifest, and both
   `install.sh` and `install.ps1`) against the manifest and repository files,
   confirms that the public tag resolves to the Chatty source commit, and
   checks the six evidence files against this run before attaching them and
   marking the suite as latest. It adds the UTC release date and the three
   application versions to the notes, then checks GitHub's latest release.
   If that last check fails, inspect `gh api repos/lanl/chatty/releases/latest --jq .tag_name`
   before retrying. The release may already be public. Do not infer the newest
   release by sorting calendar and semantic versions together.

The evidence JSON files remain available as release assets after Actions
artifact retention expires. The wheel and lock URLs stay the same on promotion.
