# Rehearse the Python distributions

The [GitHub installer](https://github.com/lanl/chatty#installation) remains
the supported installation route while publisher setup is pending.
The [Python distributions workflow](../.github/workflows/packages.yml) runs
without publishing rights. It builds four source archives and wheels, checks
their metadata and runs clean installs on Linux x86_64 and ARM64, macOS ARM64
and Windows x64.

From a clean Chatty checkout with uv and GitHub CLI, choose a new output
directory and run the following in Bash.

```bash
python_version=$(cat release/.python-version)
uv run --no-project --python "$python_version" python packages/build_distributions.py dist
tag=$(uv run --no-project --python "$python_version" python -c 'import json; print(json.load(open("release/sources.json"))["tag"])')
gh release download "$tag" -R lanl/chatty -p manifest.json -D dist
uv run --no-project --python "$python_version" python packages/check_install.py dist dist/manifest.json
```

The build fetches the two commits in `tool.uv.sources` and builds wheels
from the source archives with uv source overrides disabled. The installation
test verifies the GitHub manifest digest and offers pip only the candidate
wheels and the corresponding hash-pinned third-party CPU wheels. It installs
each application and then the metapackage, each in its own environment.
It checks dependencies, command names and versions, the agent guide,
FAISS, CPU PyTorch and MCP over stdio with a bundled example.

This tests the known CPU dependency set. A normal index install may select
other versions or download CUDA dependencies on Linux. The package index
does not supply system tools such as Tesseract or embedding model weights.

## Before a public upload

1. Confirm ownership, name availability and version ordering on each index.
   Follow [ADR 0010](../docs/adr/0010-suite-identity-and-distribution.md).
   Configure narrowly scoped Trusted Publishers and protected GitHub
   environments separately for TestPyPI and PyPI.
2. Review the exact commits and the eight artifacts. Record their SHA-256
   digests. Use a dedicated publishing workflow with explicit approval.
   The PR workflow only rehearses the build and install.
3. Test on TestPyPI first. Upload `chatty-text-fetch` and `chatty-litkit`,
   then `chatty-cli`, then `chatty-suite`. Fetch only those four wheels
   from TestPyPI with dependency resolution disabled. Verify their digests
   and repeat the installation checks using the downloaded wheels. Keep
   third-party dependencies separate from the test index.
4. After approval for PyPI, publish the verified artifacts in the same
   order and repeat clean installs from PyPI before advertising commands.
   Preserve GitHub release assets, tags and installer pins.
