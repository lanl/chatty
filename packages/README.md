# Rehearse the Python distributions

For installation from PyPI or the managed installer, see the
[installation guide](https://lanl.github.io/chatty/install/).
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

## First PyPI publication

The [components](https://github.com/lanl/chatty/actions/runs/50353397783)
and [suite](https://github.com/lanl/chatty/actions/runs/50355951011)
were published on December 18, 2026. The steps below document that first
release. The publishers are registered. Future versions need new reviewed
artifacts and version pins before running the workflow.

Use [Publish to PyPI](https://github.com/lanl/chatty/actions/workflows/publish-pypi.yml)
on `main`. The default **rehearse** option checks the reviewed files without
publishing. **components** and **suite** target production PyPI. Each upload
uses a separate GitHub environment and requires a deployment review.
Review the commit and file hashes in the run summary before approving.

The first release uses the [tested archive from #261](https://github.com/lanl/chatty/actions/runs/50342630772).
The workflow downloads artifact `17247990152` and [checks its SHA-256](publish.py)
before opening it. It expires on March 18, 2027. If the artifact is unavailable,
review a replacement build and update both the ID and digest in a PR. The
publisher never builds packages. The GitHub release and installer remain separate.

1. Confirm ownership and names per [ADR 0010](../docs/adr/0010-suite-identity-and-distribution.md).
   Set up [pending GitHub publishers](https://pypi.org/manage/account/publishing/)
   for the first three rows below. All use owner `lanl`, repository `chatty`
   and workflow filename `publish-pypi.yml`. Pending publishers do not reserve names.
2. Click **Run workflow**, leave the branch on **main**, select **components**
   under **Publication target**, and click **Run workflow**. Open the run.
   Under **Review deployments**, select the text-fetch and LitKit environments
   and click **Approve and deploy**. Once both succeed, review and approve
   the Chatty deployment. The final job compares the public file hashes.
3. Once a component is published, its pending publisher slot opens up.
   Add the fourth row on PyPI. After all three components are verified,
   run the workflow again with **suite** and approve that deployment.
4. Repeat clean installs from PyPI before advertising the installation commands.

| PyPI project | Version | GitHub environment |
| --- | --- | --- |
| chatty-text-fetch | 0.6.0 | pypi-chatty-text-fetch |
| chatty-litkit | 0.6.0 | pypi-chatty-litkit |
| chatty-cli | 0.10.0 | pypi-chatty-cli |
| chatty-suite | 1.0.0 | pypi-chatty-suite |

After an interrupted upload, start a **new run** with the same target.
Matching public files are skipped. A different file, digest, version or
yanked release stops the first-release workflow for investigation. The suite
requires all six public component files to match. Later releases need their
own reviewed versions and artifacts.
