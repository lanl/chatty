# ADR 0010. Chatty Suite naming and distribution

Partially implemented for lanl/chatty, lanl/text-fetch and lanl/litkit.
Proposed on 2026-12-16. Distribution names first approved on 2026-12-17
and revised on 2026-12-18.

## Context

The application now supports search, collection management, chat and agents.
The installer distributes three applications and also supports desktops and
Linux containers. The old release title described just one kind of computer.

## Decision

Use **Chatty Suite** for the whole distribution. **Chatty** is the primary
application and `chatty chat` opens the **Chatty TUI**. **text-fetch**
acquires and converts documents. **LitKit** indexes them and retrieves
passages. Keep the three command names, Python imports and repositories.

The suite lives in lanl/chatty. It owns the installers, the release manifest,
the [release process](../../release/README.md), and the
[documentation site](https://lanl.github.io/chatty/). Keep the verified
installation commands in the README and include them in the site from there.
The component repositories own their detailed command and API references.

Use [Semantic Versioning](https://semver.org/) starting with
**Chatty Suite 1.0.0**, which has Git tag `chatty-suite-1.0.0` and
manifest version `1.0.0`. Record the UTC release date and all three component
versions separately in the release notes. The full prefix identifies the
product in download URLs, logs and benchmark records. Keep historical
`laptop-YYYY.MM.N` tags, assets, digests and benchmark inputs intact.

Choose the bump by the impact on the [suite interfaces](../releases.md#compatibility-from-10).
The applications retain independent versions. Mark the promoted
release as latest explicitly because calendar versions sort above 1.x.
Before publishing a metapackage, check version ordering for that distribution
on its package index.

## PyPI distribution names

The PyPI projects [chatty](https://pypi.org/project/chatty/) and
[litkit](https://pypi.org/project/litkit/) are unrelated. Keep referring
users to the verified suite installer until the PyPI packages are published.

Use the `chatty-` prefix so users can find the whole family on PyPI.
The application remains **Chatty**. The `-cli` suffix in `chatty-cli`
reflects how users launch its interfaces through the `chatty` command.
For example, `chatty chat` opens the TUI and `chatty mcp` starts the MCP
server when the MCP extra is installed.

| Approved PyPI distribution | Command | Python import | Purpose |
| --- | --- | --- | --- |
| `chatty-cli` | `chatty` | `chatty` | Chatty application |
| `chatty-text-fetch` | `text-fetch` | `text_fetch` | Acquisition and conversion |
| `chatty-litkit` | `litkit` | `litkit` | Indexing and retrieval |
| `chatty-suite` | All three | No additional module | Metapackage pinning the tested component versions |

These names apply to future PyPI distributions. The GitHub release of
Chatty Suite 1.0.0 retains its existing wheel names.

Confirm the PyPI publisher accounts and project availability before publication.
Coordinate changes to wheel names, metadata lookups, extras,
lock files and release checks. Replace Git references in published dependency
metadata and test the wheels in clean environments. Verify the CPU builds and
platform requirements separately from the installer. Use a trusted publisher
for each project once the corresponding PyPI account is ready.
