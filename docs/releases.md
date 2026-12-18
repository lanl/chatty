# Releases and benchmarks

A [Chatty Suite release](https://github.com/lanl/chatty/releases) identifies
one tested set of tools. [Chatty Suite 1.0.0](https://github.com/lanl/chatty/releases/tag/chatty-suite-1.0.0)
combines Chatty 0.10.0, text-fetch 0.6.0 and LitKit 0.6.0.
The [PyPI metapackage](https://pypi.org/project/chatty-suite/1.0.0/)
pins the same application versions. The managed installer also pins Python
and the third-party wheels. See [installation options](install.md).

[Chatty Suite 2026.12.6](https://github.com/lanl/chatty/releases/tag/laptop-2026.12.6)
shipped on December 12, 2026 with Chatty 0.9.0, text-fetch 0.6.0 and LitKit
0.6.0. The final `6` counts releases that month. All existing `laptop-` tags,
downloads and manifest hashes remain valid.

Run each command to see its installed version.

```sh
chatty --version
text-fetch --version
litkit --version
```

See [installation management](install.md#manage-your-installation) for
the suite tag, upgrades and removal. Each release manifest records the
source revisions and hashes. The [release guide](https://github.com/lanl/chatty/blob/main/release/README.md)
describes how to reproduce a build.

## Upgrading from 2026.12.6

Run the new [managed installer](https://lanl.github.io/chatty/install/#managed-installer)
and reopen your terminal. Your settings,
sessions and collections carry over. Check a saved agent guide with
`chatty skill --check PATH` before replacing it. The suite now includes MCP.
On Windows, update any saved executable path after an upgrade or repair.
See [desktop setup](laptop-quickstart.md#use-a-named-corpus-in-claude-desktop).

If you maintain a script or agent, check these changes in Chatty 0.10.0.

- CLI reports, errors and MCP structured results carry `response_schema_version`
  equal to `1`. Read the report on stdout even when verification exits with
  status 7. A quotation that drops a unit exponent can now fail verification.
- The default text budget is 8,000 characters for `retrieve`, `context` and
  `search papers` and 16,000 for `paper`. Check for truncation, raise
  `--max-chars` if needed and use `next_offset` to page through exact matches.
- If LitKit is unavailable, hybrid search can fall back to exact matches.
  Check `effective_mode` and `warnings`. Large MCP `ask` reports can set
  `coverage.visible_passages_omitted`. See the [retrieval guide](retrieval.md).

## Semantic Versioning

The suite uses [Semantic Versioning](https://semver.org/) starting with Git
tag `chatty-suite-1.0.0` and manifest version `1.0.0`. The release notes
give the date separately. To find the newest stable release, use
[GitHub’s latest release](https://github.com/lanl/chatty/releases/latest).
Sorting tags numerically would put `2026` ahead of `1`.

Starting with 1.0, the suite version tells you what to expect when upgrading.
The most disruptive change in any of the three tools determines the bump.

| Change from 1.0.0 | Next version | Example |
| --- | --- | --- |
| Patch | 1.0.1 | Fix a quotation check or installer bug without changing the interface. |
| Minor | 1.1.0 | Add an optional flag, JSON field or MCP tool. |
| Major | 2.0.0 | Remove a command, change a required field or require a manual index migration. |

### Compatibility from 1.0

Within a major version, the following guarantees apply to documented
interfaces shipped in the suite.

- **Installation and data.** Supported platforms retain the documented
  install, upgrade, status, repair, cleanup and uninstall procedures.
  Upgrades preserve settings, saved sessions and existing collections.
  Users can reopen and search their corpora without a manual conversion.
- **Commands and configuration.** Existing commands, flags, configuration
  keys and environment variables keep their documented meanings. Scripts
  can depend on documented exit statuses and error codes.
- **JSON and MCP.** Existing tool names, accepted arguments, response fields,
  types and meanings remain compatible. Clients should ignore unknown
  fields. Use structured responses for automation. Terminal layout, prose,
  ranking scores and generated answers can change.

Release notes identify deprecated interfaces and their replacements.
Deprecations keep working until the next major release. Breaking releases
include migration instructions and explain when to back up or rebuild a
collection. Features explicitly marked experimental and internal file layouts
are outside this promise. Check the notes for each 0.x release, where
interfaces may still change.

## Agent benchmarks

Use the [workflow results](https://github.com/lanl/chatty/blob/main/benchmarks/README.md#results-by-workflow)
to compare tasks such as corpus construction, shell discovery, MCP search and
citation verification. Check the [series index](https://github.com/lanl/chatty/blob/main/benchmarks/README.md#series-index)
for the actual versions, models and conditions behind each measurement.
A study may use a development build or an earlier release.
