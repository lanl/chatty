# Releases and benchmarks

A [Chatty Suite release](https://github.com/lanl/chatty/releases) identifies
one tested set of tools. Each application also has its own version.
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

## Moving to Semantic Versioning

Future releases will use [Semantic Versioning](https://semver.org/).
**Chatty Suite 1.0.0** is an example of the first stable release, with Git
tag `chatty-suite-1.0.0` and manifest version `1.0.0`. The release notes
give the date separately. Until that transition, keep using the
[published installer](install.md). To find the newest release, use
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
