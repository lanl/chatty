# Releases and benchmarks

A [Chatty Suite release](https://github.com/lanl/chatty/releases) identifies
one tested set of tools. Its calendar version is independent of each
application’s version. For example, Chatty Suite 2026.12.6 contains
Chatty 0.9.0, text-fetch 0.6.0 and LitKit 0.6.0. Earlier download URLs
use the original `laptop-` tags and remain valid.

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

## Agent benchmarks

Use the [workflow results](https://github.com/lanl/chatty/blob/main/benchmarks/README.md#results-by-workflow)
to compare tasks such as corpus construction, shell discovery, MCP search and
citation verification. Check the [series index](https://github.com/lanl/chatty/blob/main/benchmarks/README.md#series-index)
for the actual versions, models and conditions behind each measurement.
A study may use a development build or an earlier release.
