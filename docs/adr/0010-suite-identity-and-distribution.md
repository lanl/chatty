# ADR 0010. Chatty Suite naming and distribution

Proposed on 2026-12-16 for lanl/chatty, lanl/text-fetch and lanl/litkit.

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

Suite releases use **Chatty Suite YYYY.MM.N** with a `suite-YYYY.MM.N` tag.
Keep all historical `laptop-` tags and assets addressable. Component versions
are independent. Use the manifest to determine which versions shipped together.

## Possible PyPI distribution

The PyPI projects [chatty](https://pypi.org/project/chatty/) and
[litkit](https://pypi.org/project/litkit/) are unrelated. Keep referring
users to the verified suite installer. Pending approval of names and publisher
accounts, the proposed distribution names are `lanl-chatty`, `lanl-text-fetch`
and `lanl-litkit`, with a `chatty-suite` metapackage for the tested combination.

Before publishing, coordinate changes to wheel names, metadata lookups, extras,
lock files and release checks. Replace Git references in published dependency
metadata and test the wheels in clean environments. Verify the CPU builds and
platform requirements separately from the installer. Use a trusted publisher
for each project once the corresponding PyPI account is ready.
