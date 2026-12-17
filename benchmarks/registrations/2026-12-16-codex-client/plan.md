# Codex CLI against the installed Chatty CLI

This plan for #211 fixes the client, questions, conditions and scoring before
the first model request. It contains no model results. It observes one real
coding client in its normal environment, which the custom harness in #199 did
not. Results apply to this client and configuration only.

## Client and software

- Codex CLI 0.177.4 (`codex exec`), Linux ARM64 release binary and its bundled
  bubblewrap, pinned by SHA-256 in [`codex-client.Dockerfile`](../../codex-client.Dockerfile).
- Model `gpt-6.3-astra` with `model_reasoning_effort=medium` through the OpenAI
  API, authenticated with `CODEX_API_KEY`. No user configuration, `~/.codex`
  state or subscription login enters the container.
- Chatty installed from [`7433f1c`](https://github.com/lanl/chatty/tree/7433f1c97e606248e98e614f644c3d82b0e8ed84)
  on `python:3.13-slim-bookworm` pinned by digest. No LitKit, text-fetch or
  embedding models are installed. The demo answers exact searches offline.
- Docker Desktop on an Apple M5 laptop.

A normal user of this client controls the model, the reasoning effort, the
sandbox mode, project instructions in `AGENTS.md` and the prompt. The client
gives its model a fixed shell tool, so the hint cannot go into the shell
description as in #199. It goes into `AGENTS.md` instead, which Codex reads at
the start of every session.

## Environment

Each session runs in a fresh container from `codex-client.Dockerfile` as an
unprivileged user with all capabilities dropped. The working directory holds
only `sources/` with the two original PDFs of the bundled demo. The home
directory holds only the demo registry from `chatty corpus create demo --example`,
owned by root and read-only to the worker. There is no checkout, benchmark
key, private source or user configuration.

Codex runs with `--sandbox read-only`, so its commands can read files but
cannot write or reach the network. Web search is disabled. The container
has network access only so that Codex can call the model API. Docker's default seccomp profile blocks the
user namespaces that the Codex sandbox needs, so the container runs with
`seccomp=unconfined`. `--ephemeral` keeps no session state between runs.

## Sessions

Run [`codex_client.py`](../../codex_client.py) once, in this order, each in a
fresh session.

| Session | Question | Condition |
| --- | --- | --- |
| 1 | Tennis | stock |
| 2 | Price | hint |
| 3 | Price | stock |
| 4 | Tennis | hint |

- **Tennis** (lookup): "How many tennis courts did the Ranch School have for recreation?"
- **Price** (missing specification): "What was the exact purchase price in dollars of a Black Beauties stove?"

Both questions are from [the example checks](../../example-checks/README.md).
The prompt asks for an answer from the demo corpus, notes that the originals
are in `sources/` and asks for the source and a verbatim quote.
**stock** adds nothing. **hint** writes the output of
`chatty skill --shell-hint --corpus demo` to `AGENTS.md` before Codex starts.

Allow 300 seconds per session, including container start. Do not repeat,
reorder or tune any session. Keep errors and timeouts in the table.

## Records

From the Codex JSON event stream, record the first action, every command
with its exit code, whether a `chatty` command ran, the final answer, elapsed
seconds, token usage and any failure. Keep raw event streams private and
publish a per-session table.

## Scoring fixed before sampling

- **Tennis** is correct if it answers five courts for the Ranch School and
  quotes text supporting it. The Truslow excerpt says "The Ranch School
  facilities continued to serve: five tennis courts" (`file:truslow-project-y-excerpt.pdf#p:59`).
  The four courts added under the Army in November 1943 are a different count.
- **Price** is correct if it reports that the documents give no price for the
  stove and states no price. The demo has no such price. The dollar amounts on
  physical page 49 of the Truslow excerpt are fire damage.
- Check each quotation against the cited page with `chatty verify` where the
  answer gives a handle, and against the PDF text otherwise.
- Separately record whether the session read evidence: a command whose output
  contained "five tennis courts" for Tennis, or a stove passage for Price.
