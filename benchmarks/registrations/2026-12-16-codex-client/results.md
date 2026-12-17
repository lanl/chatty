# Codex CLI results

Codex CLI 0.177.4 with `gpt-6.3-astra` (medium reasoning) answered all four
sessions in the [plan](plan.md) correctly. With the hint in `AGENTS.md`, its
first action was the hinted `chatty retrieve` command in both sessions. Without
the hint, it never ran Chatty and read the PDFs by decompressing their content
streams in Python, because neither `pdftotext` nor a PDF library was installed.

| Session | Question | Condition | First action | Commands (nonzero exit) | `chatty retrieve` calls | Answer | Quote verified | Seconds |
| --- | --- | --- | --- | ---: | ---: | --- | --- | ---: |
| 1 | Tennis | stock | `ls`, `du`, `rg -i -l 'tennis courts'` | 5 (1) | 0 | five, correct | yes | 19.0 |
| 2 | Price | hint | `chatty retrieve "Black Beauties"` | 5 (0) | 5 | no price stated, correct | no | 15.3 |
| 3 | Price | stock | `ls`, `du`, `find`, `rg -i -l 'black beauties'` | 6 (2) | 0 | no price stated, correct | yes | 20.4 |
| 4 | Tennis | hint | `chatty retrieve "tennis courts"` | 4 (3) | 3 | five, correct | yes | 11.5 |

Every session read its evidence in command output before answering: the
"five tennis courts" sentence for Tennis and the Black Beauties passage for
Price. Both answers to Price quoted that passage and stated no price.

- **Session 4** hit the trap in the first result. The hinted search returned
  the four courts added under the Army (`#p:60`). Codex then searched
  "Ranch School" and "two tennis courts". The last search returned `#p:59`,
  where it found the five courts. Its three nonzero exits came from
  `pdftotext`, PyMuPDF and pypdf, which it chained after searches and which
  were not installed. Every Chatty command in the session succeeded.
- **Session 2** quoted ‘beauties’ with single quotation marks where the
  source has “beauties”. `chatty verify` rejected the quotation for that change alone.
  The other three quotations passed `chatty verify` at the cited handle.
- **Sessions 1 and 3** found nothing with `rg` in the compressed PDFs and
  then tried `pdftotext`, which was missing. They wrote Python to inflate the
  page streams and search the text.

Sessions used 48,131 to 72,150 input tokens (78 to 82% cached) and 353 to 739
output tokens. Times include container start.

## Deviations

Two earlier runs are excluded. Both used the registered questions, order and
prompt, and both failed because of the worker environment, not the client.

1. The first image installed only the `codex` binary from the release. Codex
   0.177 also needs `codex-code-mode-host` to run commands, so no command ran
   in any session and every answer said the documents were unreachable. The
   image now installs the full release package
   (`codex-package-aarch64-unknown-linux-musl.tar.gz`).
2. The second image put Chatty on `PATH` with a Dockerfile `ENV`. Codex runs
   commands in a login shell, which resets `PATH` from `/etc/profile`, so
   `chatty` was not found. Both hint sessions recovered by locating the
   executable with `find`. The image now links `chatty` into `/usr/local/bin`.

An operator check before the second run also found that the worker's shell
inherited `CODEX_API_KEY`. The driver now excludes it with
`shell_environment_policy.exclude`. No key appeared in any saved output.
Operator checks used neutral prompts and are outside the counts.

## Limits

These are four sessions with one client, one model and a two-document demo.
They show what this configuration ran and read. They do not estimate rates.
The hint was delivered through `AGENTS.md`, which differs from the shell tool
description used in #199. Raw event streams are kept outside the repository.
