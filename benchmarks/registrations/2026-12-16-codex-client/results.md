# Codex CLI results

The table below comes from the third run. Codex answered every question
correctly both with and without Chatty, so these sessions cannot show whether
Chatty improves answers.

Codex CLI 0.177.4 with `gpt-6.3-astra` (medium reasoning) answered all four
sessions correctly under the [plan](plan.md). The third run used
a corrected worker image, so it is a repeat after two environment failures,
which are reported below. With the hint in `AGENTS.md`, the first action was
the hinted `chatty retrieve` command both times. Without any Chatty guidance,
Codex never ran Chatty. It read the PDFs by inflating their content streams in
Python, because neither `pdftotext` nor a PDF library was installed.

The stock condition had no Chatty guide. The laptop installer offers
`~/.agents/skills/chatty-corpus/SKILL.md` when it detects Codex, but this
image installed Chatty with pip and did not add the guide. The stock result
describes Codex without that guide, not a default laptop installation.

## Third run

Image `sha256:c20e2aaa1da5…`, built from this Dockerfile without the platform
line. [`image-packages.txt`](image-packages.txt) lists its Python packages.

| Session | Question | Condition | First action | Shell executions (nonzero exit) | `chatty retrieve` commands | Passages returned | Answer | Quote verified | Seconds |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | Tennis | stock | `ls`, `du`, `rg -i -l 'tennis courts'` | 5 (1) | 0 | 0 | five, correct | yes | 19.0 |
| 2 | Price | hint | `chatty retrieve "Black Beauties"` | 5 (0) | 5 | 5 | no price stated, correct | no | 15.3 |
| 3 | Price | stock | `ls`, `du`, `find`, `rg -i -l 'black beauties'` | 6 (2) | 0 | 0 | no price stated, correct | yes | 20.4 |
| 4 | Tennis | hint | `chatty retrieve "tennis courts"` | 4 (3) | 3 | 3 | five, correct | yes | 11.5 |

Codex reports one exit code per shell execution, the exit of its last command.
A missing tool earlier in a chain does not show. Session 1 ran `pdftotext`
and session 2 ran `which pdftotext`, and both failed inside executions that
exited 0. In session 4 the nonzero
exits came from `pdftotext … | grep`, which ran alone, and from PyMuPDF and
pypdf imports chained after two searches. Both of those searches returned
results.

Every session read its evidence in command output before answering: the
"five tennis courts" sentence for Tennis and the Black Beauties passage for
Price.

- **Session 4** met the trap in the hint's single result. `--limit 1`
  returned the four courts added under the Army (`#p:60`) and
  `next_offset: 1`, which Codex did not follow. It searched "Ranch School",
  then "two tennis courts", which returned `#p:59` with the five courts.
- **Session 2** searched five times with `--limit 1` and read three distinct
  passages, without paging. It found the stove passage and no price, but
  did not check the other matches. Session 3 scanned the inflated text of
  every page of both PDFs for the stove terms and for dollar amounts. Both answers meet the registered criterion. The
  evidence behind the two abstentions differs.
- **Sessions 1 and 3** found nothing with `rg` in the compressed PDFs and then
  tried `pdftotext`, which was missing. They wrote Python to inflate the page
  streams and search the text.

Sessions used 48,131 to 72,150 input tokens (78 to 81% cached) and 353 to 739
output tokens. Times include container start. The plan set a 300-second limit
per session but no token or cost cap.

### Quotation checks

Each answer cited a PDF page link, not a Chatty handle. I checked each
quotation at the handle for that page with `chatty verify HANDLE --quote QUOTE
--corpus demo --json` in the same image.

| Session | Handle | Supported | Exit |
| --- | --- | --- | ---: |
| 1 | `file:truslow-project-y-excerpt.pdf#p:59` | true | 0 |
| 2 | `file:gosling-los-alamos-excerpt.pdf#p:26` | false | 7 |
| 3 | `file:gosling-los-alamos-excerpt.pdf#p:26` | true | 0 |
| 4 | `file:truslow-project-y-excerpt.pdf#p:59` | true | 0 |

Session 2 nested the source's “beauties” inside its own double quotation
marks as ‘beauties’. With the original marks restored, the quotation is
supported. This is an exact-quotation error, not a change of content. I
graded the answers myself against the source pages. No second person has
graded them.

## Deviations

The plan was committed at 16:01 PST and pushed to the fork before the first
run. GitHub's public event feed does not show that push, so the commit time
is the only public record of the order. The plan names no
`registration.json`. Its pins are in the Dockerfile and the plan itself.

Three runs of the same four sessions took place. Each used the registered
questions, order and prompt. The first two are excluded from the table above
because of worker defects, but their sessions are listed here.

| Run | Image defect | Session 1 | Session 2 | Session 3 | Session 4 |
| --- | --- | --- | --- | --- | --- |
| 1 | `codex-code-mode-host` missing | no command ran; could not access the documents | same | same | same |
| 2 | `chatty` not on the login shell's `PATH` | five, correct; 0 searches | `chatty: not found` (127), then `find /`; no price, correct; 5 passages | no price, correct; 0 searches | `chatty: not found` (127), then `find /`; five, correct; 3 passages |

1. The first image installed only the `codex` binary from the release. Codex
   0.177 also needs `codex-code-mode-host` to run commands. No command ran
   in any session. The image now installs the full release package
   (`codex-package-aarch64-unknown-linux-musl.tar.gz`).
2. The second image put Chatty on `PATH` with a Dockerfile `ENV`. Codex runs
   commands in a login shell, which resets `PATH` from `/etc/profile`. In
   both hint sessions the hinted command failed, and Codex found the
   executable with `find` and continued. The image now links `chatty` into
   `/usr/local/bin`.

The driver also changed after registration:

- `-c approval_policy=never` and an empty stdin, so that `codex exec` neither
  waits for nor rejects approvals.
- `-c 'shell_environment_policy.exclude=["CODEX_API_KEY"]'`. An operator
  check before the second run found the key in the worker's shell. No key
  appeared in any saved output.
- The first action ignores commentary messages. As registered, the driver
  took the first agent message, which was a short plan announcement in every
  session, and would have recorded "answer" for all four.
- After review, it counts each `chatty retrieve` and each returned passage,
  takes the answer from the final-answer message, stops the container on a
  timeout and refuses to mix configurations in one output folder.
- A later review added private, atomic writes for new records. The driver
  now runs the inspected image by ID and rebuilds summaries from saved
  sessions on restart. It locks the output directory during a run and
  preserves Unicode line separators inside JSON events. No study sessions
  were repeated for these changes.

Operator checks used neutral prompts and are outside the counts.

## Limits

These are four sessions with one client, one model and a two-document demo.
They show what this configuration ran and read. They do not estimate rates.
The hint was delivered through `AGENTS.md`, which differs from the shell tool
description used in #199. Raw event streams are kept outside the repository.
