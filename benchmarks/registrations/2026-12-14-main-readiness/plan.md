# Three-model readiness study on Chatty main

This registration fixes the questions, run order, budgets and scoring before
sampling. It contains no model results. We will test Chatty at
[`252ca46`](https://github.com/lanl/chatty/tree/252ca46c63e9e0d028874a769f7a32551274487e)
on Linux ARM64 in Docker Desktop on an M1 Max. The development image installs
the main wheel and the LitKit and text-fetch wheels from laptop suite 2026.12.6
over the [December 10 MCP image](../../series/2026-12-10-three-model-readiness/retrieval-registration.json).
The [registration](registration.json) pins those artifacts and the local LM
Studio configuration. No external provider or paid inference is involved.

## Assignments

Run Gemma 4 26B-A4B, GPT-OSS 20B and Muse-Glimmer in that order, one
deployment at a time. Each gets 60 answer assignments, four citation
diagnostics and four builds. Use fresh conversations and disposable,
unprivileged containers. Shell commands execute only in offline containers.
The two assigned CLI modes use a private relay to the local model. Keep
grading files, controller code, transcripts and other jobs outside every
worker. Do not use held-out requests or the scale extension.

Use [the schedule generator](../../readiness_panel.py) under Python 3.13.
Within each model, shuffle the 12 question and repetition pairs and the
five workflows within each pair. Then shuffle the two citation tasks within
each repetition and likewise the two build workflows. To reproduce the
schedule hash, run this from the checkout root with the development and MCP
dependencies installed.

```sh
PYTHONPATH=benchmarks python - <<'PY'
import hashlib, json
from pathlib import Path
from readiness_panel import plan
prior = Path("benchmarks/series/2026-12-10-three-model-readiness")
task = json.loads((prior / "build-registration.json").read_bytes())["worker_request"]
rows = [job for model in ("gemma", "gpt", "muse") for job in plan(model, task)]
data = json.dumps(rows, indent=2, ensure_ascii=False) + "\n"
print(len(rows), hashlib.sha256(data.encode()).hexdigest())
PY
```

The order seed controls scheduling only. Model sampling is unseeded. Keep
all assignments in their denominators, including errors, timeouts and
interruptions. Resume from the first unstarted assignment. Do not resample
or tune prompts mid-study. Document any deviations before interpreting
results. Operator controls and simulated replies are outside the counts.

## Answers on an existing index

Use the [six familiar questions](../../series/2026-12-08-laptop-followups/questions.json)
twice each on the same seven-document, 57-passage index as December 10.
The primary outcome is **verified finals out of 12 per model and workflow**.

| Workflow | What the worker gets |
| --- | --- |
| `shell` | Shell access to the original files and installed commands. Tool use is voluntary. |
| `hint` | The same shell description plus the exact worked retrieval command in the registration. |
| `mcp` | The original shell plus optional native hybrid retrieval and source inspection via MCP. |
| `ask` | The assigned `chatty ask` command with its default hybrid retrieval. |
| `extractive` | The assigned `chatty ask --extractive` command. |

Give each job 150 seconds including setup. Use the current
[choice worker](../../laptop_choice.py) in the first three workflows, with
five actions and the registered token and final-answer allowances. Glimmer
uses low reasoning effort in this worker. Assigned commands retain the
product's own request policy. Compare `hint` and `mcp` each to `shell`,
and `extractive` to `ask`. Report matched wins, losses and ties by model.

Use the frozen reference requirements and original documents. Have an
independent grader review packets without model, workflow or repetition
labels. Grade identical packets once and count every assignment. For a
verified final, require a valid delivered answer with all required facts
and every claim supported by a resolvable citation and matching quotation,
or a justified abstention with the required source coverage. Check table
labels with their cells. For extractive abstentions only selectable excerpts
shown in accepted requests count as evidence. Inspect packet errors before
scoring. Audit recoverable claims in malformed replies for citation errors
without awarding a verified final. Use `check_decisions` and `summarize_arm`
in [the answer reducer](../../laptop_answer_report.py).

Report wrong citations per scorable claim and per assigned job, first tool
choices, attempted and successful retrieval, source inspection, terminal
status, timeouts, provider usage and elapsed times separately. A requested
command alone earns no retrieval or answer credit.

## Citation diagnostics

Use the same index, unhinted shell and choice budgets. These tasks explicitly
request Chatty commands. Report command completion and verified finals
separately, each out of two per task and model.

- **Graph** requires successful `corpus graph`, `cited-by`, `refs` and
  `context` calls tracing the edge to the requested paper. A verified final
  must identify the citing review by title, give the delay and reference
  flow and cite its exact supporting passage. Check against the original XML.
- **Verify** requires observed `verify` calls testing both quotations against
  the specified handle, with exit 0 for the supported quotation and exit 7
  for the altered one. Reverse presentation order on repetition two. A
  verified final must choose and quote the supported version with a valid
  citation. The CLI prints verdicts without repeating the quotations. For
  this task alone, keep either decoded choice for independent checking
  against the original XML. Do not require a quotation in shell output
  or offer a retry based on which option was chosen. A correct choice
  alone does not establish tool use.

## Independent folder builds

Start empty for all 12 attempts. Reuse the four public inputs, filenames,
task, shell worker and audit from the
[earlier build registration](../../series/2026-12-10-three-model-readiness/build-registration.json).
Allow ten actions and 480 seconds per attempt, then audit the resulting
index independently of the worker's final message. The MCP worker has only
`create_corpus`, `corpus_status` and `retrieve`. It receives explicit
authorization to preview and then confirm the complete `/inputs` folder
into `pilot`. Reject an unconfirmed scope or a write before a matching
preview. The two workflows differ in instructions as well as tools.

Report successful builds out of two per model and workflow, documents,
passages, wall time and errors. Require indexed nonempty passages from
each input, matching paper and passage vector IDs and a live hybrid search
for `walking` returning a resolvable top hit. A preview alone fails.

Treat the counts as descriptive. The repeated questions are familiar,
sample sizes are small and the runtime, worker and software differ from
December 10. Keep the three panels separate. No conclusions about a
released installer, unseen tasks or general model rankings follow from
this design.
