# Local checks on the public example, December 14, 2026

These exploratory checks used the [two bundled excerpts](../../src/chatty/examples/los-alamos/manifest.json) and their packaged index. The CLI ran from source at `469c30a`, with the same `src/chatty` as Chatty 0.9.0. We used macOS, Python 3.13 and LM Studio with llama.cpp, one model at a time, 8,192 tokens of context, one parallel request and temperature 0.3.

These are development checks outside the [registered series](../README.md#series-index). We did not evaluate the installer, a coding assistant, a held-out task or a large collection. The two checks used separate requests. Neither changes the released-installer scores.

## Help a shell agent find Chatty

When you control the shell tool description, try adding this hint, substituting your corpus name for `demo`.

> To search these documents, run `chatty retrieve "SEARCH_TERMS" --corpus demo --mode exact --limit 1 --max-chars 1400 --json`. Replace SEARCH_TERMS with words from the question.

Treat the first result as a starting point. For example, the first hit for `Ranch School` missed the answer. In a follow-up check, `Ranch School tennis courts` surfaced the answer at the same limit. Refine the query, follow `next_offset` or inspect nearby text with `chatty context` before drawing a conclusion.

We offered one shell function. Its base description was “Run a shell command in the current research workspace and return its output.” The only change between conditions was appending the hint. The model could also answer immediately. We recorded only its first choice. No model received search results or made a follow-up call.

| Model | Chose Chatty without hint | Chose Chatty with hint | With hint, executed by driver | With hint, target phrase returned by driver |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 26B-A4B | 0/4 | 4/4 | 0/4 | 0/4 |
| GPT-OSS 20B | 0/4 | 4/4 | 4/4 | 2/4 |

All eight unhinted choices used `grep`. The [driver](../shell_discovery_check.py) never runs arbitrary shell text. It dispatches only recognized exact retrieval requests as an argument list. Gemma asked for five hits every time and sometimes increased the character budget. The driver recorded all four as `outside_template`. GPT-OSS found the stove evidence twice and missed the tennis evidence twice. This comparison measures discovery and the driver's ability to execute the requested search. It gives no answer accuracy or comparison with the results of running `grep`.

**Separate replay.** We manually reconstructed Gemma's two distinct searches with its requested limits. Both returned the target phrase in the first hit. Each search occurred twice in the [16 first choices](shell.json). The original classifications above stand.

**Driver correction.** The [original driver](https://github.com/lanl/chatty/blob/cc3e86980ca52cb4ad5f9501f2e9da2625b6f8a2/benchmarks/shell_discovery_check.py) rejected a different budget but accepted an omitted one. After review we required each option exactly once. All eight Chatty requests supplied both budget options once. Rechecking the 16 choices left every classification unchanged.

## Extractive answers and quotation checks

We assigned `chatty ask --extractive` directly. Each model received these questions in order, twice.

1. **Stoves** — What were the Black Beauties in Los Alamos housing?
2. **Tennis** — How many tennis courts did the Ranch School have for recreation?
3. **Price** — What was the exact purchase price in dollars of a Black Beauties stove?

| Model | Stoves answered | Tennis answered | Price abstentions | Timeouts | Quotes verified |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma 4 26B-A4B (Q4_K_M) | 2/2 | 2/2 | 2/2 | 0/6 | 4/4 |
| GPT-OSS 20B (MXFP4) | 2/2 | 2/2 | 2/2 | 0/6 | 6/6 |
| Muse-Glimmer (Q4_K_M) | 0/2 | 2/2 | 2/2 | 2/6 | 2/2 |

All ten answers contained the expected fact. The Gosling excerpt calls the Black Beauties “antiquated stoves” on physical PDF page 26. The Truslow excerpt lists “five tennis courts” on physical page 59. We checked those pages separately and ran `chatty verify` once per returned quotation. GPT-OSS also quoted the use of hotplates in both stove answers. The 12 successful checks count repeated quotes and cover literal matches to indexed text. The stove text includes unrelated photo captions from extraction.

All six price attempts returned `insufficient_evidence` (exit 7). We found no purchase price in the indexed passages mentioning stoves or “beauties”. We did not grade coverage of the evidence sent to the model, so these are abstentions without a grade for justification. Both Glimmer stove calls reached the outer 150-second limit. [All 18 attempts](ask.json) include exit statuses, completed call times in seconds, answers, citations and per-quote verifier exit codes.

## Reproduce the checks

Use a clean workspace and home with Chatty 0.9.0 and a local LM Studio server on port 1234. Create the fixture with `chatty corpus create demo --example --json`. We used `google/gemma-4-26b-a4b` (`gemma`), `openai/gpt-oss-20b` (`gpt`) and `meta/muse-glimmer` (`muse`). Load each with `lms load "$MODEL_KEY" --identifier "$MODEL_ID" -c 8192 --parallel 1`. Use the model identifier from the loaded instance.

```sh
export OPENAI_BASE_URL=http://127.0.0.1:1234/v1 OPENAI_API_KEY=local
export CHATTY_MODEL="$MODEL_ID" CHATTY_CONTEXT_WINDOW=8192
export CHATTY_TEMPERATURE=0.3 CHATTY_TIMEOUT=150
chatty ask "$QUESTION" --corpus demo --mode exact --extractive --json
chatty verify "$HANDLE" --quote "$QUOTE" --corpus demo --json
```

Time each ask process separately, enforcing a 150-second wall limit. For each citation, pass its `handle` and `quote` to the second command. The check used a 10-second limit per verification and left reasoning effort at the endpoint default.

For the shell check, use just Gemma and GPT-OSS. From the demo corpus directory, run `python /path/to/benchmarks/shell_discovery_check.py "$MODEL_ID" /path/to/new-output.jsonl` once per model. The driver includes the prompts, two tasks, scoring phrases and order. It requests at most 1,024 output tokens with a 60-second HTTP timeout. It reverses hint order on the second repetition. No sampling seed was fixed.
