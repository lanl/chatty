# Worked retrieval and unprompted discovery on GPT-OSS 20B

## Registration

The public matrix has 27 pairs: the nine document questions in the v1 pack, each repeated three times. Within a pair both jobs run the same local GPT-OSS 20B MXFP4 weights and settings in independent sessions. The discovery condition receives the question without a suite command hint. The worked condition also receives the model's own prior tool call and actual result from a single Los Alamos history retrieval. That corpus is absent from the evaluation containers. Collection, held-out and cluster tasks are outside this registration.

Both conditions use Chatty main at `03bf683`, which includes the corpus guide changes in #134. Each starts in the same named corpus with its generated `AGENTS.md`, seven readable public originals, and the user skill. The worker can inspect those files and run the offline suite. A bare chat-completions worker has to discover the files itself. The 4,096-token loaded context, output cap of 2,400 shell-output bytes per call, answer protocol 2 and current suite differ from the December 4 pilot. Use the paired conditions in this registration to compare outcomes.

The timed budget per evaluation is 240 seconds, 12 tool actions, 65,536 total input tokens and 4,096 total output tokens with up to 896 per response. The predeclared provider cost is $0. Practice has its own log, time and billed token counts. Measure guide reads, the first successful CLI completion, successful evaluation searches, correct final outcomes and wrong citations over all planned jobs. Score malformed submissions and their recoverable citations under #124. Report times to the first independently verified submission and the descriptive outcomes among jobs that issued a successful retrieval.

## Reproduction

The [specification](spec.json) records the worker, weights, application commits, wheel digests, images and private grading commitment. Use the Linux ARM64 base suite image from the December 4 native pilot. Build the Chatty wheel at the specified commit with `SOURCE_DATE_EPOCH=315532800 uv build --wheel`. Add the released LitKit and text-fetch wheels for `laptop-2026.12.4`, verify the three wheel hashes, and build with `benchmarks/discovery.Dockerfile` and `benchmarks/record_cli.py` in the Docker context.

The [index archive](index.tar.gz) contains the exact seven-document index built with `build_pilot_index.py` (seven papers, 57 chunks). Extract it into a scratch directory and pass its `index` folder to the runner. Use [the frozen passage map](run/handles.json) for `--handles`. The [manifest](run/manifest.json) freezes the task order and input hashes. Follow the [driver and scoring instructions](../../README.md#compare-discovery-with-a-worked-retrieval) at the registered harness revision, using a new output directory for a new run. The custodian supplies the matching sealed keys separately.
