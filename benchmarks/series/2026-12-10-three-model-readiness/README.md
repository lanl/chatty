# Three-model agent-readiness comparison

> **Post-hoc version note:** Measured Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0 (laptop suite 2026.12.5) with Gemma 4 26B-A4B, GPT-OSS 20B and Muse-Glimmer. Status: exploratory. The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

The released-installer comparison assigns each model six familiar questions twice with each of three tool configurations. The build comparison gives each model two attempts to turn four local documents into a searchable corpus. A separate development-build comparison measures citation accuracy and recall on the four-measurement census fixture. [Study plan](plan.json) · [Installer registration](retrieval-registration.json) · [Build registration](build-registration.json)

## Reproduce the released-installer trials

Use a Python 3.12 development environment with the MCP extra and Linux ARM64 Docker. Follow the earlier release study to prepare the two installer images, offline embedding models and seven-document index. Verify their registered digests and the evidence-handle map. Set `INDEX`, `EMBEDDINGS` and a new private receipt directory `RUN`. The original study registration identifies each GGUF by variant and SHA-256. [Image and index recipe](../2026-12-10-released-installer/#reproduction) · [Three-model registration and sampled adapter](https://github.com/lanl/chatty/tree/6937ab9/benchmarks/series/2026-12-10-three-model-readiness) · [Glimmer amendment and sampled adapter](https://github.com/lanl/chatty/tree/5bb0785/benchmarks)

For each model in the registered block order (`MODEL=gemma`, then `gpt`, then `muse`), load the matching `GGUF` into LM Studio at 8,192 tokens. Use parallelism 4 for Gemma and 1 for the other two. Run both panels for the current model before loading the next one.

```sh
python benchmarks/released_installer_matrix.py choice --model "$MODEL" --weights "$GGUF" --models "$EMBEDDINGS" --index "$INDEX" --out "$RUN/choice"
python benchmarks/released_installer_matrix.py ask --model "$MODEL" --weights "$GGUF" --models "$EMBEDDINGS" --index "$INDEX" --out "$RUN/ask"
```

The original LM Studio 0.4.12+1 / Metal 2.13.0 deployment ran Gemma and GPT-OSS. It rejected the Glimmer GGUF before inference. Glimmer ran on official LM Studio 0.4.31+1 / Metal 2.86.1 (b12973, `59b716523`) with default high reasoning. The same sampling budgets applied. For this run the operator checked the app version, model-load log and engine artifact. The replay driver checks the live model ID, variant, context, parallelism and GGUF, plus Glimmer’s engine family, capabilities and complete exposed load configuration. Receipts label the registered binary revision separately because the model catalog does not report it. [Glimmer deployment settings](muse-provider-amendment.json)

After all three models finish, the custodian generates a blinded packet, adjudicates each distinct case against the originals and reduces those decisions. The references, raw receipts, packet and adjudications are private. Regrading this run requires custodian access to those files. [Grader](../../released_installer_report.py)

```sh
python benchmarks/released_installer_matrix.py report --receipts "$RUN" --references "$REFERENCES" --packet "$PACKET"
python benchmarks/released_installer_matrix.py report --receipts "$RUN" --references "$REFERENCES" --decisions "$DECISIONS" > aggregates.json
```

## Development census fixture

Each model screened all six matching passages from the same four synthetic instrument reports on development revision `26f4c280`. The scorer checked each proposed row against the original report, passage, instrument, quotation, value and unit.

| Model | Known measurements recovered | Wrong citations / proposed rows |
| --- | ---: | ---: |
| Gemma 4 | 4/4 | 0/4 |
| GPT-OSS 20B | 4/4 | 0/4 |
| Muse-Glimmer | 3/4 | 0/3 |

Glimmer extracted South-B’s 2.1 mm width and missed South-A’s 0.85 mm width in the same passage. Each model ran once at temperature 0 with its default reasoning setting. All received the same question and passages in the same order. The aggregates record response-format negotiation, inference time, model-file hashes and backend settings. [Census aggregates](census-aggregates.json) · [Fixture and independent scorer](../2026-12-10-census/)

## Reproduce the corpus-build inputs

Download the PubMed XML for the four registered records into `walking-pubmed.xml`. Save the two Europe PMC full-text XML files in `originals/` as `PMC5207642.xml` and `PMC5844512.xml`. Two records contribute abstracts and two contribute abstracts and full text. [PubMed XML](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=10460816,12213942,28045890,29522529&retmode=xml) · [PMC5207642](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5207642/fullTextXML) · [PMC5844512](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5844512/fullTextXML)

From this directory, run the converter. It checks each document's SHA-256 against the registration before writing the four worker inputs.

```sh
python build_inputs.py --pubmed walking-pubmed.xml --pmc-dir originals --registration build-registration.json --out inputs
```

The worker received an empty writable directory and the four read-only inputs in a fresh offline Linux container with two CPUs and 5 GiB RAM. The registered shell-only controller gave each attempt ten actions, at most 2,400 bytes of output per action, and 480 seconds. The public controller implements the timed tool loop. The custodian retained the host-specific scheduling and audit wrappers; their hashes are registered. [Controller revision](https://github.com/lanl/chatty/tree/14cf8276e2009507d03dc16719e9ca5c673e538d/benchmarks) · [Registered worker request, hashes and budgets](build-registration.json)

The operator control used `chatty corpus create pilot --json` and `chatty index /inputs --corpus pilot --json`. After every attempt, the audit checked nonempty indexed SQLite passages from all four filenames, paper and chunk IDs in both FAISS indexes, and a hit from `chatty retrieve walking --corpus pilot --mode hybrid --limit 1 --json` whose handle resolved to an indexed passage.
