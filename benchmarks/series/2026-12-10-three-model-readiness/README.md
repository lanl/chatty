# Three-model agent-readiness comparison

> **Post-hoc version note:** Measured Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0 (laptop suite 2026.12.5) with Gemma 4 26B-A4B, GPT-OSS 20B and Muse-Glimmer. Status: exploratory. The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

The released-installer comparison assigns each model six familiar questions twice with each of three tool configurations. The build comparison gives each model two attempts to turn four local documents into a searchable corpus. A separate development-build comparison measures citation accuracy and recall on the four-measurement census fixture. [Study plan](plan.json) · [Installer registration](retrieval-registration.json) · [Build registration](build-registration.json)

The trials use the adapter committed with the [installer registration](https://github.com/lanl/chatty/tree/6937ab9/benchmarks). The registration records its SHA-256.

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
