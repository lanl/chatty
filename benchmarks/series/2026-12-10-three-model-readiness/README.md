# Three-model agent-readiness comparison

> **Post-hoc version note:** Measured Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0 (laptop suite 2026.12.5) with Gemma 4 26B-A4B, GPT-OSS 20B and Muse-Glimmer. Status: exploratory. The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

The released-installer comparison assigns each model six familiar questions twice with each of three tool configurations. The build comparison gives each model two attempts to turn four local documents into a searchable corpus. A separate development-build comparison measures citation accuracy and recall on the four-measurement census fixture. [Study plan](plan.json) · [Installer registration](retrieval-registration.json) · [Build registration](build-registration.json)

The trials use the adapter committed with the [installer registration](https://github.com/lanl/chatty/tree/6937ab9/benchmarks). The registration records its SHA-256.

## Reproduce the corpus-build inputs

Download the PubMed XML for the four registered records into `walking-pubmed.xml`. Save the two Europe PMC full-text XML files in `originals/` as `PMC5207642.xml` and `PMC5844512.xml`. Two records contribute abstracts and two contribute abstracts and full text. [PubMed XML](https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id=10460816,12213942,28045890,29522529&retmode=xml) · [PMC5207642](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5207642/fullTextXML) · [PMC5844512](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5844512/fullTextXML)

From this directory, run the converter. It checks each document's SHA-256 against the registration before writing the four worker inputs.

```sh
python build_inputs.py --pubmed walking-pubmed.xml --pmc-dir originals --registration build-registration.json --out inputs
```
