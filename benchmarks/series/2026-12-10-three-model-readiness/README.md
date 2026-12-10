# Three-model agent-readiness comparison

> **Post-hoc version note:** Measured Chatty 0.7.0, LitKit 0.5.0 and text-fetch 0.5.0 (laptop suite 2026.12.5) with Gemma 4 26B-A4B, GPT-OSS 20B and Muse-Glimmer. Status: exploratory. The latest release is laptop suite 2026.12.5 (Chatty 0.7.0). [Series index](../../README.md#series-index)

The released-installer comparison assigns each model six familiar questions twice with each of three tool configurations. The build comparison gives each model two attempts to turn four local documents into a searchable corpus. A separate development-build comparison measures citation accuracy and recall on the four-measurement census fixture. [Study plan](plan.json) · [Installer registration](retrieval-registration.json) · [Build registration](build-registration.json)

The trials use the adapter committed with the [installer registration](https://github.com/lanl/chatty/tree/6937ab9/benchmarks). Its SHA-256 is recorded in the registration. A subsequent Python type annotation in the adapter leaves its execution unchanged.
