"""Run the Muse panels on the official LM Studio deployment in the dated amendment."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from urllib.request import urlopen

from laptop_study import ENDPOINT, SPEC
from released_installer_matrix import REGISTRATION, configure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("choice", "ask"))
    parser.add_argument("--model", choices=["muse"], required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    configure()
    amendment = json.loads(REGISTRATION.with_name("muse-provider-amendment.json").read_bytes())
    if (
        hashlib.sha256(REGISTRATION.read_bytes()).hexdigest()
        != amendment["retrieval_registration_sha256"]
    ):
        raise ValueError("The original retrieval registration changed")
    with urlopen(ENDPOINT + "/api/v1/models", timeout=10) as response:
        catalog = json.load(response)["models"]
    target = SPEC["models"]["muse"]
    row = next(item for item in catalog if item["key"] == target)
    instance = next(item for item in row["loaded_instances"] if item["id"] == target)
    if (
        row["selected_variant"] != SPEC["variants"]["muse"]
        or row["capabilities"] != amendment["catalog_capabilities"]
        or instance["engine"] != "llama.cpp"
        or instance["config"] != amendment["deployment_config"]
    ):
        raise ValueError("Muse deployment differs from the registered native runtime")
    SPEC["provider_revision"] = amendment["provider_revision"]
    if args.panel == "choice":
        from released_installer_choice import main as run
    else:
        from released_installer_ask import main as run
    # Preserve panel arguments and forward them directly to the original driver.
    del sys.argv[1]
    run()


if __name__ == "__main__":
    main()
