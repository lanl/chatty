"""Run the registered three-model extension with the original release drivers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys

from laptop_study import BENCH, SERIES, SPEC, Record

REGISTRATION = BENCH / "series/2026-12-10-three-model-readiness/retrieval-registration.json"


def configure() -> Record:
    """Bind model selection to the registration without changing the original studies."""
    registration: Record = json.loads(REGISTRATION.read_bytes())
    base = BENCH / "series/2026-12-10-released-installer/registration.json"
    for path, key in (
        (base, "release_registration_sha256"),
        (SERIES / "spec.json", "laptop_spec_sha256"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != registration[key]:
            raise ValueError(f"The inherited study file changed: {path.name}")
    for key, field in (
        ("models", "model"),
        ("variants", "variant"),
        ("weights_sha256", "weights_sha256"),
    ):
        SPEC[key] = {worker: values[field] for worker, values in registration["workers"].items()}
    amendment = json.loads(REGISTRATION.with_name("muse-provider-amendment.json").read_bytes())
    if (
        hashlib.sha256(REGISTRATION.read_bytes()).hexdigest()
        != amendment["retrieval_registration_sha256"]
    ):
        raise ValueError("The original retrieval registration changed")
    SPEC["registered_deployments"] = {
        worker: {
            "registered_provider_revision": registration["provider"],
            "parallel": values["parallel"],
        }
        for worker, values in registration["workers"].items()
    }
    SPEC["registered_deployments"]["muse"].update(
        registered_provider_revision=amendment["provider_revision"],
        engine="llama.cpp",
        capabilities=amendment["catalog_capabilities"],
        config=amendment["deployment_config"],
    )
    return registration


def main(*, muse_only: bool = False) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, usage="%(prog)s {choice,ask,report} [driver options]"
    )
    parser.add_argument(
        "panel", choices=("choice", "ask") if muse_only else ("choice", "ask", "report")
    )
    args = parser.parse_args(sys.argv[1:2])
    del sys.argv[1]
    configure()
    if muse_only:
        SPEC["models"] = {"muse": SPEC["models"]["muse"]}
    if args.panel == "choice":
        from released_installer_choice import main as run
    elif args.panel == "ask":
        from released_installer_ask import main as run
    else:
        from released_installer_report import main as run
    run()


if __name__ == "__main__":
    main()
