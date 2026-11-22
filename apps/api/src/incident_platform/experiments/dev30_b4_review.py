"""Inspect original durable prerequisites and print an unsigned factual B4 review packet."""

import argparse
import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path

from incident_platform.experiments.observed_campaign_checkpoint import ObservedCheckpoint
from incident_platform.experiments.observed_campaign_runner import OwnedObservedCampaignProducer
from incident_platform.experiments.observed_native_records import exact
from incident_platform.experiments.observed_runtime_installation import install_observed_campaign


def build_b4_review_packet(checkpoints: tuple[ObservedCheckpoint, ...]) -> dict[str, object]:
    """Requires checkpoints returned by independent private owner inspection."""
    arms: dict[str, dict[str, object]] = {}
    matrices: list[set[tuple[object, ...]]] = []
    for checkpoint in checkpoints:
        archive = checkpoint.verified
        manifest = archive.manifest
        plan = manifest.plan
        modes = {config.dt_condition for config in plan.configs}
        if len(modes) != 1 or manifest.in_flight is not None:
            raise ValueError("B4 review requires one original DT arm with no pending operation")
        condition = next(iter(modes))
        if condition not in {"on", "off"} or condition in arms:
            raise ValueError("B4 review requires paired distinct DT arms")
        b4 = {config.config_id: config.config_hash.value for config in plan.configs
              if config.configuration == "B4"}
        required = {config.config_id for config in plan.configs if config.configuration != "B4"}
        originals = [attempt.record for attempt in archive.attempts if attempt.record.configuration != "B4"]
        if not b4 or not required or {record.config_id for record in originals} != required:
            raise ValueError("B4 review requires the complete original B1–B3 prerequisite matrix")
        if any(record.execution_status not in {"completed", "failed", "timeout", "cancelled"}
               or record.state_commit_status == "unresolved" for record in originals):
            raise ValueError("B4 review cannot include unresolved operations")
        arms[condition] = {
            "plan_sha256": sha256(exact(plan)).hexdigest(),
            "checkpoint_manifest_sha256": checkpoint.manifest_sha256,
            "b4_config_hashes": b4,
            "prerequisite_attempts": [{
                "run_id": record.run_id, "config_id": record.config_id,
                "record_sha256": sha256(exact(record)).hexdigest(),
            } for record in originals],
            "observations": [{
                "run_id": record.run_id,
                "baseline": record.configuration,
                "case_id": record.scenario_instance_id,
                "scenario_version": record.scenario_version,
                "repetition": record.repetition_index,
                "status": record.execution_status,
                "terminal_outcome": record.terminal_outcome,
                "failure_class": record.failure_class,
                "failure_code": record.failure_details.get("code") if record.failure_details is not None else None,
            } for record in originals],
        }
        matrices.append({
            (config.configuration, config.scenario.scenario_instance_id,
             config.scenario.scenario_version, config.repetition_index) for config in plan.configs
        })
    if set(arms) != {"on", "off"} or matrices[0] != matrices[1]:
        raise ValueError("B4 review requires the same original matrix in both DT arms")
    return {"kind": "dev30_b4_unsigned_review_packet_r1", "approval": "not_reviewed", "arms": arms}


async def inspect_review_packet(repo: Path, work: Path) -> dict[str, object]:
    from incident_platform.experiments.dev30_cli import _read_setup, credential_check

    setup = _read_setup(repo.resolve(), work.resolve())
    credential_check(setup, provider=False)
    authority, bundles = setup.work / "private", setup.work / "bundles"
    checkpoints = []
    for plan in setup.plans:
        condition = plan.configs[0].dt_condition
        print(f"[DEV30] B4 review DT-{condition}: checking retained records; no provider calls", file=sys.stderr)
        installation = await install_observed_campaign(
            plan=plan, repository_root=setup.root, authority_directory=authority,
            bundle_directory=bundles, runtime_config=setup.directory / "runtime.json",
            inspection_only=True,
        )
        try:
            owner = OwnedObservedCampaignProducer(
                installation, authority_directory=authority, bundle_directory=bundles,
            )
            checkpoint = await owner.inspect()
            if checkpoint is None:
                raise ValueError("An original durable B1–B3 checkpoint is missing")
            checkpoints.append(checkpoint)
            print(f"[DEV30] B4 review DT-{condition}: retained records checked", file=sys.stderr)
        finally:
            await installation.close()
    return build_b4_review_packet(tuple(checkpoints))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    try:
        packet = asyncio.run(inspect_review_packet(args.repo, args.work))
    except Exception as exc:
        raise SystemExit(
            f"B4 review packet unavailable ({type(exc).__name__}); check the original paired durable prerequisites."
        ) from None
    print(json.dumps(packet, sort_keys=True))


if __name__ == "__main__":
    main()
