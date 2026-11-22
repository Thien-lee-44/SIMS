"""Offline reproduction of one pinned simulation, not a general archive authority.

Metadata command strings and historical paths are never executed. The packet hash
pins transport bytes only; score_output2_archive establishes fresh source acceptance.
"""

import argparse
import asyncio
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from incident_platform.evaluation.gold import gold_case_path, load_development_gold_package_v2
from incident_platform.evaluation.full_output_analysis import (
    ReviewSelection,
    advisor_summary,
    score_output2_archive,
    serialize_output2_analysis,
)
from incident_platform.experiments.simulated_dev import (
    SimulatedUncertaintyAssessor,
    selected_binding,
)
from incident_platform.experiments.paired_plan import FrozenExecutionPlan
from incident_platform.scenario.catalog import load_seed_catalog, select_catalog_release

CAMPAIGN_SHA256 = "c4a164a1e102d5e766c88866ececbbe57250ea9f23f9f36a5535ccb168be08e1"
ANALYSES_SHA256 = "6babf561a209a6c21bb3803185868512787752ae01a854d0cf5bcd7e2e5fd3f0"
SCHEDULE_SHA256 = "8850e438e58ed12529b552c949135f83e02698e90b17da8b8d14e5f7d796c0e5"
REVIEWS = {
    "dev-gold-r2-review-a": (
        "review-a.json", "dc7eaf4eaa1574c34e818937beca5758262cdb9bbd0c1a81bff7be360323bfe1"
    ),
    "dev-gold-r2-review-b": (
        "review-b.json", "bb8b4ef454c21a615d00ab5b6db7f82809a684262f21d3e1bb50349a7d9df15c"
    ),
}


def checked_bytes(path: Path, expected: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Recorded bytes changed: {path.name}")
    return raw


class RetainedReviews:
    def __init__(self, repository: Path) -> None:
        self.root = repository / "evaluation/dev_reviews/dev-gold-r2"

    def read_review(self, review_id: str) -> bytes | None:
        selected = REVIEWS.get(review_id)
        if selected is None:
            return None
        return checked_bytes(self.root / selected[0], selected[1])


def extract_packet(packet: Path, destination: Path) -> None:
    """Only the exact retained packet is admitted; extract files, never symlinks."""
    checked_bytes(packet, CAMPAIGN_SHA256)
    with zipfile.ZipFile(packet) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate packet member")
        for name in names:
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name or ":" in name:
                raise ValueError("Unsafe packet member")
            target = destination.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(archive.read(name))


async def reproduce(repository: Path, packet: Path, expected: Path, output: Path) -> None:
    checked_bytes(expected, ANALYSES_SHA256)
    catalog = select_catalog_release(load_seed_catalog(repository / "scenarios"), (
        ("fire-smoke-room-01", "r2"), ("equipment-ahu-fan-fault-01", "r2"),
    ))
    gold_root = repository / "evaluation/dev_gold"
    package = load_development_gold_package_v2(gold_root, catalog)
    gold_sources = {key: (gold_root / gold_case_path(case)).read_bytes()
                    for key, case in package.cases.items()}
    scenario_sources = {(seed.base.scenario_id, seed.base.scenario_version):
                        (repository / "scenarios" / seed.path).read_bytes() for seed in catalog}
    selection = ReviewSelection(
        review_ids=tuple(REVIEWS), rubric_version="dev-gold-content-r1",
        content_author_ids=frozenset({"lehoangluan1"}),
    )
    assessor = SimulatedUncertaintyAssessor()
    binding = selected_binding(assessor)
    reports: dict[str, bytes] = {}
    summaries: list[str] = []
    with tempfile.TemporaryDirectory(prefix="simulated-dev-inspection-") as temporary:
        root = Path(temporary)
        extract_packet(packet, root)
        schedule = json.loads(checked_bytes(root / "metadata/schedule.json", SCHEDULE_SHA256))
        with zipfile.ZipFile(expected) as reference:
            for number, selected in enumerate(schedule["cases"], 1):
                case_id = f"case-{number:02d}"
                if selected["case"] != case_id:
                    raise ValueError("Unexpected frozen case order")
                report = await score_output2_archive(
                    root / "cases" / case_id / "final", acceptance=binding,
                    catalog=catalog, gold_sources=gold_sources, scenario_sources=scenario_sources,
                    selection=selection, review_source=RetainedReviews(repository),
                    scope="simulated_engineering",
                    expected_plan=FrozenExecutionPlan.model_validate(selected["frozen_plan"]),
                )
                name = f"{case_id}.analysis.json"
                raw = serialize_output2_analysis(report).encode("utf-8")
                if raw != reference.read(name):
                    raise ValueError(f"Fresh analysis differs from retained analysis: {case_id}")
                reports[name] = raw
                summaries.append(f"{case_id}: {json.dumps(advisor_summary(report), sort_keys=True)}")
    # Publish local output only after every source check and byte comparison passed.
    output.mkdir(parents=True, exist_ok=False)
    for name, raw in reports.items():
        (output / name).write_bytes(raw)
    print("SIMULATED ENGINEERING ONLY. No model quality, superiority or EVAL conclusion.")
    print("Source bindings (raw SHA-256; no canonicalization):")
    for (instance, version), raw in sorted(gold_sources.items()):
        print(f"gold {instance}@{version}: {hashlib.sha256(raw).hexdigest()}")
    for (scenario, version), raw in sorted(scenario_sources.items()):
        print(f"scenario {scenario}@{version}: {hashlib.sha256(raw).hexdigest()}")
    for identity, (_, digest) in REVIEWS.items():
        print(f"review {identity}: {digest}")
    print("\n".join(summaries))
    print(f"Exact retained analyses reproduced: {len(reports)}")
    print(f"Fresh offline assessor invocations: {assessor.assessments}; not historical usage.")
    print("No reasoning dispatch, network inference or checkpoint resume was performed.")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    arguments = parser.parse_args()
    asyncio.run(reproduce(here.parents[1], here / "campaign.zip", here / "analyses.zip",
                          arguments.output))


if __name__ == "__main__":
    main()
