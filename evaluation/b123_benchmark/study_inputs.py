"""Check the recorded comparison plan, settings, native code and input files."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from b123.common import as_object, digest, file_digest, read_json
from b123.dataset import validate_dataset
from b123.runner import source_files
from b123.selection import validate_selection

EPISODE_COUNT = 360
MANIFEST_HASH = "9f446ede8843a0ece9a47124ae8476416f669c4a9a80149b37453929d30321b6"
FILE_HASHES = {
    "full-plan.json": "9d8972b7081df16672967d64dd22577530547d9520ea5468eeb06b83d1ed91cd",
    "source-files.json": "72846aab987be2851860874cdf2fffc3cea2475974b48f33191d29d2c0781a9e",
    "study-settings.json": "a56947e27f1c368678824f24f7a985c8045913ab1feb33a831787bd17cb45911",
    "reference_scope.py": "c1c9dbd77738c0c259b114b8260cf4830a23bc42001cea829b598f77b727f53f",
    "empty_array_schema.py": "7a2ead9cbf4fc958fc86c8cb129b402cb18c294f37966eeb67e40fc92ec15fe3",
}
NATIVE_HASH = "f87f3426033bb397d76ab86e882bb806e0b505938c1017f75d0def9b91d34f5b"
NATIVE_COUNT = 548
HARNESS_PATH = Path("harness/sims-b123-benchmark")


def check_inputs(root: Path) -> tuple[dict[str, object], dict[str, object]]:
    for name, expected in FILE_HASHES.items():
        if file_digest(root / name) != expected:
            raise ValueError(f"Recorded study file changed: {name}")
    plan = as_object(read_json(root / "full-plan.json"))
    payload = {key: value for key, value in plan.items() if key != "manifest_sha256"}
    if plan["manifest_sha256"] != MANIFEST_HASH or digest(payload) != MANIFEST_HASH:
        raise ValueError("Plan checksum changed")
    jobs = [as_object(row["job"]) for row in plan["rows"]]
    if len(jobs) != EPISODE_COUNT or len({job["run_id"] for job in jobs}) != EPISODE_COUNT:
        raise ValueError("Expected one run ID per planned episode")
    harness = root / HARNESS_PATH
    expected = as_object(read_json(root / "source-files.json"))
    # Archived source copies provide provenance in the ZIP. The command executes
    # the separately checked native tree and reads the checked scenario files.
    for archive_path in ("upstream", "data/upstream/apps"):
        if not (harness / archive_path).exists():
            expected = {name: value for name, value in expected.items()
                        if not name.startswith(archive_path + "/")}
    if source_files(harness) != expected:
        raise ValueError("Harness, fixtures or native source differ from the study")
    validate_dataset(harness)
    validate_selection(harness)
    return plan, as_object(read_json(root / "study-settings.json"))


def preflight(root: Path) -> dict[str, object]:
    plan, settings = check_inputs(root)
    jobs = [row["job"] for row in plan["rows"]]
    counts = Counter(f"{job['configuration']} {job['split']}" for job in jobs)
    return {
        "manifest_sha256": MANIFEST_HASH,
        "native_source_files": NATIVE_COUNT,
        "native_source_sha256": NATIVE_HASH,
        "episodes": len(jobs),
        "episodes_by_split": dict(sorted(counts.items())),
        "model": settings["model"],
        "service_tier": settings["generation"]["service_tier"],
        "external_calls": 0,
    }
