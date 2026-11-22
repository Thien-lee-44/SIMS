"""Runner role strategy boundaries using the existing transactional double."""

from dataclasses import replace
from pathlib import Path

import pytest
from neutral_role_benchmark_probe import installed

from incident_platform.experiments.benchmark_execution import OwnedBenchmarkProducer
from incident_platform.experiments.benchmark_runner import RoleInstallation
from incident_platform.inference.model import RunContext


async def test_session_aware_role_strategy_takes_precedence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plan, environment, adapter, *_ = installed(monkeypatch)

    async def context_only(_context: RunContext) -> RoleInstallation:
        pytest.fail("runner must not select the context-only role strategy")

    # The fixture's session-aware strategy needs the exact recovered State and
    # evidence owned by this run to reach successful terminal commit.
    assert environment.session_roles is not None
    producer = OwnedBenchmarkProducer(
        plan,
        replace(environment, roles=context_only),
        authority_directory=tmp_path / "authority",
        bundle_directory=tmp_path / "bundles",
        owner_id="role-strategy-unit",
    )
    completed = await producer.execute()
    (attempt,) = completed.verified.attempts
    assert attempt.record.execution_status == "completed", attempt.record.failure_details
    assert attempt.record.state_commit_status == "confirmed_durable"
    assert len(adapter.received) == 6
