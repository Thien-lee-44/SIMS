"""Private scheduler boundaries; executor doubles are not campaign outcomes.

These tests author cancellation/reservation/restart checks without any model or
database. Actual source/call execution has separate owned integration fixtures.
"""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from itertools import count
from json import dumps
from pathlib import Path
from types import SimpleNamespace

import pytest
from observed_native_fixtures import ROOT, observed_plan_pair, observed_template

from incident_platform.experiments import observed_campaign_checkpoint as checkpoint_module
from incident_platform.experiments import observed_native_plan as plan_module
from incident_platform.experiments.observed_campaign_checkpoint import (
    observed_checkpoint_directory, pending_progress, read_private_observed_attempt,
)
from incident_platform.experiments.observed_campaign_runner import (
    ObservedCampaignPendingError, OwnedObservedCampaignProducer,
)
from incident_platform.experiments import observed_native_records as records_module
from incident_platform.experiments.observed_native_records import ObservedNativePlan
from incident_platform.experiments.observed_native_archive import _check_b3_reference
from incident_platform.experiments.observed_runtime_types import ObservedCampaignInstallation
from incident_platform.experiments.paired_checkpoint import CheckpointConflictError


@pytest.fixture(scope="module")
def single_plan():
    full = observed_plan_pair()[0]
    config = next(value for value in full.configs if value.configuration == "B1")
    return ObservedNativePlan.model_validate(full.model_copy(update={"configs": (config,)}))


def installation(plan):
    identities = count()

    async def no_attempt(_config, _attempt):
        pytest.fail("reservation-only tests have no completed native attempt")

    async def no_b4(_config, _head):
        pytest.fail("B1 cannot acquire B4 admission")

    async def close():
        return None

    # Only scheduling methods use this double. It cannot run actual ingestion.
    environment = SimpleNamespace(repository_root=ROOT, new_id=lambda: f"original-{next(identities)}",
                                  clock=lambda: datetime(2026, 11, 18, tzinfo=UTC))
    return ObservedCampaignInstallation(plan, environment, no_attempt, no_b4, close)


async def test_reservation_is_private_before_executor_and_cancel_never_redispatches(tmp_path, monkeypatch, single_plan):
    installed = installation(single_plan)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    seen = []

    async def cancelled(config, pending, environment, *, publish):
        original = read_private_observed_attempt(authority, single_plan, pending.reservation.run_id)
        assert original == pending and pending.execution is None
        assert pending.reservation.usage.agent_calls.value == 0
        seen.append(pending)
        raise asyncio.CancelledError

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", cancelled)
    producer = OwnedObservedCampaignProducer(installed, authority_directory=authority, bundle_directory=bundles)
    with pytest.raises(asyncio.CancelledError):
        await producer.run(resume=False)
    checkpoint = await producer.inspect()
    assert checkpoint.verified.manifest.in_flight == seen[0]
    assert checkpoint.verified.attempts == ()
    restarted = OwnedObservedCampaignProducer(installed, authority_directory=authority, bundle_directory=bundles)
    with pytest.raises(ObservedCampaignPendingError, match="owner reconciler"):
        await restarted.run(resume=True)
    assert len(seen) == 1


async def test_private_scan_serializes_frozen_plan_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    full = plan_module.build_observed_plans(ROOT, observed_template())[0]
    config = next(value for value in full.configs if value.configuration == "B1")
    single_plan = ObservedNativePlan.model_validate(full.model_copy(update={"configs": (config,)}))
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"

    async def cancelled(*_args: object, **_kwargs: object) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", cancelled)
    producer = OwnedObservedCampaignProducer(
        installation(single_plan), authority_directory=authority, bundle_directory=bundles,
    )
    with pytest.raises(asyncio.CancelledError):
        await producer.run(resume=False)

    directory = observed_checkpoint_directory(authority, single_plan)
    original_exact = checkpoint_module.exact
    calls = 0

    def count_exact(plan: ObservedNativePlan) -> bytes:
        nonlocal calls
        calls += 1
        return original_exact(plan)

    monkeypatch.setattr(checkpoint_module, "exact", count_exact)
    chain = tuple(checkpoint_module._private_chain(directory, single_plan))
    assert len(chain) == 2
    assert chain[-1] == producer.head
    assert calls == 1


async def test_private_structure_reuse_still_reads_tampered_historic_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    authority = tmp_path / "authority"
    producer = OwnedObservedCampaignProducer(
        installation(plan), authority_directory=authority, bundle_directory=tmp_path / "bundles",
    )

    async def cancelled(*_args: object, **_kwargs: object) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await producer.run(resume=False)

    directory = observed_checkpoint_directory(authority, plan)
    with checkpoint_module.index_private_checkpoint_structure():
        original = tuple(checkpoint_module._private_chain(directory, plan))
        assert len(original) == 2
        assert tuple(checkpoint_module._private_chain(directory, plan)) == original
        historic = original[0].directory / original[0].verified.manifest.config_refs[0]
        historic.write_bytes(historic.read_bytes() + b"\n")
        with pytest.raises(CheckpointConflictError, match="original archive inventory differs"):
            tuple(checkpoint_module._private_chain(directory, plan))


async def test_hot_frozen_bytes_do_not_bypass_current_or_active_source_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.experiments import observed_native_archive as archive

    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    producer = OwnedObservedCampaignProducer(
        installation(plan), authority_directory=tmp_path / "authority", bundle_directory=tmp_path / "bundles",
    )

    async def cancelled(*_args: object, **_kwargs: object) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await producer.run(resume=False)
    parent = producer.head
    assert parent is not None
    pending = parent.verified.manifest.in_flight
    assert pending is not None
    active = pending.reservation.config_id
    original = producer.source
    source_calls = []
    drift = False

    def source(config):
        source_calls.append(config.config_id)
        value = original(config)
        if drift:
            difficulty = "simple" if value.difficulty != "simple" else "complex"
            return value.model_copy(update={"difficulty": difficulty})
        return value

    monkeypatch.setattr(producer, "source", source)
    monkeypatch.setattr(archive, "load_observed_config", lambda _: pytest.fail("hot reparse of frozen config"))
    candidate = pending.model_copy(update={"stage": "ingestion"})
    await producer._publish(candidate)
    head = producer.head
    assert head is not None and head.sequence == parent.sequence + 1
    assert source_calls == [active, active]  # Staged and locked authoritative candidate checks.
    for name, raw in parent.verified.content.items():
        if name.startswith(("configs/", "sources/")):
            assert head.verified.content[name] == raw

    drift = True
    with pytest.raises(ValueError, match="scenario differs from independent original"):
        await producer._publish(candidate)
    assert producer.head is head

    path = head.directory / head.verified.manifest.config_refs[0]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(CheckpointConflictError, match="current checkpoint bytes changed"):
        await producer._publish(candidate)
    assert producer.head is head


async def test_durable_attempt_reuses_only_same_byte_semantics_and_preserves_reservation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from incident_platform.contracts.raw_evidence import RawSourceError
    from incident_platform.experiments.dev30_source_binding import bind_dev30_sources
    from incident_platform.sop import development_profile

    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    assert {item.configuration for item in plan.configs} == {"B1", "B2", "B3", "B4"}
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    producer = OwnedObservedCampaignProducer(
        installation(plan), authority_directory=authority, bundle_directory=bundles,
    )
    install = development_profile._install_development_source_profile
    reads = 0
    changed = False
    original_read = Path.read_bytes

    def counted(root: Path):
        nonlocal reads
        reads += 1
        return install(root)

    def read(path: Path):
        data = original_read(path)
        if changed and path == ROOT / "digital_twin/seed/dev-campus/r1.json":
            return data + b"\n"
        return data

    async def exercise(config, pending, environment, *, publish):
        nonlocal changed
        assert config.configuration == "B1"
        assert read_private_observed_attempt(authority, plan, pending.reservation.run_id) == pending
        before = reads
        first = bind_dev30_sources(ROOT, case.case_id, "on")
        assert first == bind_dev30_sources(ROOT, case.case_id, "on")
        assert reads - before <= 1
        changed = True
        first._recheck()

    monkeypatch.setattr(development_profile, "_install_development_source_profile", counted)
    monkeypatch.setattr(Path, "read_bytes", read)
    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", exercise)

    with pytest.raises(RawSourceError) as rejected:
        await producer.run(resume=False)
    assert rejected.value.code == "PROFILE_SOURCE_MISMATCH"
    assert producer.head is not None and producer.head.verified.manifest.in_flight is not None
    assert producer.head.verified.attempts == ()

    # The scoped memo was cleared even though execution failed; a later read
    # starts fresh without overwriting the pending private reservation.
    changed = False
    before = reads
    bind_dev30_sources(ROOT, case.case_id, "on")
    assert reads == before + 1


def test_projection_memo_checks_fresh_config_bytes_and_preserves_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    config = plan.configs[0]
    original = records_module.exact(config)
    expected_config = records_module.config_hash(config)
    expected_shared = records_module.shared_hash(config)
    document = config.model_dump(mode="json")
    document["config_hash"]["value"] = "0" * 64
    altered = dumps(document)
    original_dumps = records_module.rfc8785.dumps
    canonicalizations = 0

    def counted(value: object) -> bytes:
        nonlocal canonicalizations
        canonicalizations += 1
        return original_dumps(value)

    monkeypatch.setattr(records_module.rfc8785, "dumps", counted)
    with records_module.memoize_observed_projection_digests():
        reloaded = records_module.load_observed_config(original)
        assert records_module.exact(reloaded) == original
        before = canonicalizations
        assert records_module.config_hash(reloaded) == expected_config
        assert records_module.shared_hash(reloaded) == expected_shared
        assert canonicalizations == before
        with pytest.raises(ValueError, match="hash differs from frozen effective values"):
            records_module.load_observed_config(altered)

    assert records_module.config_hash(config) == expected_config
    assert canonicalizations > before


async def test_reconciler_receives_exact_original_pending_without_fresh_execution(tmp_path, monkeypatch, single_plan):
    installed = installation(single_plan)
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"

    async def interrupted(*_args, **_kwargs):
        raise asyncio.CancelledError

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", interrupted)
    producer = OwnedObservedCampaignProducer(installed, authority_directory=authority, bundle_directory=bundles)
    with pytest.raises(asyncio.CancelledError):
        await producer.run(resume=False)
    pending = producer.head.verified.manifest.in_flight
    seen = []

    async def reconcile(config, original):
        seen.append((config, original))
        return None

    async def forbidden(*_args, **_kwargs):
        pytest.fail("interrupted attempt cannot call a fresh executor")

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", forbidden)
    restarted = OwnedObservedCampaignProducer(replace(installed, recover_attempt=reconcile),
        authority_directory=authority, bundle_directory=bundles)
    with pytest.raises(ObservedCampaignPendingError, match="no settled"):
        await restarted.run(resume=True)
    assert seen == [(single_plan.configs[0], pending)]
    with pytest.raises(CheckpointConflictError, match="identity"):
        pending_progress(pending, pending.model_copy(update={"incident_id": "other-incident"}))


async def test_unstarted_inspection_creates_no_authority_or_bundle(tmp_path, single_plan):
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    producer = OwnedObservedCampaignProducer(installation(single_plan),
        authority_directory=authority, bundle_directory=bundles)
    assert await producer.inspect() is None
    assert not authority.exists() and not bundles.exists()


def test_original_plan_namespaces_are_distinct_from_sources_and_other_dt_batches(tmp_path):
    on, off = observed_plan_pair()
    assert observed_checkpoint_directory(tmp_path, on) != observed_checkpoint_directory(tmp_path, off)
    assert observed_checkpoint_directory(tmp_path, on).parent == tmp_path / "campaign-checkpoints"


@pytest.mark.parametrize("status,state_commit", (("failed", "confirmed_durable"), ("failed", "not_started"),
                                                  ("timeout", "confirmed_durable"), ("completed", "confirmed_durable")))
def test_b4_reference_keeps_known_b3_failure_without_relabelling_success(status, state_commit):
    """Pure admission guard: these doubles are not archived campaign attempts."""
    config = next(value for value in observed_plan_pair()[0].configs if value.configuration == "B4")
    original = SimpleNamespace(record=SimpleNamespace(run_id="original-b3", execution_status=status,
                                                       state_commit_status=state_commit))
    _check_b3_reference(config, "original-b3", {config.reference_b3.config_id: [original]})
    assert original.record.execution_status == status


@pytest.mark.parametrize("status,state_commit", (("unresolved", "confirmed_durable"), ("failed", "unresolved")))
def test_b4_reference_rejects_unresolved_original_b3(status, state_commit):
    config = next(value for value in observed_plan_pair()[0].configs if value.configuration == "B4")
    original = SimpleNamespace(record=SimpleNamespace(run_id="original-b3", execution_status=status,
                                                       state_commit_status=state_commit))
    with pytest.raises(ValueError, match="unresolved"):
        _check_b3_reference(config, "original-b3", {config.reference_b3.config_id: [original]})


async def test_review_pause_checks_exact_hot_bytes_and_falls_back_for_cold_or_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    authority, bundles = tmp_path / "authority", tmp_path / "bundles"
    producer = OwnedObservedCampaignProducer(
        installation(plan), authority_directory=authority, bundle_directory=bundles,
    )
    await producer._publish(None)
    original = producer.head
    assert original is not None
    assert original.verified.manifest.missing_or_unexecuted

    # An incomplete verified head cannot take the pause shortcut.
    assert await producer.inspect_review_pause() is not original
    cold = OwnedObservedCampaignProducer(
        installation(plan), authority_directory=authority, bundle_directory=bundles,
    )
    assert await cold.inspect_review_pause() is not None

    # Simulate only the scheduler's coverage decision, keeping real immutable
    # checkpoint bytes and the real store integrity guard underneath.
    original = producer.head
    assert original is not None
    missing = tuple(item for item in original.verified.manifest.missing_or_unexecuted
                    if item.config_id == plan.configs[-1].config_id)
    projected = replace(original, verified=replace(original.verified,
        manifest=original.verified.manifest.model_copy(update={"missing_or_unexecuted": missing})))
    producer.head = producer._verified_hot_head = projected
    monkeypatch.setattr(producer, "_next", lambda: plan.configs[-1])
    store = producer._store()
    real_require = store.require_current_head

    def require(checked_plan, head):
        assert head is projected
        real_require(checked_plan, original)
        return head

    monkeypatch.setattr(store, "require_current_head", require)
    monkeypatch.setattr(producer, "_store", lambda: store)

    async def no_cold_inspection():
        pytest.fail("eligible same-process review pauses shouldn't replay the checkpoint")

    monkeypatch.setattr(producer, "inspect", no_cold_inspection)
    assert await producer.inspect_review_pause() is projected
    (original.directory / "manifest.json").write_bytes(b"{}")
    with pytest.raises(CheckpointConflictError, match="current checkpoint bytes changed"):
        await producer.inspect_review_pause()


async def test_cold_stream_releases_history_and_refuses_archive_and_receipt_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from weakref import ref

    case = plan_module.load_dev30_catalog(ROOT)[0]
    monkeypatch.setattr(plan_module, "load_dev30_catalog", lambda _root: (case,))
    plan = plan_module.build_observed_plans(ROOT, observed_template())[0]
    authority = tmp_path / "authority"
    installed = installation(plan)
    producer = OwnedObservedCampaignProducer(
        installed, authority_directory=authority, bundle_directory=tmp_path / "bundles",
    )

    async def cancelled(config, pending, environment, *, publish):
        await publish(pending.model_copy(update={"stage": "ingestion"}))
        raise asyncio.CancelledError

    monkeypatch.setattr("incident_platform.experiments.observed_campaign_runner.run_observed_attempt", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await producer.run(resume=False)
    head = producer.head
    assert head is not None and head.sequence == 2
    private = observed_checkpoint_directory(authority, plan)
    chain = checkpoint_module._private_chain(private, plan)
    genesis = next(chain)
    genesis_path = genesis.directory / genesis.verified.manifest.config_refs[0]
    earliest = ref(genesis)
    del genesis
    next(chain)
    next(chain)
    assert earliest() is None
    assert list(chain) == []
    assert await producer.inspect() == head

    # Multiple origin lookups in one cold scope exhaust the private chain
    # once. They still reject bytes changed after that cold snapshot.
    original_chain = checkpoint_module._private_chain
    traversals = 0

    def counted_chain(*args, **kwargs):
        nonlocal traversals
        traversals += 1
        yield from original_chain(*args, **kwargs)

    monkeypatch.setattr(checkpoint_module, "_private_chain", counted_chain)
    pending = head.verified.manifest.in_flight
    assert pending is not None
    with checkpoint_module._use_cold_origin(private, plan, None):
        for _ in range(2):
            assert checkpoint_module._scoped_tail_original(
                private, plan, pending.reservation.run_id,
            ) == pending
        assert traversals == 1
        with pytest.raises(CheckpointConflictError, match="no original reservation"):
            checkpoint_module._scoped_tail_original(private, plan, "missing-run")
        manifest = head.directory / "manifest.json"
        prior_bytes = manifest.read_bytes()
        try:
            manifest.write_bytes(prior_bytes + b"\n")
            with pytest.raises(CheckpointConflictError, match="cold origin receipt or payload changed"):
                checkpoint_module._scoped_tail_original(private, plan, pending.reservation.run_id)
        finally:
            manifest.write_bytes(prior_bytes)
    monkeypatch.setattr(checkpoint_module, "_private_chain", original_chain)

    inspect_archive = checkpoint_module._inspect_observed_archive

    # Change an earlier archive only after all first-pass checks of it; the
    # final full structural pass must still detect the altered bytes.
    async def tamper_archive(directory, **kwargs):
        verified = await inspect_archive(directory, **kwargs)
        if directory == head.directory:
            genesis_path.write_bytes(genesis_path.read_bytes() + b"\n")
        return verified

    original_genesis = genesis_path.read_bytes()

    async def tamper_before_independent_read(directory, **kwargs):
        assert kwargs["private_snapshot"] is not None
        if directory == genesis_path.parent.parent:
            genesis_path.write_bytes(original_genesis + b"\n")
        return await inspect_archive(directory, **kwargs)

    monkeypatch.setattr(checkpoint_module, "_inspect_observed_archive", tamper_before_independent_read)
    with pytest.raises(ValueError, match="independent archive read differs"):
        await producer.inspect()
    genesis_path.write_bytes(original_genesis)

    monkeypatch.setattr(checkpoint_module, "_inspect_observed_archive", tamper_archive)
    with pytest.raises(CheckpointConflictError, match="original archive inventory differs"):
        await producer.inspect()
    genesis_path.write_bytes(original_genesis)

    async def tamper_receipt(directory, **kwargs):
        verified = await inspect_archive(directory, **kwargs)
        if directory == head.directory:
            receipt = private / "00000002.commit"
            receipt.write_bytes(receipt.read_bytes() + b"\n")
        return verified

    monkeypatch.setattr(checkpoint_module, "_inspect_observed_archive", tamper_receipt)
    with pytest.raises(CheckpointConflictError, match="receipt chain changed while reading"):
        await producer.inspect()
