"""Storage validation and failure classification; database behavior is tested on PG."""

import json
from asyncio import CancelledError
from dataclasses import dataclass, field
from typing import cast

import pytest
from persistence_fixtures import counter_delta, snapshot_bytes
from sqlalchemy.engine import Connection
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import (
    AsyncConnection,
    AsyncEngine,
    AsyncTransaction,
    create_async_engine,
)
from state_fixtures import initial_state

from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.persistence.artifacts import inspect_artifact
from incident_platform.persistence.errors import CommitOutcomeUnknown, PersistenceError
from incident_platform.persistence.history import PostgresHistoryView
from incident_platform.persistence.records import checked_bytes, storage_digest
from incident_platform.persistence.store import PostgresStore
from incident_platform.persistence.transaction import write_transaction
from incident_platform.state.binding import bind_incident_state
from incident_platform.state.reconstruction import CommittedHistoryUnavailable


@dataclass
class TransactionProbe:
    commit_error: BaseException | None = None
    rollback_error: BaseException | None = None
    is_active: bool = True
    calls: list[str] = field(default_factory=list)

    async def commit(self) -> None:
        self.calls.append("commit")
        if self.commit_error is not None:
            raise self.commit_error
        self.is_active = False

    async def rollback(self) -> None:
        self.calls.append("rollback")
        self.is_active = False
        if self.rollback_error is not None:
            raise self.rollback_error


@dataclass
class ConnectionProbe:
    transaction: TransactionProbe
    begin_error: BaseException | None = None
    close_error: BaseException | None = None
    closed: bool = False

    async def execution_options(self, *, isolation_level: str) -> "ConnectionProbe":
        assert isolation_level == "READ COMMITTED"
        return self

    async def begin(self) -> AsyncTransaction:
        if self.begin_error is not None:
            raise self.begin_error
        return cast(AsyncTransaction, self.transaction)

    async def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


@dataclass
class EngineProbe:
    connection: ConnectionProbe
    error: BaseException | None = None

    async def connect(self) -> AsyncConnection:
        if self.error is not None:
            raise self.error
        return cast(AsyncConnection, self.connection)


async def test_success_requires_commit_then_connection_cleanup() -> None:
    probe = EngineProbe(ConnectionProbe(TransactionProbe()))
    async with write_transaction(cast(AsyncEngine, probe)) as connection:
        assert connection is probe.connection
        assert probe.connection.transaction.calls == []
    assert probe.connection.transaction.calls == ["commit"]
    assert probe.connection.closed


@pytest.mark.parametrize("phase", ["connect", "begin", "body", "commit"])
async def test_database_errors_are_safe_and_phase_specific(phase: str) -> None:
    secret_error = SQLAlchemyError("password=SECRET SQL RAW CONTENT")
    transaction = TransactionProbe(commit_error=secret_error if phase == "commit" else None)
    connection = ConnectionProbe(
        transaction, begin_error=secret_error if phase == "begin" else None
    )
    engine = EngineProbe(connection, error=secret_error if phase == "connect" else None)
    with pytest.raises(PersistenceError) as rejected:
        async with write_transaction(cast(AsyncEngine, engine)):
            if phase == "body":
                raise secret_error
    assert rejected.value.code == (
        "COMMIT_OUTCOME_UNKNOWN" if phase == "commit" else "STORAGE_OPERATION_FAILED"
    )
    assert "SECRET" not in json.dumps(rejected.value.to_dict())
    assert connection.closed == (phase != "connect")


@pytest.mark.parametrize("phase", ["connect", "begin", "body", "commit", "close"])
async def test_cancellation_preserves_the_actual_exception(phase: str) -> None:
    cancellation = CancelledError()
    transaction = TransactionProbe(commit_error=cancellation if phase == "commit" else None)
    connection = ConnectionProbe(
        transaction,
        begin_error=cancellation if phase == "begin" else None,
        close_error=cancellation if phase == "close" else None,
    )
    engine = EngineProbe(connection, error=cancellation if phase == "connect" else None)
    with pytest.raises(CancelledError) as caught:
        async with write_transaction(cast(AsyncEngine, engine)):
            if phase == "body":
                raise cancellation
    assert caught.value is cancellation
    assert getattr(cancellation, "__notes__", []) == (
        ["COMMIT_OUTCOME_UNKNOWN"] if phase in {"commit", "close"} else []
    )


@pytest.mark.parametrize("phase", ["body", "commit"])
async def test_constraint_rejection_is_not_reported_as_uncertain_commit(phase: str) -> None:
    violation = IntegrityError("SQL", {}, Exception("secret"))
    probe = EngineProbe(
        ConnectionProbe(TransactionProbe(commit_error=violation if phase == "commit" else None))
    )
    with pytest.raises(PersistenceError) as rejected:
        async with write_transaction(cast(AsyncEngine, probe)):
            if phase == "body":
                raise violation
    assert rejected.value.code == "PERSISTENCE_CONSTRAINT_REJECTED"


@pytest.mark.parametrize("cleanup", ["rollback", "close", "both"])
@pytest.mark.parametrize("cleanup_error", [SQLAlchemyError, RuntimeError, OSError])
@pytest.mark.parametrize("original_error", [CancelledError, ValueError])
async def test_cleanup_failure_does_not_replace_original_failure(
    cleanup: str, cleanup_error: type[Exception], original_error: type[BaseException]
) -> None:
    original = original_error()
    transaction = TransactionProbe(
        rollback_error=cleanup_error("SECRET rollback") if cleanup in {"rollback", "both"} else None
    )
    connection = ConnectionProbe(
        transaction,
        close_error=cleanup_error("SECRET close") if cleanup in {"close", "both"} else None,
    )
    with pytest.raises(original_error) as caught:
        async with write_transaction(cast(AsyncEngine, EngineProbe(connection))):
            raise original
    assert caught.value is original
    assert original.__notes__ == ["STORAGE_CLEANUP_FAILED"]
    assert connection.closed


def test_storage_checksum_is_distinct_from_native_artifact_identity() -> None:
    raw = b'{ "schema_id": "unregistered" }'
    assert checked_bytes(raw, storage_digest(raw)) is raw
    with pytest.raises(PersistenceError, match="storage checksum"):
        checked_bytes(raw, "0" * 64)


@pytest.mark.parametrize(
    "document",
    [
        None,
        [],
        {},
        {"schema_id": "unregistered", "schema_version": "1.0.0"},
        {"schema_id": "trace_record", "schema_version": "9.0.0"},
        {"schema_id": "experiment_config", "schema_version": "3.1.0"},
        {"schema_id": "run_record", "schema_version": "3.1.0"},
        {"schema_id": "trace_record", "schema_version": "3.1.0"},
        {"schema_id": "structured_output", "schema_version": "2.1.0"},
    ],
)
def test_retention_does_not_grant_unknown_reader_support(document: object) -> None:
    with pytest.raises(PersistenceError):
        inspect_artifact(json.dumps(document).encode())


def test_retention_rejects_duplicate_json_before_schema_dispatch() -> None:
    with pytest.raises(InvalidJsonError):
        inspect_artifact(b'{"schema_id":"trace_record","schema_id":"trace_record"}')


def test_history_view_is_detached_and_request_bound() -> None:
    state = initial_state()
    binding = bind_incident_state(state)
    view = PostgresHistoryView("snapshot", binding, (), (counter_delta(0),))
    assert view.snapshot_records("snapshot") == ()
    assert view.suffix_deltas(binding, binding) == ()
    assert view.checkpoint_deltas(binding, "absent") == ()
    with pytest.raises(CommittedHistoryUnavailable):
        view.snapshot_records("different")
    with pytest.raises(CommittedHistoryUnavailable):
        view.suffix_deltas(binding, binding.model_copy(update={"state_version": 2}))
    with pytest.raises(CommittedHistoryUnavailable):
        view.checkpoint_deltas(binding.model_copy(update={"run_id": "other"}), "delta")
    assert snapshot_bytes(state, "snapshot", None)


@pytest.mark.parametrize("url", ["sqlite+aiosqlite://", "postgresql+psycopg://invalid"])
def test_store_does_not_allow_fallback_dialects(url: str) -> None:
    # A real PostgreSQL asyncpg engine is created without connecting to a server.
    engine = create_async_engine("postgresql+asyncpg://test:test@localhost/test")
    engine.sync_engine.dialect.name = url.split(":")[0]
    with pytest.raises(ValueError, match="PostgreSQL with asyncpg"):
        PostgresStore(engine)


@pytest.mark.parametrize(
    "url", ["not-a-url", "sqlite+aiosqlite://", "postgresql+psycopg://user:SECRET@localhost/db"]
)
def test_url_rejection_occurs_before_optional_driver_import(url: str) -> None:
    with pytest.raises(ValueError, match="PostgreSQL with asyncpg") as rejected:
        PostgresStore.from_url(url)
    assert "SECRET" not in str(rejected.value)


def test_original_extra_attributes_are_rejected_before_export() -> None:
    from incident_platform.persistence.records import source_document

    change = counter_delta(0)
    change.__dict__["unregistered"] = "SECRET"
    with pytest.raises(PersistenceError) as rejected:
        source_document(change)
    assert rejected.value.code == "INVALID_STORAGE_SOURCE"
    assert "SECRET" not in json.dumps(rejected.value.to_dict())


@pytest.mark.parametrize("value", ["", "has whitespace", "SECRET/password", "é"])
def test_invalid_storage_ids_are_safe_rejections(value: str) -> None:
    from incident_platform.persistence.records import checked_id

    with pytest.raises(PersistenceError) as rejected:
        checked_id(value)
    assert rejected.value.code == "INVALID_STORAGE_ID"
    assert value not in rejected.value.message or not value


@pytest.mark.parametrize("index", ["state", "delta"])
def test_corrupted_state_or_delta_indexes_cannot_relabel_original_artifacts(index: str) -> None:
    from sqlalchemy.engine import RowMapping

    from incident_platform.persistence.records import document_bytes
    from incident_platform.persistence.store import _delta, _state

    state = initial_state()
    change = counter_delta(0)
    value = state if index == "state" else change
    raw = document_bytes(value)
    row = {
        **value.model_dump(mode="json"),
        "document": raw,
        "storage_sha256": storage_digest(raw),
        "state_hash": bind_incident_state(state).state_hash.value,
    }
    read = _state if index == "state" else _delta
    assert read(cast(RowMapping, row)) == value
    row["run_id"] = "relabelled-run"
    with pytest.raises(PersistenceError) as rejected:
        read(cast(RowMapping, row))
    assert rejected.value.code == "STORAGE_INTEGRITY_MISMATCH"


@pytest.mark.parametrize("field", ["evidence_id", "identity", "delivery"])
def test_corrupted_evidence_metadata_does_not_become_canonical(field: str) -> None:
    from persistence_fixtures import evidence
    from sqlalchemy.engine import RowMapping

    from incident_platform.ingestion.service import validated_evidence_identity
    from incident_platform.persistence.evidence import evidence_from_row
    from incident_platform.persistence.records import document_bytes

    accepted = evidence("synthetic")
    raw, delivery = document_bytes(accepted.record), document_bytes(accepted.delivery)
    row = {
        "run_id": accepted.delivery.run_id,
        "evidence_id": accepted.record.evidence_id,
        "identity": validated_evidence_identity(accepted.record)[1],
        "document": raw,
        "storage_sha256": storage_digest(raw),
        "delivery": delivery,
        "delivery_sha256": storage_digest(delivery),
    }
    assert evidence_from_row(cast(RowMapping, row)) == accepted
    row[field] = b"corrupt" if field == "delivery" else "corrupt"
    with pytest.raises(PersistenceError):
        evidence_from_row(cast(RowMapping, row))


@pytest.mark.parametrize("cleanup", ["rollback", "close", "both"])
@pytest.mark.parametrize("cleanup_error", [SQLAlchemyError, RuntimeError, OSError])
async def test_uncertain_commit_cancellation_has_only_its_fixed_category(
    cleanup: str, cleanup_error: type[Exception]
) -> None:
    cancellation = CancelledError()
    transaction = TransactionProbe(
        commit_error=cancellation,
        rollback_error=cleanup_error("SECRET rollback")
        if cleanup in {"rollback", "both"}
        else None,
    )
    connection = ConnectionProbe(
        transaction,
        close_error=cleanup_error("SECRET close") if cleanup in {"close", "both"} else None,
    )
    engine = EngineProbe(connection)
    with pytest.raises(CancelledError) as caught:
        async with write_transaction(cast(AsyncEngine, engine)):
            pass
    assert caught.value is cancellation
    assert cancellation.__notes__ == ["COMMIT_OUTCOME_UNKNOWN"]


@pytest.mark.parametrize("phase", ["connect", "begin", "body", "commit"])
@pytest.mark.parametrize("error_type", [OSError, TimeoutError, RuntimeError])
async def test_unmapped_commit_errors_require_reconciliation_only_after_commit_starts(
    phase: str, error_type: type[Exception]
) -> None:
    original = error_type("SECRET driver detail")
    transaction = TransactionProbe(commit_error=original if phase == "commit" else None)
    connection = ConnectionProbe(
        transaction,
        begin_error=original if phase == "begin" else None,
    )
    engine = EngineProbe(connection, error=original if phase == "connect" else None)
    expected = CommitOutcomeUnknown if phase == "commit" else error_type
    with pytest.raises(expected) as caught:
        async with write_transaction(cast(AsyncEngine, engine)):
            if phase == "body":
                raise original
    if phase == "commit":
        assert isinstance(caught.value, CommitOutcomeUnknown)
        assert caught.value.code == "COMMIT_OUTCOME_UNKNOWN"
        assert "SECRET" not in json.dumps(caught.value.to_dict())
    else:
        assert caught.value is original
    assert connection.closed == (phase != "connect")


@pytest.mark.parametrize("phase", ["body", "commit", "close"])
@pytest.mark.parametrize("error_type", [KeyboardInterrupt, SystemExit])
async def test_interpreter_control_exceptions_are_not_converted(
    phase: str, error_type: type[BaseException]
) -> None:
    original = error_type()
    transaction = TransactionProbe(commit_error=original if phase == "commit" else None)
    connection = ConnectionProbe(transaction, close_error=original if phase == "close" else None)
    with pytest.raises(error_type) as caught:
        async with write_transaction(cast(AsyncEngine, EngineProbe(connection))):
            if phase == "body":
                raise original
    assert caught.value is original
    assert getattr(original, "__notes__", []) == []
    assert connection.closed


@pytest.mark.parametrize("error_type", [SQLAlchemyError, RuntimeError, OSError])
async def test_cleanup_without_an_original_failure_is_a_safe_storage_error(
    error_type: type[Exception],
) -> None:
    connection = ConnectionProbe(TransactionProbe(), close_error=error_type("SECRET close"))
    with pytest.raises(PersistenceError) as caught:
        async with write_transaction(cast(AsyncEngine, EngineProbe(connection))):
            pass
    assert caught.value.code == "STORAGE_CLEANUP_FAILED"
    assert "SECRET" not in json.dumps(caught.value.to_dict())
    assert connection.closed


@pytest.mark.parametrize("kind", ["sop", "dt"])
@pytest.mark.parametrize(
    "field",
    [
        "schema_id",
        "schema_version",
        "native_id",
        "run_id",
        "incident_id",
        "input_state_version",
        "accepted_state_version",
        "hash_value",
        "hash_algorithm",
        "canonicalization_id",
        "projection_id",
        "storage_sha256",
    ],
)
def test_accepted_audit_indexes_never_relabel_complete_native_artifacts(
    kind: str,
    field: str,
) -> None:
    from sop_engine_fixtures import setup
    from sqlalchemy.engine import RowMapping
    from test_digital_twin_context import _environment

    from incident_platform.persistence.associations import artifact_identity, association_from_row
    from incident_platform.sop.evaluator import evaluate_sop
    from incident_platform.state import parse_incident_state

    if kind == "sop":
        sources, document, inp = setup()
        artifact = evaluate_sop(
            "synthetic-eval",
            inp,
            retained_state=parse_incident_state(document),
            source_reader=sources,
        )
    else:
        env = _environment()
        artifact = env.service.retrieve(env.query)
    raw, reference, binding = artifact_identity(artifact)
    row = {
        "run_id": binding.run_id,
        "incident_id": binding.incident_id,
        "input_state_version": binding.state_version,
        "accepted_state_version": binding.state_version + 1,
        "schema_id": artifact.schema_id,
        "schema_version": artifact.schema_version,
        "native_id": getattr(reference, "evaluation_id", getattr(reference, "context_id", None)),
        "hash_value": reference.artifact_hash.value,
        "hash_algorithm": reference.artifact_hash.hash_algorithm,
        "canonicalization_id": reference.artifact_hash.canonicalization_id,
        "projection_id": reference.artifact_hash.projection_id,
        "document": raw,
        "storage_sha256": storage_digest(raw),
    }
    assert artifact_identity(association_from_row(cast(RowMapping, row)))[0] == raw
    row[field] = 123 if field.endswith("state_version") else "corrupt"
    with pytest.raises(PersistenceError) as caught:
        association_from_row(cast(RowMapping, row))
    assert caught.value.code == "STORAGE_INTEGRITY_MISMATCH"


def test_application_resolver_identity_is_explicit_and_checked() -> None:
    from incident_platform.persistence import SopResolverIdentity

    with pytest.raises(PersistenceError, match="identifier"):
        SopResolverIdentity("request/selected", "r1")


async def test_typed_commands_require_installed_dependencies_before_any_database_access() -> None:
    from sop_engine_fixtures import setup
    from test_digital_twin_context import _environment

    from incident_platform.sop.evaluator import evaluate_sop
    from incident_platform.state import parse_incident_state

    engine = create_async_engine("postgresql+asyncpg://unreachable.invalid/db")
    store = PostgresStore(engine)
    sources, document, inp = setup()
    evaluation = evaluate_sop(
        "candidate", inp, retained_state=parse_incident_state(document), source_reader=sources
    )
    with pytest.raises(PersistenceError, match="SOP resolver"):
        await store.commit_sop_missing_delta(
            inp.state, counter_delta(0), evaluation, receipt_id="sop"
        )
    env = _environment()
    reference = env.sources.retain(env.service.retrieve(env.query))
    with pytest.raises(PersistenceError, match="DT verification"):
        await store.commit_dt_context_delta(
            env.query.state, counter_delta(0), reference, receipt_id="dt"
        )
    await engine.dispose()


@pytest.mark.parametrize("failure", ["missing", "denied", "unavailable", "ordinary"])
def test_context_owner_failures_are_not_promoted_to_a_commit(failure: str) -> None:
    from test_digital_twin_context import _environment

    from incident_platform.digital_twin.context import DtContextValidationError
    from incident_platform.digital_twin.context_ports import (
        ContextDependencyUnavailable,
    )
    from incident_platform.persistence.associations import (
        DtVerificationDependencies,
        dt_context_service,
    )

    env = _environment()
    reference = env.sources.retain(env.service.retrieve(env.query))
    if failure == "missing":
        env.sources.contexts.clear()
    elif failure == "denied":
        env.sources.denied = True
    else:
        env.sources.failure = (
            ContextDependencyUnavailable() if failure == "unavailable" else RuntimeError("owner")
        )
    dependencies = DtVerificationDependencies(
        env.sources, env.policy, lambda: "unused", lambda: "unused"
    )
    expected = RuntimeError if failure == "ordinary" else DtContextValidationError
    with pytest.raises(expected):
        dt_context_service(cast(Connection, None), initial_state(), dependencies).verify_retained(
            reference
        )
