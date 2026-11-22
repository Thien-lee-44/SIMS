"""Relational indexes around exact artifacts; Alembic installs this schema."""

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    ForeignKeyConstraint,
    Index,
    LargeBinary,
    MetaData,
    String,
    Table,
    Text,
    UniqueConstraint,
)

metadata = MetaData()
_ID = String(128)
_SCOPE = ("run_id", "incident_id")
_VERSION = (*_SCOPE, "state_version")


def _scope() -> list[Column[str]]:
    return [Column("run_id", _ID, primary_key=True), Column("incident_id", _ID, primary_key=True)]


def _bytes() -> list[Column[bytes] | Column[str]]:
    return [
        Column("document", LargeBinary, nullable=False),
        Column("storage_sha256", String(64), nullable=False),
    ]


state_versions = Table(
    "state_versions",
    metadata,
    *_scope(),
    Column("state_version", BigInteger, primary_key=True),
    Column("producing_delta_id", _ID),
    Column("state_hash", String(64), nullable=False),
    *_bytes(),
    CheckConstraint("state_version BETWEEN 0 AND 9007199254740991", name="state_version_range"),
    CheckConstraint(
        "(state_version = 0 AND producing_delta_id IS NULL) OR (state_version > 0 AND producing_delta_id IS NOT NULL)",
        name="state_version_origin",
    ),
    ForeignKeyConstraint(
        [*_SCOPE, "state_version", "producing_delta_id"],
        [
            "state_deltas.run_id",
            "state_deltas.incident_id",
            "state_deltas.to_state_version",
            "state_deltas.delta_id",
        ],
        name="version_has_delta",
        use_alter=True,
        deferrable=True,
        initially="DEFERRED",
    ),
)
incident_heads = Table(
    "incident_heads",
    metadata,
    *_scope(),
    Column("state_version", BigInteger, nullable=False),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)
state_deltas = Table(
    "state_deltas",
    metadata,
    *_scope(),
    Column("to_state_version", BigInteger, primary_key=True),
    Column("from_state_version", BigInteger, nullable=False),
    Column("delta_id", _ID, nullable=False),
    *_bytes(),
    UniqueConstraint(*_SCOPE, "delta_id", name="scoped_delta_id"),
    UniqueConstraint(*_SCOPE, "to_state_version", "delta_id", name="version_delta_identity"),
    CheckConstraint(
        "to_state_version = from_state_version + 1 AND from_state_version >= 0",
        name="adjacent_delta_versions",
    ),
    ForeignKeyConstraint(
        [*_SCOPE, "from_state_version"], [f"state_versions.{key}" for key in _VERSION]
    ),
    ForeignKeyConstraint(
        [*_SCOPE, "to_state_version"],
        [f"state_versions.{key}" for key in _VERSION],
        name="delta_has_version",
        deferrable=True,
        initially="DEFERRED",
    ),
)
commit_receipts = Table(
    "commit_receipts",
    metadata,
    Column("receipt_id", _ID, primary_key=True),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("to_state_version", BigInteger, nullable=False),
    Column("delta_id", _ID, nullable=False),
    UniqueConstraint(*_SCOPE, "to_state_version", name="one_receipt_per_transition"),
    ForeignKeyConstraint(
        [*_SCOPE, "to_state_version", "delta_id"],
        [
            "state_deltas.run_id",
            "state_deltas.incident_id",
            "state_deltas.to_state_version",
            "state_deltas.delta_id",
        ],
    ),
)
canonical_evidence = Table(
    "canonical_evidence",
    metadata,
    Column("run_id", _ID, primary_key=True),
    Column("evidence_id", _ID, primary_key=True),
    Column("identity", Text, nullable=False),
    Column("delivery", LargeBinary, nullable=False),
    Column("delivery_sha256", String(64), nullable=False),
    *_bytes(),
)
state_evidence_refs = Table(
    "state_evidence_refs",
    metadata,
    *_scope(),
    Column("state_version", BigInteger, primary_key=True),
    Column("evidence_id", _ID, primary_key=True),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
    ForeignKeyConstraint(
        ["run_id", "evidence_id"], ["canonical_evidence.run_id", "canonical_evidence.evidence_id"]
    ),
)
state_snapshots = Table(
    "state_snapshots",
    metadata,
    *_scope(),
    Column("snapshot_id", _ID, primary_key=True),
    Column("state_version", BigInteger, nullable=False),
    Column("snapshot_hash", String(64), nullable=False),
    *_bytes(),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)
retained_artifacts = Table(
    "retained_artifacts",
    metadata,
    Column("artifact_id", _ID, primary_key=True),
    Column("run_id", _ID),
    Column("schema_id", _ID, nullable=False),
    Column("schema_version", String(32), nullable=False),
    *_bytes(),
)
source_versions = Table(
    "source_versions",
    metadata,
    Column("schema_id", _ID, primary_key=True),
    Column("source_id", _ID, primary_key=True),
    Column("data_version", _ID, primary_key=True),
    Column("artifact_id", _ID, nullable=False),
    ForeignKeyConstraint(["artifact_id"], ["retained_artifacts.artifact_id"]),
    CheckConstraint(
        "schema_id IN ('sop_definition', 'dt_snapshot')", name="controlled_source_family"
    ),
)
state_source_refs = Table(
    "state_source_refs",
    metadata,
    *_scope(),
    Column("state_version", BigInteger, primary_key=True),
    Column("schema_id", _ID, primary_key=True),
    Column("source_id", _ID, primary_key=True),
    Column("data_version", _ID, primary_key=True),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
    ForeignKeyConstraint(
        ["schema_id", "source_id", "data_version"],
        ["source_versions.schema_id", "source_versions.source_id", "source_versions.data_version"],
    ),
)
operator_decision_refs = Table(
    "operator_decision_refs",
    metadata,
    *_scope(),
    Column("to_state_version", BigInteger, primary_key=True),
    Column("decision_id", _ID, primary_key=True),
    Column("actor_id", _ID, nullable=False),
    ForeignKeyConstraint(
        [*_SCOPE, "to_state_version"],
        ["state_deltas.run_id", "state_deltas.incident_id", "state_deltas.to_state_version"],
    ),
)
accepted_delta_artifacts = Table(
    "accepted_delta_artifacts",
    metadata,
    *_scope(),
    Column("accepted_state_version", BigInteger, primary_key=True),
    Column("input_state_version", BigInteger, nullable=False),
    Column("schema_id", _ID, nullable=False),
    Column("schema_version", String(32), nullable=False),
    Column("native_id", _ID, nullable=False),
    Column("hash_value", String(64), nullable=False),
    Column("hash_algorithm", _ID, nullable=False),
    Column("canonicalization_id", _ID, nullable=False),
    Column("projection_id", _ID, nullable=False),
    *_bytes(),
    CheckConstraint(
        "accepted_state_version = input_state_version + 1", name="accepted_artifact_position"
    ),
    CheckConstraint(
        "schema_id IN ('sop_evaluation', 'dt_context') AND schema_version = '1.0.0'",
        name="accepted_artifact_family",
    ),
    UniqueConstraint(*_SCOPE, "schema_id", "native_id", name="accepted_native_identity"),
    UniqueConstraint(*_SCOPE, "accepted_state_version", "schema_id", name="accepted_family"),
    ForeignKeyConstraint(
        [*_SCOPE, "accepted_state_version"],
        [
            "commit_receipts.run_id",
            "commit_receipts.incident_id",
            "commit_receipts.to_state_version",
        ],
    ),
    ForeignKeyConstraint(
        [*_SCOPE, "input_state_version"], [f"state_versions.{key}" for key in _VERSION]
    ),
)
accepted_sop_item_bindings = Table(
    "accepted_sop_item_bindings",
    metadata,
    *_scope(),
    Column("accepted_state_version", BigInteger, primary_key=True),
    Column("schema_id", _ID, nullable=False),
    Column("sop_id", _ID, primary_key=True),
    Column("sop_data_version", _ID, primary_key=True),
    Column("step_id", _ID, primary_key=True),
    Column("requirement_id", _ID, primary_key=True),
    Column("missing_information_id", _ID, nullable=False),
    CheckConstraint("schema_id = 'sop_evaluation'", name="sop_binding_family"),
    UniqueConstraint(*_SCOPE, "accepted_state_version", "missing_information_id"),
    ForeignKeyConstraint(
        [*_SCOPE, "accepted_state_version", "schema_id"],
        [
            "accepted_delta_artifacts.run_id",
            "accepted_delta_artifacts.incident_id",
            "accepted_delta_artifacts.accepted_state_version",
            "accepted_delta_artifacts.schema_id",
        ],
    ),
    Index(
        "sop_requirement_history",
        *_SCOPE,
        "sop_id",
        "sop_data_version",
        "step_id",
        "requirement_id",
        "accepted_state_version",
    ),
    Index("sop_missing_history", *_SCOPE, "missing_information_id", "accepted_state_version"),
)
# Production ownership is separate from canonical State acceptance.
source_observations = Table(
    "source_observations",
    metadata,
    Column("receipt_id", _ID, primary_key=True),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("state_version", BigInteger, nullable=False),
    Column("state_hash", String(64), nullable=False),
    Column("schema_id", _ID, nullable=False),
    Column("schema_version", String(32), nullable=False),
    Column("native_id", _ID, nullable=False),
    Column("hash_value", String(64), nullable=False),
    Column("hash_algorithm", _ID, nullable=False),
    Column("canonicalization_id", _ID, nullable=False),
    Column("projection_id", _ID, nullable=False),
    Column("request_document", LargeBinary, nullable=False),
    Column("request_sha256", String(64), nullable=False),
    *_bytes(),
    CheckConstraint(
        "schema_id IN ('sop_evaluation', 'dt_context') AND schema_version = '1.0.0'",
        name="owned_observation_family",
    ),
    UniqueConstraint(*_SCOPE, "schema_id", "native_id", name="owned_observation_native_id"),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)
IMMUTABLE_TABLES = tuple(
    table.name for table in metadata.sorted_tables if table is not incident_heads
)

# Reservations/preparations are observations; only the existing canonical log/head
# plus a committed outcome make a terminal transition authoritative (ADR0028).
terminal_commands = Table(
    "terminal_commands",
    metadata,
    Column("command_id", _ID, primary_key=True),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("state_version", BigInteger, nullable=False),
    Column("created_at", String(32), nullable=False),
    *_bytes(),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)
terminal_preparations = Table(
    "terminal_preparations",
    metadata,
    Column("command_id", _ID, primary_key=True),
    *_bytes(),
    ForeignKeyConstraint(["command_id"], ["terminal_commands.command_id"]),
)
terminal_outcomes = Table(
    "terminal_outcomes",
    metadata,
    Column("command_id", _ID, primary_key=True),
    Column("disposition", _ID, nullable=False),
    Column("receipt_id", _ID),
    *_bytes(),
    ForeignKeyConstraint(["command_id"], ["terminal_commands.command_id"]),
    ForeignKeyConstraint(["receipt_id"], ["commit_receipts.receipt_id"]),
    CheckConstraint(
        "disposition IN ('committed', 'not_terminal', 'failed', 'cancelled')",
        name="terminal_outcome_kind",
    ),
    CheckConstraint(
        "(disposition = 'committed') = (receipt_id IS NOT NULL)", name="terminal_outcome_receipt"
    ),
)
terminal_outbox = Table(
    "terminal_outbox",
    metadata,
    Column("event_id", _ID, primary_key=True),
    Column("command_id", _ID, nullable=False),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("state_version", BigInteger, nullable=False),
    *_bytes(),
    UniqueConstraint("command_id", name="one_terminal_event_per_command"),
    ForeignKeyConstraint(["command_id"], ["terminal_outcomes.command_id"]),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)

# Live owner receipts are separate from imported experiment/trace artifacts.
owned_role_executions = Table(
    "owned_role_executions", metadata,
    Column("execution_id", _ID, primary_key=True),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("state_version", BigInteger, nullable=False),
    *_bytes(),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)
owned_role_events = Table(
    "owned_role_events", metadata,
    Column("execution_id", _ID, primary_key=True),
    Column("sequence", BigInteger, primary_key=True),
    *_bytes(),
    ForeignKeyConstraint(["execution_id"], ["owned_role_executions.execution_id"]),
    CheckConstraint("sequence >= 0", name="owned_role_sequence_nonnegative"),
)

# Role intent is an owned completion selector, separate from standalone request1.
role_terminal_intents = Table(
    "role_terminal_intents", metadata,
    Column("command_id", _ID, primary_key=True),
    Column("execution_id", _ID, nullable=False),
    Column("completion_sequence", BigInteger, nullable=False),
    *_bytes(),
    ForeignKeyConstraint(["command_id"], ["terminal_commands.command_id"]),
    ForeignKeyConstraint(
        ["execution_id", "completion_sequence"],
        ["owned_role_events.execution_id", "owned_role_events.sequence"],
    ),
    CheckConstraint("command_id = execution_id", name="role_terminal_execution_identity"),
)

# ADR0036: separate ownership; legacy no-tool execution events remain exact.
role_episode_executions = Table(
    "role_episode_executions", metadata,
    Column("execution_id", _ID, primary_key=True),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("state_version", BigInteger, nullable=False),
    *_bytes(),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
)
role_episode_events = Table(
    "role_episode_events", metadata,
    Column("execution_id", _ID, primary_key=True),
    Column("sequence", BigInteger, primary_key=True),
    *_bytes(),
    ForeignKeyConstraint(["execution_id"], ["role_episode_executions.execution_id"]),
    CheckConstraint("sequence >= 0", name="role_episode_sequence_nonnegative"),
)

# ADR0040: bounded dependency production ownership, never State acceptance.
source_dependency_refreshes = Table(
    "source_dependency_refreshes", metadata,
    Column("refresh_id", _ID, primary_key=True),
    Column("parent_owner_id", _ID, nullable=False),
    Column("parent_id", _ID, nullable=False),
    Column("original_sop_receipt_id", _ID, nullable=False),
    Column("run_id", _ID, nullable=False),
    Column("incident_id", _ID, nullable=False),
    Column("state_version", BigInteger, nullable=False),
    *_bytes(),
    UniqueConstraint("parent_owner_id", "parent_id", "original_sop_receipt_id",
                     name="one_owned_dependency_closure"),
    ForeignKeyConstraint(_VERSION, [f"state_versions.{key}" for key in _VERSION]),
    ForeignKeyConstraint(["original_sop_receipt_id"], ["source_observations.receipt_id"]),
)
source_dependency_refresh_events = Table(
    "source_dependency_refresh_events", metadata,
    Column("refresh_id", _ID, primary_key=True),
    Column("sequence", BigInteger, primary_key=True),
    *_bytes(),
    ForeignKeyConstraint(["refresh_id"], ["source_dependency_refreshes.refresh_id"]),
    CheckConstraint("sequence >= 0", name="dependency_refresh_sequence_nonnegative"),
)
