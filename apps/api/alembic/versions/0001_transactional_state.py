"""Initial PostgreSQL transactional State and artifact retention.

This migration freezes its DDL; it never imports evolving application metadata.
"""

from alembic import op

revision = "0001_transactional_state"
down_revision = None
branch_labels = None
depends_on = None


STATEMENTS = (
    """CREATE TABLE canonical_evidence (
	run_id VARCHAR(128) NOT NULL,
	evidence_id VARCHAR(128) NOT NULL,
	identity TEXT NOT NULL,
	delivery BYTEA NOT NULL,
	delivery_sha256 VARCHAR(64) NOT NULL,
	document BYTEA NOT NULL,
	storage_sha256 VARCHAR(64) NOT NULL,
	PRIMARY KEY (run_id, evidence_id)
)""",
    """CREATE TABLE retained_artifacts (
	artifact_id VARCHAR(128) NOT NULL,
	run_id VARCHAR(128),
	schema_id VARCHAR(128) NOT NULL,
	schema_version VARCHAR(32) NOT NULL,
	document BYTEA NOT NULL,
	storage_sha256 VARCHAR(64) NOT NULL,
	PRIMARY KEY (artifact_id)
)""",
    """CREATE TABLE state_versions (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	state_version BIGINT NOT NULL,
	producing_delta_id VARCHAR(128),
	state_hash VARCHAR(64) NOT NULL,
	document BYTEA NOT NULL,
	storage_sha256 VARCHAR(64) NOT NULL,
	PRIMARY KEY (run_id, incident_id, state_version),
	CONSTRAINT state_version_range CHECK (state_version BETWEEN 0 AND 9007199254740991),
	CONSTRAINT state_version_origin CHECK ((state_version = 0 AND producing_delta_id IS NULL) OR (state_version > 0 AND producing_delta_id IS NOT NULL))
)""",
    """CREATE TABLE incident_heads (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	state_version BIGINT NOT NULL,
	PRIMARY KEY (run_id, incident_id),
	FOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version)
)""",
    """CREATE TABLE source_versions (
	schema_id VARCHAR(128) NOT NULL,
	source_id VARCHAR(128) NOT NULL,
	data_version VARCHAR(128) NOT NULL,
	artifact_id VARCHAR(128) NOT NULL,
	PRIMARY KEY (schema_id, source_id, data_version),
	FOREIGN KEY(artifact_id) REFERENCES retained_artifacts (artifact_id),
	CONSTRAINT controlled_source_family CHECK (schema_id IN ('sop_definition', 'dt_snapshot'))
)""",
    """CREATE TABLE state_deltas (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	to_state_version BIGINT NOT NULL,
	from_state_version BIGINT NOT NULL,
	delta_id VARCHAR(128) NOT NULL,
	document BYTEA NOT NULL,
	storage_sha256 VARCHAR(64) NOT NULL,
	PRIMARY KEY (run_id, incident_id, to_state_version),
	CONSTRAINT scoped_delta_id UNIQUE (run_id, incident_id, delta_id),
	CONSTRAINT version_delta_identity UNIQUE (run_id, incident_id, to_state_version, delta_id),
	CONSTRAINT adjacent_delta_versions CHECK (to_state_version = from_state_version + 1 AND from_state_version >= 0),
	FOREIGN KEY(run_id, incident_id, from_state_version) REFERENCES state_versions (run_id, incident_id, state_version),
	CONSTRAINT delta_has_version FOREIGN KEY(run_id, incident_id, to_state_version) REFERENCES state_versions (run_id, incident_id, state_version) DEFERRABLE INITIALLY DEFERRED
)""",
    """CREATE TABLE state_evidence_refs (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	state_version BIGINT NOT NULL,
	evidence_id VARCHAR(128) NOT NULL,
	PRIMARY KEY (run_id, incident_id, state_version, evidence_id),
	FOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version),
	FOREIGN KEY(run_id, evidence_id) REFERENCES canonical_evidence (run_id, evidence_id)
)""",
    """CREATE TABLE state_snapshots (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	snapshot_id VARCHAR(128) NOT NULL,
	state_version BIGINT NOT NULL,
	snapshot_hash VARCHAR(64) NOT NULL,
	document BYTEA NOT NULL,
	storage_sha256 VARCHAR(64) NOT NULL,
	PRIMARY KEY (run_id, incident_id, snapshot_id),
	FOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version)
)""",
    """CREATE TABLE commit_receipts (
	receipt_id VARCHAR(128) NOT NULL,
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	to_state_version BIGINT NOT NULL,
	delta_id VARCHAR(128) NOT NULL,
	PRIMARY KEY (receipt_id),
	CONSTRAINT one_receipt_per_transition UNIQUE (run_id, incident_id, to_state_version),
	FOREIGN KEY(run_id, incident_id, to_state_version, delta_id) REFERENCES state_deltas (run_id, incident_id, to_state_version, delta_id)
)""",
    """CREATE TABLE operator_decision_refs (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	to_state_version BIGINT NOT NULL,
	decision_id VARCHAR(128) NOT NULL,
	actor_id VARCHAR(128) NOT NULL,
	PRIMARY KEY (run_id, incident_id, to_state_version, decision_id),
	FOREIGN KEY(run_id, incident_id, to_state_version) REFERENCES state_deltas (run_id, incident_id, to_state_version)
)""",
    """CREATE TABLE state_source_refs (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	state_version BIGINT NOT NULL,
	schema_id VARCHAR(128) NOT NULL,
	source_id VARCHAR(128) NOT NULL,
	data_version VARCHAR(128) NOT NULL,
	PRIMARY KEY (run_id, incident_id, state_version, schema_id, source_id, data_version),
	FOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version),
	FOREIGN KEY(schema_id, source_id, data_version) REFERENCES source_versions (schema_id, source_id, data_version)
)""",
    """ALTER TABLE state_versions ADD CONSTRAINT version_has_delta FOREIGN KEY(run_id, incident_id, state_version, producing_delta_id) REFERENCES state_deltas (run_id, incident_id, to_state_version, delta_id) DEFERRABLE INITIALLY DEFERRED""",
    """CREATE FUNCTION reject_immutable_history() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'immutable history cannot be mutated' USING ERRCODE = '55000'; END; $$""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON canonical_evidence FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON retained_artifacts FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON state_versions FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON source_versions FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON state_deltas FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON state_evidence_refs FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON state_snapshots FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON commit_receipts FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON operator_decision_refs FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON state_source_refs FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM state_versions) OR EXISTS (SELECT 1 FROM canonical_evidence)
           OR EXISTS (SELECT 1 FROM retained_artifacts) THEN
            RAISE EXCEPTION 'retained history prevents downgrade';
        END IF;
    END $$""")
    op.execute("ALTER TABLE state_versions DROP CONSTRAINT version_has_delta")
    op.execute("DROP TABLE state_source_refs")
    op.execute("DROP TABLE operator_decision_refs")
    op.execute("DROP TABLE commit_receipts")
    op.execute("DROP TABLE state_snapshots")
    op.execute("DROP TABLE state_evidence_refs")
    op.execute("DROP TABLE state_deltas")
    op.execute("DROP TABLE source_versions")
    op.execute("DROP TABLE incident_heads")
    op.execute("DROP TABLE state_versions")
    op.execute("DROP TABLE retained_artifacts")
    op.execute("DROP TABLE canonical_evidence")
    op.execute("DROP FUNCTION reject_immutable_history()")
