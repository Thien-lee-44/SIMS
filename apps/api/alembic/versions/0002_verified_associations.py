"""Source-recomputed Delta audit associations; never promote generic imports."""

from alembic import op

revision = "0002_verified_associations"
down_revision = "0001_transactional_state"
branch_labels = None
depends_on = None

STATEMENTS = (
    """CREATE TABLE accepted_delta_artifacts (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	accepted_state_version BIGINT NOT NULL,
	input_state_version BIGINT NOT NULL,
	schema_id VARCHAR(128) NOT NULL,
	schema_version VARCHAR(32) NOT NULL,
	native_id VARCHAR(128) NOT NULL,
	hash_value VARCHAR(64) NOT NULL,
	hash_algorithm VARCHAR(128) NOT NULL,
	canonicalization_id VARCHAR(128) NOT NULL,
	projection_id VARCHAR(128) NOT NULL,
	document BYTEA NOT NULL,
	storage_sha256 VARCHAR(64) NOT NULL,
	PRIMARY KEY (run_id, incident_id, accepted_state_version),
	CONSTRAINT accepted_artifact_position CHECK (accepted_state_version = input_state_version + 1),
	CONSTRAINT accepted_artifact_family CHECK (schema_id IN ('sop_evaluation', 'dt_context') AND schema_version = '1.0.0'),
	CONSTRAINT accepted_native_identity UNIQUE (run_id, incident_id, schema_id, native_id),
	CONSTRAINT accepted_family UNIQUE (run_id, incident_id, accepted_state_version, schema_id),
	FOREIGN KEY(run_id, incident_id, accepted_state_version) REFERENCES commit_receipts (run_id, incident_id, to_state_version),
	FOREIGN KEY(run_id, incident_id, input_state_version) REFERENCES state_versions (run_id, incident_id, state_version)
)""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON accepted_delta_artifacts FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
    """CREATE TABLE accepted_sop_item_bindings (
	run_id VARCHAR(128) NOT NULL,
	incident_id VARCHAR(128) NOT NULL,
	accepted_state_version BIGINT NOT NULL,
	schema_id VARCHAR(128) NOT NULL,
	sop_id VARCHAR(128) NOT NULL,
	sop_data_version VARCHAR(128) NOT NULL,
	step_id VARCHAR(128) NOT NULL,
	requirement_id VARCHAR(128) NOT NULL,
	missing_information_id VARCHAR(128) NOT NULL,
	PRIMARY KEY (run_id, incident_id, accepted_state_version, sop_id, sop_data_version, step_id, requirement_id),
	CONSTRAINT sop_binding_family CHECK (schema_id = 'sop_evaluation'),
	UNIQUE (run_id, incident_id, accepted_state_version, missing_information_id),
	FOREIGN KEY(run_id, incident_id, accepted_state_version, schema_id) REFERENCES accepted_delta_artifacts (run_id, incident_id, accepted_state_version, schema_id)
)""",
    """CREATE INDEX sop_missing_history ON accepted_sop_item_bindings (run_id, incident_id, missing_information_id, accepted_state_version)""",
    """CREATE INDEX sop_requirement_history ON accepted_sop_item_bindings (run_id, incident_id, sop_id, sop_data_version, step_id, requirement_id, accepted_state_version)""",
    """CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON accepted_sop_item_bindings FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()""",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM accepted_delta_artifacts) THEN
            RAISE EXCEPTION 'retained associations prevent downgrade';
        END IF;
    END $$""")
    op.execute("DROP TABLE accepted_sop_item_bindings")
    op.execute("DROP TABLE accepted_delta_artifacts")
