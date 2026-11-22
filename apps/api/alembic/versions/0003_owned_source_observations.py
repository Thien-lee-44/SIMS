"""Append-only production observations, not canonical State acceptance."""

from alembic import op

revision = "0003_owned_source_observations"
down_revision = "0002_verified_associations"
branch_labels = None
depends_on = None

STATEMENTS = (
    """CREATE TABLE source_observations (
	receipt_id VARCHAR(128) NOT NULL, 
	run_id VARCHAR(128) NOT NULL, 
	incident_id VARCHAR(128) NOT NULL, 
	state_version BIGINT NOT NULL, 
	state_hash VARCHAR(64) NOT NULL, 
	schema_id VARCHAR(128) NOT NULL, 
	schema_version VARCHAR(32) NOT NULL, 
	native_id VARCHAR(128) NOT NULL, 
	hash_value VARCHAR(64) NOT NULL, 
	hash_algorithm VARCHAR(128) NOT NULL, 
	canonicalization_id VARCHAR(128) NOT NULL, 
	projection_id VARCHAR(128) NOT NULL, 
	request_document BYTEA NOT NULL, 
	request_sha256 VARCHAR(64) NOT NULL, 
	document BYTEA NOT NULL, 
	storage_sha256 VARCHAR(64) NOT NULL, 
	PRIMARY KEY (receipt_id), 
	CONSTRAINT owned_observation_family CHECK (schema_id IN ('sop_evaluation', 'dt_context') AND schema_version = '1.0.0'), 
	CONSTRAINT owned_observation_native_id UNIQUE (run_id, incident_id, schema_id, native_id), 
	FOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version)
)""",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON source_observations FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM source_observations) THEN
            RAISE EXCEPTION 'owned observations prevent downgrade';
        END IF;
    END $$""")
    op.execute("DROP TABLE source_observations")
