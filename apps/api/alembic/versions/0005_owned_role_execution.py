"""Live role execution ownership; no imported trace or terminal commit authority."""

from alembic import op

revision = "0005_owned_role_execution"
down_revision = "0004_owned_terminal_commands"
branch_labels = None
depends_on = None
STATEMENTS = (
    "CREATE TABLE owned_role_executions (\n\texecution_id VARCHAR(128) NOT NULL, \n\trun_id VARCHAR(128) NOT NULL, \n\tincident_id VARCHAR(128) NOT NULL, \n\tstate_version BIGINT NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (execution_id), \n\tFOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version)\n)",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON owned_role_executions FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
    "CREATE TABLE owned_role_events (\n\texecution_id VARCHAR(128) NOT NULL, \n\tsequence BIGINT NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (execution_id, sequence), \n\tFOREIGN KEY(execution_id) REFERENCES owned_role_executions (execution_id), \n\tCONSTRAINT owned_role_sequence_nonnegative CHECK (sequence >= 0)\n)",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON owned_role_events FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM owned_role_executions) OR EXISTS (SELECT 1 FROM owned_role_events) THEN
            RAISE EXCEPTION 'owned role execution history prevents downgrade';
        END IF;
    END $$;""")
    op.execute("DROP TABLE owned_role_events")
    op.execute("DROP TABLE owned_role_executions")
