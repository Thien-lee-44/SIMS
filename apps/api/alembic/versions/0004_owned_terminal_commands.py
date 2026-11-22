"""Owned terminal reservations and atomic publication outbox; no delivery worker."""

from alembic import op

revision = "0004_owned_terminal_commands"
down_revision = "0003_owned_source_observations"
branch_labels = None
depends_on = None

STATEMENTS = (
    "CREATE TABLE terminal_commands (\n\tcommand_id VARCHAR(128) NOT NULL, \n\trun_id VARCHAR(128) NOT NULL, \n\tincident_id VARCHAR(128) NOT NULL, \n\tstate_version BIGINT NOT NULL, \n\tcreated_at VARCHAR(32) NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (command_id), \n\tFOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version)\n)",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON terminal_commands FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
    "CREATE TABLE terminal_preparations (\n\tcommand_id VARCHAR(128) NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (command_id), \n\tFOREIGN KEY(command_id) REFERENCES terminal_commands (command_id)\n)",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON terminal_preparations FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
    "CREATE TABLE terminal_outcomes (\n\tcommand_id VARCHAR(128) NOT NULL, \n\tdisposition VARCHAR(128) NOT NULL, \n\treceipt_id VARCHAR(128), \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (command_id), \n\tFOREIGN KEY(command_id) REFERENCES terminal_commands (command_id), \n\tFOREIGN KEY(receipt_id) REFERENCES commit_receipts (receipt_id), \n\tCONSTRAINT terminal_outcome_kind CHECK (disposition IN ('committed', 'not_terminal', 'failed', 'cancelled')), \n\tCONSTRAINT terminal_outcome_receipt CHECK ((disposition = 'committed') = (receipt_id IS NOT NULL))\n)",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON terminal_outcomes FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
    "CREATE TABLE terminal_outbox (\n\tevent_id VARCHAR(128) NOT NULL, \n\tcommand_id VARCHAR(128) NOT NULL, \n\trun_id VARCHAR(128) NOT NULL, \n\tincident_id VARCHAR(128) NOT NULL, \n\tstate_version BIGINT NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (event_id), \n\tCONSTRAINT one_terminal_event_per_command UNIQUE (command_id), \n\tFOREIGN KEY(command_id) REFERENCES terminal_outcomes (command_id), \n\tFOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version)\n)",
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON terminal_outbox FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM terminal_commands) OR EXISTS (SELECT 1 FROM terminal_preparations) OR EXISTS (SELECT 1 FROM terminal_outcomes) OR EXISTS (SELECT 1 FROM terminal_outbox) THEN
            RAISE EXCEPTION 'terminal command history prevents downgrade';
        END IF;
    END $$""")
    op.execute("DROP TABLE terminal_outbox")
    op.execute("DROP TABLE terminal_outcomes")
    op.execute("DROP TABLE terminal_preparations")
    op.execute("DROP TABLE terminal_commands")
