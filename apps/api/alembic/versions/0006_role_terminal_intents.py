"""Bind owned role completion to its canonical terminal command."""

from alembic import op

revision = "0006_role_terminal_intents"
down_revision = "0005_owned_role_execution"
branch_labels = None
depends_on = None
STATEMENTS = (
    'CREATE TABLE role_terminal_intents (\n\tcommand_id VARCHAR(128) NOT NULL, \n\texecution_id VARCHAR(128) NOT NULL, \n\tcompletion_sequence BIGINT NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (command_id), \n\tFOREIGN KEY(command_id) REFERENCES terminal_commands (command_id), \n\tFOREIGN KEY(execution_id, completion_sequence) REFERENCES owned_role_events (execution_id, sequence), \n\tCONSTRAINT role_terminal_execution_identity CHECK (command_id = execution_id)\n)',
    "CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON role_terminal_intents FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()",
)


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM role_terminal_intents) THEN
            RAISE EXCEPTION 'role terminal intent history prevents downgrade';
        END IF;
    END $$;""")
    op.execute("DROP TABLE role_terminal_intents")
