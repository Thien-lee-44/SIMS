"""Owned bounded source dependency-refresh reservations and results."""

from alembic import op

revision = "0008_owned_dependency_refresh"
down_revision = "0007_owned_role_episodes"
branch_labels = None
depends_on = None
STATEMENTS = ('\nCREATE TABLE source_dependency_refreshes (\n\trefresh_id VARCHAR(128) NOT NULL, \n\tparent_owner_id VARCHAR(128) NOT NULL, \n\tparent_id VARCHAR(128) NOT NULL, \n\toriginal_sop_receipt_id VARCHAR(128) NOT NULL, \n\trun_id VARCHAR(128) NOT NULL, \n\tincident_id VARCHAR(128) NOT NULL, \n\tstate_version BIGINT NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (refresh_id), \n\tCONSTRAINT one_owned_dependency_closure UNIQUE (parent_owner_id, parent_id, original_sop_receipt_id), \n\tFOREIGN KEY(run_id, incident_id, state_version) REFERENCES state_versions (run_id, incident_id, state_version), \n\tFOREIGN KEY(original_sop_receipt_id) REFERENCES source_observations (receipt_id)\n)\n\n', 'CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON source_dependency_refreshes FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()', '\nCREATE TABLE source_dependency_refresh_events (\n\trefresh_id VARCHAR(128) NOT NULL, \n\tsequence BIGINT NOT NULL, \n\tdocument BYTEA NOT NULL, \n\tstorage_sha256 VARCHAR(64) NOT NULL, \n\tPRIMARY KEY (refresh_id, sequence), \n\tFOREIGN KEY(refresh_id) REFERENCES source_dependency_refreshes (refresh_id), \n\tCONSTRAINT dependency_refresh_sequence_nonnegative CHECK (sequence >= 0)\n)\n\n', 'CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON source_dependency_refresh_events FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()')


def upgrade() -> None:
    for statement in STATEMENTS:
        op.execute(statement)


def downgrade() -> None:
    op.execute("""DO $$ BEGIN
        IF EXISTS (SELECT 1 FROM source_dependency_refreshes)
            OR EXISTS (SELECT 1 FROM source_dependency_refresh_events) THEN
            RAISE EXCEPTION 'owned dependency refresh history prevents downgrade';
        END IF;
    END $$;""")
    op.execute("DROP TABLE source_dependency_refresh_events")
    op.execute("DROP TABLE source_dependency_refreshes")
