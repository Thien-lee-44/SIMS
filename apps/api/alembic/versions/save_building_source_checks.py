"""Keep source checks with the matching incident analyses."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "save_building_source_checks"
down_revision = "save_building_observations"
branch_labels = None
depends_on = None

_TABLE = "building_source_checks"


def upgrade() -> None:
    op.create_table(
        _TABLE,
        sa.Column(
            "execution_id", sa.String(128),
            sa.ForeignKey("role_episode_executions.execution_id"), primary_key=True,
        ),
        sa.Column("incident_id", sa.String(128), nullable=False),
        sa.Column("report_id", sa.String(128), nullable=False),
        sa.Column("document", JSONB, nullable=False),
        sa.ForeignKeyConstraint(
            ["incident_id", "report_id"],
            ["incident_building_contexts.run_id", "incident_building_contexts.evidence_id"],
        ),
    )
    op.execute(
        f"CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON {_TABLE} "
        "FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()"
    )


def downgrade() -> None:
    op.execute(f"LOCK TABLE {_TABLE} IN ACCESS EXCLUSIVE MODE")
    op.execute(f"""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM {_TABLE}) THEN
                RAISE EXCEPTION 'The building source check table contains saved data.';
            END IF;
        END $$
    """)
    op.drop_table(_TABLE)
