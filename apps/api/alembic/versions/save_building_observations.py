"""Keep readings around an incident separately from its reports."""

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "save_building_observations"
down_revision = "create_incident_store"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "building_runs",
        sa.Column("run_id", sa.String(128), primary_key=True),
        sa.Column("document", JSONB, nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True)),
        sa.Column("end_reason", sa.String(32)),
        sa.CheckConstraint("(ended_at IS NULL) = (end_reason IS NULL)", name="source_end_has_time"),
    )
    op.create_table(
        "building_observations",
        sa.Column("run_id", sa.String(128), sa.ForeignKey("building_runs.run_id"), primary_key=True),
        sa.Column("simulation_second", sa.BigInteger, primary_key=True),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("stored_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("document", JSONB, nullable=False),
        sa.CheckConstraint("simulation_second >= 0", name="building_observation_time"),
    )
    op.create_table(
        "incident_building_contexts",
        sa.Column("run_id", sa.String(128), primary_key=True),
        sa.Column("evidence_id", sa.String(128), primary_key=True),
        sa.Column("building_run_id", sa.String(128), sa.ForeignKey("building_runs.run_id"), nullable=False),
        sa.Column("document", JSONB, nullable=False),
        sa.ForeignKeyConstraint(["run_id", "evidence_id"], ["stored_evidence.run_id", "stored_evidence.evidence_id"]),
    )
    for table in ("building_observations", "incident_building_contexts"):
        op.execute(
            f"CREATE TRIGGER immutable_history BEFORE UPDATE OR DELETE OR TRUNCATE ON {table} "
            "FOR EACH STATEMENT EXECUTE FUNCTION reject_immutable_history()"
        )


def downgrade() -> None:
    op.execute("LOCK TABLE incident_building_contexts, building_observations, building_runs IN ACCESS EXCLUSIVE MODE")
    op.execute("""
        DO $$ BEGIN
            IF EXISTS (SELECT 1 FROM incident_building_contexts)
               OR EXISTS (SELECT 1 FROM building_observations)
               OR EXISTS (SELECT 1 FROM building_runs) THEN
                RAISE EXCEPTION 'The building observation tables contain saved data.';
            END IF;
        END $$
    """)
    op.drop_table("incident_building_contexts")
    op.drop_table("building_observations")
    op.drop_table("building_runs")
