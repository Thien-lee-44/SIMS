"""Queue automatic building analyses after their evidence has been saved."""
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

from alembic import op

revision = "queue_building_analysis"
down_revision = "save_building_source_checks"
branch_labels = None
depends_on = None

def upgrade() -> None:
    op.create_table(
        "building_analysis_queue",
        sa.Column("incident_id", sa.String(128), primary_key=True),
        sa.Column("report_id", sa.String(128), nullable=False),
        sa.Column("building_run_id", sa.String(128), nullable=False),
        sa.Column("document", JSONB, nullable=False),
        sa.Column("status", sa.String(32), nullable=False),
        sa.Column("queued_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("result", JSONB), sa.Column("error_code", sa.String(128)),
        sa.ForeignKeyConstraint(["incident_id", "report_id"],
            ["incident_building_contexts.run_id", "incident_building_contexts.evidence_id"]),
        sa.CheckConstraint("status IN ('queued','running','completed','failed')"),
    )
    op.create_index("building_analysis_queue_status", "building_analysis_queue", ["status", "queued_at"])

def downgrade() -> None:
    op.execute("LOCK TABLE building_analysis_queue IN ACCESS EXCLUSIVE MODE")
    op.execute("DO $$ BEGIN IF EXISTS (SELECT 1 FROM building_analysis_queue) THEN RAISE EXCEPTION 'Saved analysis requests must be kept.'; END IF; END $$")
    op.drop_table("building_analysis_queue")
