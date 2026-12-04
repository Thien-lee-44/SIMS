"""Check saved migration SQL against the PostgreSQL table models."""

from pathlib import Path
from subprocess import run
from sys import executable

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory

from incident_platform.persistence.state_store import PostgresStore

MIGRATIONS = Path(__file__).resolve().parents[2] / "alembic" / "versions"


def test_invalid_database_url_reports_a_fixed_error() -> None:
    private_value = "sample-database-setting"
    url = f"postgresql+asyncpg://test:test@127.0.0.1:{private_value}/test"
    with pytest.raises(ValueError, match="database URL must select PostgreSQL") as caught:
        PostgresStore.from_url(url)
    assert private_value not in str(caught.value)
    assert caught.value.__suppress_context__

    result = run(
        [executable, "-m", "alembic", "-c", "apps/api/alembic.ini", "upgrade", "head"],
        cwd=MIGRATIONS.parents[3], env={"DATABASE_URL": url},
        capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 1
    assert "DATABASE_URL must be a valid PostgreSQL URL" in result.stderr
    assert private_value not in result.stdout + result.stderr


def test_database_has_one_current_head() -> None:
    revisions = ScriptDirectory.from_config(Config(str(MIGRATIONS.parents[1] / "alembic.ini")))
    assert len(revisions.get_heads()) == 1
    assert revisions.get_bases() == ["create_incident_store"]
