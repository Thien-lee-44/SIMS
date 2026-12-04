from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import create_async_engine

from incident_platform.common.environment import read_environment
from incident_platform.contracts.errors import ArtifactRejectedError
from incident_platform.contracts.fields import StableId
from incident_platform.contracts.strict_json import strict_json_loads
from incident_platform.guidance.store import GuidanceStore, GuideScope


class GuidanceSettings(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    site_id: StableId
    scope_id: StableId
    policy_id: StableId
    words: Annotated[str, Field(min_length=1, max_length=160)]
    database_env: Annotated[str, Field(pattern=r"^[A-Z][A-Z0-9_]{0,127}$")] = "GUIDANCE_DATABASE_URL"
    database_schema: Annotated[str, Field(pattern=r"^[a-z_][a-z0-9_]{0,62}$")] = "public"
    mode: Literal["template", "model"] = "template"

    @classmethod
    def load(cls, path: Path) -> "GuidanceSettings":
        try:
            with path.open("rb") as handle:
                return cls.model_validate(strict_json_loads(handle.read(16_385)))
        except (OSError, ValueError, ArtifactRejectedError):
            raise ValueError("Guidance settings cannot be read.") from None

    def open_store(self) -> GuidanceStore:
        try:
            url = make_url(read_environment(self.database_env, ""))
        except ArgumentError:
            raise ValueError("Set the selected guidance database URL.") from None
        if url.drivername != "postgresql+asyncpg":
            raise ValueError("Use a PostgreSQL guidance database URL.")
        return GuidanceStore(create_async_engine(
            url, pool_size=2, max_overflow=0, pool_timeout=1, hide_parameters=True,
            connect_args={
                "timeout": 1,
                "server_settings": {"search_path": self.database_schema, "statement_timeout": "1000"},
            },
        ), GuideScope(self.site_id, self.scope_id, self.policy_id))
