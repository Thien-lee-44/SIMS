from fastapi import FastAPI

from incident_platform.ingestion.api_router import create_evidence_router
from incident_platform.ingestion.service import (
    EvidenceIngestionService,
    InMemoryEvidenceCanonicalStore,
)


def create_app(
    service: EvidenceIngestionService | None = None,
    *,
    enable_scenario_ingestion: bool = False,
) -> FastAPI:
    """Compose the API; the trusted Scenario ingestion route is opt-in."""

    app = FastAPI(
        title="Smart Incident Management System API",
        version="0.1.0",
    )
    if service is not None and not enable_scenario_ingestion:
        raise ValueError("service requires enable_scenario_ingestion=True")
    if enable_scenario_ingestion:
        ingestion_service = service or EvidenceIngestionService(
            InMemoryEvidenceCanonicalStore()
        )
        app.include_router(create_evidence_router(ingestion_service))

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
