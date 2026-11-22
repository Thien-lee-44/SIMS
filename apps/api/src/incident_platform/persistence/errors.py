"""Safe storage failures do not include SQL, credentials or rejected artifacts."""

from incident_platform.contracts.errors import ArtifactRejectedError


class PersistenceError(ArtifactRejectedError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message

    def to_dict(self) -> dict[str, object]:
        return {"code": self.code, "message": self.message}


class CommitOutcomeUnknown(PersistenceError):
    def __init__(self) -> None:
        super().__init__(
            "COMMIT_OUTCOME_UNKNOWN", "commit outcome requires independent receipt reconciliation"
        )
