"""Application-selected context dependencies; request data never chooses adapters."""

from typing import Protocol

from incident_platform.contracts.artifact_references import DtContextArtifactRef, DtSnapshotRef
from incident_platform.digital_twin.context_model import ContextQuery, PermissionIdentity
from incident_platform.state.binding import StateBinding


class ContextAccessDenied(Exception):
    """A dependency independently denied the application caller access."""


class ContextDependencyUnavailable(Exception):
    """A required retained record or permission verifier is unavailable."""


class RetainedContextSources(Protocol):
    """Resolve independent retained sources, including their application provenance.

    The service verifies identities; a matching hash cannot establish the origin
    of a record. Production retention/authentication adapters are not supplied.
    Current read authorization is the application's/adapter's separate concern.
    """

    def load_state(self, binding: StateBinding) -> object | None: ...

    def load_snapshot(self, reference: DtSnapshotRef) -> object | None: ...

    def load_context(self, reference: DtContextArtifactRef) -> object | None: ...


class ContextPolicyProvider(Protocol):
    """Application authority chosen in composition, never a serialized trust claim."""

    def authorize(self, query: ContextQuery) -> object | None: ...

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        """Verify the exact historical decision, not a replacement current grant."""
        ...
