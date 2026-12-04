"""Define the source and permission readers supplied by the app."""

from typing import Protocol

from incident_platform.contracts.artifact_references import DtContextArtifactRef, MapReference
from incident_platform.digital_twin.context_model import ContextQuery, PermissionIdentity
from incident_platform.state.binding import StateBinding


class ContextAccessDenied(Exception):
    """A dependency independently denied the application caller access."""


class ContextDependencyUnavailable(Exception):
    """A required saved record or permission verifier is unavailable."""


class SavedContextSources(Protocol):
    """Load the original state, map and context from storage.

    The service checks that returned records match the requested IDs and hashes.
    The app supplies the storage and checks who can read it.
    """

    def load_state(self, binding: StateBinding) -> object | None: ...

    def load_map(self, reference: MapReference) -> object | None: ...

    def load_context(self, reference: DtContextArtifactRef) -> object | None: ...


class ContextPolicyProvider(Protocol):
    """Check access using the permissions service selected by the app."""

    def authorize(self, query: ContextQuery) -> object | None: ...

    def resolve_recorded_permission(
        self, identity: PermissionIdentity, query: ContextQuery
    ) -> object | None:
        """Check the decision that was recorded for this query."""
        ...
