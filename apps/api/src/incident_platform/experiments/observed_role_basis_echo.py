"""Versioned, prompt-only exact State binding for B4 retrieval role replies."""

import re

from pydantic import JsonValue

from incident_platform.state.binding import StateBinding

B4_ROLE_BASIS_ECHO_VERSION = "b4-retrieval-role-basis-echo-r1"
B4_ROLE_BASIS_ECHO_SUFFIX = "-be"
_ECHO_SUITE = re.compile(r"^dev30-b4-diagnostic-plan-r1-(?:[0-9a-f]{24}|[0-9a-f]{21}-ds|[0-9a-f]{21}-c1|[0-9a-f]{18}-ds-c1)-be(?:-|$)")


def b4_role_basis_echo(config: str, suite: str, role: str, state: StateBinding) -> dict[str, JsonValue] | None:
    if config != "B4" or not _ECHO_SUITE.match(suite) or role != "sop_context_retrieval":
        return None
    return {
        "version": B4_ROLE_BASIS_ECHO_VERSION,
        "exact_basis": state.model_dump(mode="json"),
        "instruction": (
            "When returning role_response, copy this exact_basis object verbatim into role_response.basis. "
            "Use this current request only, not bindings in earlier replies, source-tool results or prior state. "
            "Do not include this wrapper in your reply. This does not change tool-call syntax."
        ),
    }
