"""Keep native rejection details without copying response bodies into errors."""

from __future__ import annotations

from typing import Any

from incident_platform.contracts.errors import ArtifactRejectedError, violations_from_pydantic
from incident_platform.output.source_output_checks import ObservedVerifierValueError
from pydantic import ValidationError

# Errors contain nested native code/location/message records and nullable context.
Document = dict[str, Any]


def native_violations(error: Exception) -> list[Document]:
    if isinstance(error, ArtifactRejectedError):
        values = error.to_dict().get("violations", [])
        return [{"code": str(item["code"]), "loc": list(item["loc"]), "message": str(item["message"])}
                for item in values]
    if isinstance(error, ValidationError):
        return [item.to_dict() for item in violations_from_pydantic(error)]
    if isinstance(error, ObservedVerifierValueError):
        return [{"code": error.reason, "loc": [],
                 "message": "The native verifier rejected its response or invocation contract."}]
    code = getattr(error, "code", None)
    if isinstance(code, str):
        return [{"code": code, "loc": [], "message": "The workflow could not complete this stage."}]
    # Arbitrary exception messages may echo a provider body or input. Native
    # structured errors above retain their checked messages and field paths.
    return [{"code": type(error).__name__, "loc": [],
             "message": "The stage raised an unstructured error; inspect its saved call record."}]


def runtime_error(error: Exception, context: Document) -> Document:
    return {"stage": context.get("stage"), "role_id": context.get("role_id"),
            "call_id": context.get("call_id"), "proposal_index": context.get("proposal_index"),
            "exception_type": type(error).__name__, "violations": native_violations(error)}
