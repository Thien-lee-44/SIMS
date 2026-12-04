"""Read-only Evidence JSON payloads and their document-level depth budget."""

from incident_platform.contracts.json_values import ReadOnlyJsonObject

# evidence_submission root -> evidence_record -> payload/quality.
EVIDENCE_OBJECT_DOCUMENT_DEPTH = 3


__all__ = ["EVIDENCE_OBJECT_DOCUMENT_DEPTH", "ReadOnlyJsonObject"]
