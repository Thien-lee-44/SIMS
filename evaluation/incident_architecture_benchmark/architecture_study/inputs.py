"""Read the source events available at each review stage."""

from __future__ import annotations

from .json_io import loads

type Data = dict[str, object]

STAGE_COUNT = 3
SOURCE_FIELDS = frozenset(
    {"input_id", "cutoff_ms", "events", "scope", "context", "procedure", "task"}
)


def whole_number(value: object) -> int:
    if type(value) is not int:
        raise ValueError("Expected a whole number")
    return value


def check_source_fields(document: Data) -> None:
    if document.keys() != SOURCE_FIELDS:
        raise ValueError("Source fields differ from the permitted provider input")
    for name in ("input_id", "task"):
        if not isinstance(document[name], str) or not document[name]:
            raise ValueError(f"Source field {name} needs text")
    if not isinstance(document["context"], dict):
        raise TypeError("Source context must be an object")
    for name in ("scope", "procedure", "events"):
        if not isinstance(document[name], list):
            raise TypeError(f"Source field {name} must be a list")
    whole_number(document["cutoff_ms"])


def read_source(data: bytes) -> Data:
    value = loads(data.decode("utf-8"))
    if not isinstance(value, dict):
        raise TypeError("Source document must be an object")
    document: Data = dict(value)
    # Check every event before the first provider request, including late arrivals.
    stage_input(document, STAGE_COUNT)
    return document


def stage_input(document: Data, stage: int) -> Data:
    """Keep the source context and only the events already received."""
    if type(stage) is not int or not 1 <= stage <= STAGE_COUNT:
        raise ValueError("Invalid review stage")
    check_source_fields(document)
    cutoff = whole_number(document["cutoff_ms"]) * stage // STAGE_COUNT
    events = document["events"]
    if not isinstance(events, list):
        raise TypeError("Expected an ordered event list")

    available = []
    for event in events:
        if not isinstance(event, dict) or any(type(key) is not str for key in event):
            raise ValueError("Expected an event with text keys")
        if whole_number(event["received_ms"]) <= cutoff:
            available.append(event)
    return {**document, "cutoff_ms": cutoff, "events": available}
