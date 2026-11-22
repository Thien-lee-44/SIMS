import pytest

from incident_platform.contracts.envelope import EnvelopeError, EnvelopeErrorCode, check_envelope

SUPPORTED = frozenset({"1.0.0"})


def test_accepts_exact_supported_pair() -> None:
    artifact = {"schema_id": "scenario_definition", "schema_version": "1.0.0"}
    assert check_envelope(artifact, "scenario_definition", SUPPORTED) == "1.0.0"


@pytest.mark.parametrize(
    ("artifact", "code"),
    [
        ({"schema_id": "scenario_definition"}, EnvelopeErrorCode.MISSING_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": 1},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": "1.0"},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": "01.0.0"},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": "1.0.0-rc.1"},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": " 1.0.0"},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": "1.0.0\n"},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": None},
         EnvelopeErrorCode.INVALID_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition ", "schema_version": "1.0.0"},
         EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ({"schema_version": "1.0.0"}, EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ({"schema_id": "Scenario_Definition", "schema_version": "1.0.0"},
         EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ({"schema_id": "evidence_record", "schema_version": "1.0.0"},
         EnvelopeErrorCode.UNKNOWN_SCHEMA_ID),
        ({"schema_id": "scenario_definition", "schema_version": "1.1.0"},
         EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION),
        ({"schema_id": "scenario_definition", "schema_version": "2.0.0"},
         EnvelopeErrorCode.UNSUPPORTED_SCHEMA_VERSION),
    ],
)
def test_rejects_with_structured_code(artifact: dict[str, object], code: EnvelopeErrorCode) -> None:
    with pytest.raises(EnvelopeError) as caught:
        check_envelope(artifact, "scenario_definition", SUPPORTED)
    assert caught.value.code is code


def test_unsupported_version_reports_received_and_supported() -> None:
    with pytest.raises(EnvelopeError) as caught:
        check_envelope(
            {"schema_id": "scenario_definition", "schema_version": "1.1.0"},
            "scenario_definition",
            SUPPORTED,
        )
    assert caught.value.to_dict() == {
        "code": "UNSUPPORTED_SCHEMA_VERSION",
        "schema_id": "scenario_definition",
        "received_schema_version": "1.1.0",
        "supported_schema_versions": ["1.0.0"],
    }


def test_malformed_version_is_not_fabricated() -> None:
    with pytest.raises(EnvelopeError) as caught:
        check_envelope(
            {"schema_id": "scenario_definition", "schema_version": "1.0"},
            "scenario_definition",
            SUPPORTED,
        )
    assert caught.value.to_dict() == {
        "code": "INVALID_SCHEMA_VERSION",
        "schema_id": "scenario_definition",
    }
