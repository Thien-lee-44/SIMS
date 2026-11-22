import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from incident_platform.output.observed_verifier import _verifier_schema_validation, observe_verifier_reference_scope


def test_verifier_schema_reports_phase_and_only_fixed_field_names(caplog):
    class Result(BaseModel):
        model_config = ConfigDict(extra="forbid")
        judgments: list[dict[str, int]]

    bad = {"judgments": [{"private-key": "private-value"}]}
    with pytest.raises(ValidationError), _verifier_schema_validation("response-structure"):
        Result.model_validate(bad)
    assert not caplog.text
    with observe_verifier_reference_scope(), pytest.raises(ValidationError):
        with _verifier_schema_validation("response-structure"):
            Result.model_validate(bad)
    assert "stage=response-structure" in caplog.text
    assert "path=judgments.<index>.<field>" in caplog.text
    assert "private-key" not in caplog.text and "private-value" not in caplog.text
