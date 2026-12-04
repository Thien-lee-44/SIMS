"""Run errors keep provider and saved data details out of the command output."""

import json
from argparse import Namespace
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from incident_platform.contracts.strict_json import DUPLICATE_JSON_KEY, InvalidJsonError
from incident_platform.experiments.commands import campaign as campaign_cli


class _Payload(BaseModel):
    state: dict[str, int]


@pytest.mark.parametrize(
    ("category", "expected_code", "expected_type", "reason", "path"),
    (
        ("validation", "RUNTIME_VALIDATION_ERROR", "ValidationError", "schema_constraint",
         ["state", "<field>"]),
        ("artifact", "RUNTIME_ARTIFACT_REJECTED", "ArtifactRejectedError", "json_duplicate_key", []),
        ("setup", "PROFILE_OR_SETUP_INVALID", None, None, None),
    ),
)
def test_cli_reports_typed_errors_without_secrets(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path,
    category: str, expected_code: str, expected_type: str | None,
    reason: str | None, path: list[str] | None,
) -> None:
    with pytest.raises(ValidationError) as invalid:
        _Payload.model_validate({"state": {"private-map-key": "provider-secret-text"}})

    def prepare(_arguments: Namespace) -> object:
        if category == "setup":
            raise invalid.value
        return object()

    async def run(_setup: object, arguments: Namespace) -> dict[str, object]:
        arguments.error_stage = "campaign_execution"
        if category == "artifact":
            raise InvalidJsonError(DUPLICATE_JSON_KEY, "provider-secret-text")
        raise invalid.value

    monkeypatch.setattr(campaign_cli, "prepare", prepare)
    monkeypatch.setattr(campaign_cli, "run_campaign", run)
    assert campaign_cli.main(["run", "--work", str(tmp_path), "--standard-cases"]) == 2
    output = capsys.readouterr()
    failure = json.loads(output.out)
    assert failure["code"] == expected_code
    assert failure["stage"] == ("setup" if category == "setup" else "campaign_execution")
    assert "provider-secret-text" not in output.out + output.err
    assert "private-map-key" not in output.out + output.err
    if expected_type is None:
        assert "runtime_rejection" not in failure
    else:
        assert failure["error_type"] == expected_type
        assert failure["runtime_rejection"] == {"reason": reason, "path": path}
