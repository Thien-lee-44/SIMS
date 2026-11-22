"""Runtime contract diagnostics never pass provider or artifact details to stdout."""

import json
from argparse import Namespace
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from incident_platform.contracts.strict_json import InvalidJsonError
from incident_platform.experiments import dev30_cli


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
def test_cli_runtime_contract_diagnostics_are_typed_and_redacted(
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
        arguments.diagnostic_stage = "campaign_execution"
        if category == "artifact":
            raise InvalidJsonError("DUPLICATE_JSON_KEY", "provider-secret-text")
        raise invalid.value

    monkeypatch.setattr(dev30_cli, "prepare", prepare)
    monkeypatch.setattr(dev30_cli, "operate_final_only", run)
    assert dev30_cli.main(["run", "--work", str(tmp_path), "--final-only", "--dev10"]) == 2
    captured = capsys.readouterr()
    diagnostic = json.loads(captured.out)
    assert diagnostic["code"] == expected_code
    assert diagnostic["stage"] == ("setup" if category == "setup" else "campaign_execution")
    assert "provider-secret-text" not in captured.out + captured.err
    assert "private-map-key" not in captured.out + captured.err
    if expected_type is None:
        assert "runtime_rejection" not in diagnostic
    else:
        assert diagnostic["error_type"] == expected_type
        assert diagnostic["runtime_rejection"] == {"reason": reason, "path": path}
