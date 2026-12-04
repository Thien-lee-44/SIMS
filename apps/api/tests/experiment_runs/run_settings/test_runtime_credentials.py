"""Check that the runner reads the credentials for its selected model."""

import os
from io import StringIO
from pathlib import Path

import pytest
from dotenv.parser import parse_stream
from pydantic import SecretStr
from sqlalchemy.engine import make_url

from incident_platform.common.environment import (
    MAX_ENV_FILE_BYTES,
    EnvironmentSettingsError,
    MissingEnvironmentError,
    read_environment,
)
from incident_platform.experiments.inputs.runtime_keys import (
    RuntimeEnvironment,
    default_provider_key,
)


def selected(root: Path, key: str = "TEST_KEY") -> RuntimeEnvironment:
    return RuntimeEnvironment(root, "TEST_DB", key, "openai_responses")


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "TEST_DB",
        "TEST_KEY",
        "MODEL_API_TEST_KEY",
        "CUSTOM_KEY",
        "MODAL_BEARER_TOKEN",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_process_precedence_never_opens_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TEST_DB", "process-db")
    monkeypatch.setenv("TEST_KEY", "process-key")
    monkeypatch.setattr(
        os, "open", lambda *args: pytest.fail("process values must not open dotenv")
    )
    assert selected(tmp_path).database().get_secret_value() == "process-db"
    assert selected(tmp_path).provider().get_secret_value() == "process-key"


def test_read_uses_the_given_source_and_defaults_only_for_missing_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TEST_KEY", "process-key")
    assert read_environment("TEST_KEY", source={}) is None
    assert read_environment("TEST_KEY", "default-key", source={}) == "default-key"
    assert read_environment("TEST_KEY", "default-key", source={"TEST_KEY": ""}) == ""
    assert read_environment("TEST_KEY") == "process-key"


def test_empty_process_value_does_not_fall_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / ".env").write_text("TEST_KEY=file-key\n")
    monkeypatch.setenv("TEST_KEY", "")
    monkeypatch.setattr(
        os, "open", lambda *args: pytest.fail("empty override must not read dotenv")
    )
    with pytest.raises(MissingEnvironmentError):
        selected(tmp_path).provider()


@pytest.mark.parametrize("name", ["TEST_KEY", "CUSTOM_KEY", "MODEL_API_TEST_KEY"])
def test_resolver_reads_only_the_configured_key(tmp_path: Path, name: str) -> None:
    (tmp_path / ".env").write_text(
        f'{name}="selected-sentinel"\nMODAL_BEARER_TOKEN=wrong-provider\nOPENAI_API_KEY=not-selected\n'
    )
    value = selected(tmp_path, name).provider()
    assert value.get_secret_value() == "selected-sentinel"
    assert "selected-sentinel" not in repr(value)
    assert name not in os.environ


def test_missing_key_does_not_use_another_key(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "MODAL_BEARER_TOKEN=not-for-responses\nOPENAI_API_KEY=not-selected\n"
    )
    with pytest.raises(MissingEnvironmentError):
        selected(tmp_path, "MODEL_API_TEST_KEY").provider()
    assert default_provider_key("modal_chat") == "MODAL_BEARER_TOKEN"
    assert default_provider_key("openai_responses") == "OPENAI_API_KEY"


def test_modal_name_rejected_by_responses_before_lookup(tmp_path: Path) -> None:
    def forbidden(name: str) -> SecretStr:
        pytest.fail("wrong provider must not read credential")

    resolver = RuntimeEnvironment(
        tmp_path, "TEST_DB", "MODAL_BEARER_TOKEN", "openai_responses", forbidden
    )
    with pytest.raises(EnvironmentSettingsError):
        resolver.provider()


def test_modal_selects_only_its_declared_key(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("MODAL_BEARER_TOKEN=modal-sentinel\nOPENAI_API_KEY=wrong\n")
    resolver = RuntimeEnvironment(tmp_path, "TEST_DB", "MODAL_BEARER_TOKEN", "modal_chat")
    assert resolver.provider().get_secret_value() == "modal-sentinel"


def test_quotes_crlf_export_and_literal_no_interpolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-expand")
    marker = tmp_path / "never-created"
    value = "${UNRELATED_SECRET} $(touch " + str(marker) + ") # literal"
    (tmp_path / ".env").write_bytes(
        ('export TEST_KEY="' + value + '" # comment\r\nTEST_DB=database # comment\r\n').encode()
    )
    assert selected(tmp_path).provider().get_secret_value() == value
    assert selected(tmp_path).database().get_secret_value() == "database"
    assert not marker.exists()


@pytest.mark.parametrize(
    "contents", ["TEST_KEY\n", "TEST_KEY=\n", "TEST_KEY=''\n", "UNRELATED=value\n"]
)
def test_missing_and_empty_file_values_are_errors(tmp_path: Path, contents: str) -> None:
    (tmp_path / ".env").write_text(contents)
    with pytest.raises(MissingEnvironmentError):
        selected(tmp_path).provider()


@pytest.mark.parametrize(
    "contents", ["TEST_KEY=one\nTEST_KEY=secret-sentinel\n", "TEST_KEY='secret-sentinel\n"]
)
def test_ambiguous_or_malformed_values_never_leak(
    tmp_path: Path,
    contents: str,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    (tmp_path / ".env").write_text(contents)
    with pytest.raises(EnvironmentSettingsError) as caught:
        selected(tmp_path).provider()
    assert "secret-sentinel" not in str(caught.value)
    output = capsys.readouterr()
    assert not (output.out or output.err or caplog.text)


def test_environment_example_loads_database_and_leaves_keys_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    example = Path(__file__).resolve().parents[5] / ".env.example"
    contents = example.read_text(encoding="utf-8")
    entries = list(parse_stream(StringIO(contents)))
    assert all(not entry.error for entry in entries)
    values = {entry.key: entry.value for entry in entries if entry.key}
    assert len(values) == sum(entry.key is not None for entry in entries)
    assert all(value is not None and "<" not in value and ">" not in value
               for value in values.values())
    (tmp_path / ".env").write_text(contents, encoding="utf-8")
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    for kind in ("openai_responses", "gemini_generate_content", "modal_chat"):
        runtime = RuntimeEnvironment(tmp_path, "DATABASE_URL", default_provider_key(kind), kind)
        url = make_url(runtime.database().get_secret_value())
        assert (url.drivername, url.host, url.port, url.database) == (
            "postgresql+asyncpg", "127.0.0.1", 5432, "incident",
        )
        with pytest.raises(MissingEnvironmentError):
            runtime.provider()


def test_database_does_not_select_provider_or_mutate_environment(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text(
        "TEST_DB=database\nTEST_KEY=provider-sentinel\nTEST_KEY=ignored-duplicate\nMODAL_ENDPOINT_URL=https://ignored.invalid\nMODAL_MODEL_ID=ignored\n"
    )
    before = dict(os.environ)
    assert selected(tmp_path).database().get_secret_value() == "database"
    assert dict(os.environ) == before


def test_no_example_or_parent_discovery(tmp_path: Path) -> None:
    (tmp_path / ".env.example").write_text("TEST_KEY=not-a-secret-source\n")
    child = tmp_path / "child"
    child.mkdir()
    (tmp_path / ".env").write_text("TEST_KEY=not-a-parent-fallback\n")
    with pytest.raises(MissingEnvironmentError):
        selected(child).provider()
    (tmp_path / ".env").unlink()
    with pytest.raises(MissingEnvironmentError):
        selected(tmp_path).provider()


@pytest.mark.parametrize("kind", ["symlink", "fifo", "oversize", "invalid-utf8"])
def test_read_checks_file_type_encoding_and_size(tmp_path: Path, kind: str) -> None:
    path = tmp_path / ".env"
    if kind == "symlink":
        target = tmp_path / ".env.example"
        target.write_text("TEST_KEY=never-read\n")
        path.symlink_to(target)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "oversize":
        path.write_bytes(b"#" * (MAX_ENV_FILE_BYTES + 1))
    else:
        path.write_bytes(b"\xff")
    with pytest.raises(EnvironmentSettingsError):
        selected(tmp_path).provider()
