"""Load the credentials needed by the selected run."""

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Literal

from pydantic import SecretStr

from incident_platform.common.environment import (
    EnvironmentSettingsError,
    MissingEnvironmentError,
    read_environment,
    read_file_secret,
    read_process_secret,
)
from incident_platform.experiments.inputs.transport_settings import (
    INSTALLED_MODEL_WORKER,
    WorkerTransportKind,
)

TransportKind = Literal["modal_chat", "openai_responses", "gemini_generate_content"] | WorkerTransportKind
DATABASE_URL_ENV: Final = "DATABASE_URL"


def default_provider_key(kind: TransportKind) -> str | None:
    return {
        "modal_chat": "MODAL_BEARER_TOKEN",
        "openai_responses": "OPENAI_API_KEY",
        "gemini_generate_content": "API_KEY",
        INSTALLED_MODEL_WORKER: None,
    }[kind]


def read_run_database_url() -> str:
    """Read the required process setting for model run commands."""
    url = read_environment(DATABASE_URL_ENV)
    if not url:
        raise ValueError("an explicitly authorized PostgreSQL environment is required")
    return url


@dataclass(frozen=True)
class RuntimeEnvironment:
    root: Path
    database_name: str
    provider_name: str | None
    transport: TransportKind
    process_read: Callable[[str], SecretStr] = field(default=read_process_secret, repr=False)

    def _read(self, name: str) -> SecretStr:
        try:
            return self.process_read(name)
        except MissingEnvironmentError:
            # Explicit empty process values override the file and remain errors.
            if read_environment(name) is not None:
                raise
        return read_file_secret(self.root / ".env", name)

    def database(self) -> SecretStr:
        return self._read(self.database_name)

    def provider(self) -> SecretStr:
        if self.provider_name is None:
            raise MissingEnvironmentError("The model transport needs no provider key.")
        if self.transport == "openai_responses" and self.provider_name.startswith("MODAL_"):
            raise EnvironmentSettingsError("Modal credential selection cannot be used by Responses")
        if self.transport == "gemini_generate_content" and self.provider_name.startswith(
            ("MODAL_", "OPENAI_")
        ):
            raise EnvironmentSettingsError("another provider credential cannot be used by Gemini")
        return self._read(self.provider_name)
