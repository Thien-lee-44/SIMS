"""Lazy, selected local credentials; never an experimental-factor override."""

import os
import stat
from collections.abc import Callable
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Literal

from dotenv.parser import parse_stream
from pydantic import SecretStr

TransportKind = Literal["modal_chat", "openai_responses", "gemini_generate_content"]
MAX_LOCAL_ENV_BYTES = 64 * 1024


class MissingEnvironmentError(ValueError):
    """The selected credential has no value; never include its contents."""


class LocalEnvironmentError(ValueError):
    """Local configuration is unsafe or ambiguous; diagnostics contain no values."""


def default_provider_key(kind: TransportKind) -> str:
    return {
        "modal_chat": "MODAL_BEARER_TOKEN",
        "openai_responses": "OPENAI_API_KEY",
        "gemini_generate_content": "API_KEY",
    }[kind]


def process_value(name: str) -> SecretStr:
    value = os.environ.get(name)
    if not value:
        raise MissingEnvironmentError("selected environment value is missing")
    return SecretStr(value)


def _local_value(root: Path, name: str) -> SecretStr:
    # No discovery, example-file fallback, shell evaluation or dotenv interpolation.
    # NOFOLLOW/NONBLOCK plus fstat also reject symlinks, devices and FIFOs.
    try:
        descriptor = os.open(root / ".env", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        raise MissingEnvironmentError("selected environment value is missing") from None
    except OSError:
        raise LocalEnvironmentError("local environment file cannot be read safely") from None
    try:
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise LocalEnvironmentError("local environment must be a regular file")
            raw = handle.read(MAX_LOCAL_ENV_BYTES + 1)
        if len(raw) > MAX_LOCAL_ENV_BYTES:
            raise LocalEnvironmentError("local environment file exceeds the size limit")
        text = raw.decode("utf-8")
    except (OSError, UnicodeError):
        raise LocalEnvironmentError("local environment file is unreadable") from None
    selected: str | None = None
    found = False
    # The shared file's bytes are scanned, but only the requested binding's value
    # is selected. No dictionary of all credentials or global environment is built.
    for binding in parse_stream(StringIO(text)):
        if binding.error:
            raise LocalEnvironmentError("local environment has invalid dotenv syntax")
        if binding.key == name:
            if found:
                raise LocalEnvironmentError("selected environment name is duplicated")
            found, selected = True, binding.value
    if not selected:
        raise MissingEnvironmentError("selected environment value is missing")
    return SecretStr(selected)


@dataclass(frozen=True)
class RuntimeEnvironment:
    root: Path
    database_name: str
    provider_name: str
    transport: TransportKind
    process_read: Callable[[str], SecretStr] = field(default=process_value, repr=False)

    def _read(self, name: str) -> SecretStr:
        try:
            return self.process_read(name)
        except MissingEnvironmentError:
            # Explicit empty process values override the file and remain errors.
            if name in os.environ:
                raise
        return _local_value(self.root, name)

    def database(self) -> SecretStr:
        return self._read(self.database_name)

    def provider(self) -> SecretStr:
        if self.transport == "openai_responses" and self.provider_name.startswith("MODAL_"):
            raise LocalEnvironmentError("Modal credential selection cannot be used by Responses")
        if self.transport == "gemini_generate_content" and self.provider_name.startswith(
            ("MODAL_", "OPENAI_")
        ):
            raise LocalEnvironmentError("another provider credential cannot be used by Gemini")
        return self._read(self.provider_name)
