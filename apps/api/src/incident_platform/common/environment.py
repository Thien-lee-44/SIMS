"""Read values from the process or from an explicitly chosen settings file."""

import os
import stat
from collections.abc import Mapping
from io import StringIO
from pathlib import Path
from typing import overload

from pydantic import SecretStr

from incident_platform.common.files import open_file_for_reading

MAX_ENV_FILE_BYTES = 64 * 1024
_MISSING_VALUE = "selected environment value is missing"


class MissingEnvironmentError(ValueError):
    """The selected value is missing or empty."""


class EnvironmentSettingsError(ValueError):
    """The settings could not be read safely."""


@overload
def read_environment(
    name: str, default: str, *, source: Mapping[str, str] | None = None,
) -> str: ...


@overload
def read_environment(
    name: str, default: None = None, *, source: Mapping[str, str] | None = None,
) -> str | None: ...


def read_environment(
    name: str, default: str | None = None, *, source: Mapping[str, str] | None = None,
) -> str | None:
    """Use the default only when the name is absent, keeping an empty value."""
    values = os.environ if source is None else source
    return values.get(name, default)


def read_process_secret(name: str) -> SecretStr:
    """Read a required process value without showing it in errors."""
    value = read_environment(name)
    if not value:
        raise MissingEnvironmentError(_MISSING_VALUE)
    return SecretStr(value)


def read_file_secret(path: Path, name: str) -> SecretStr:
    """Read one exact setting without expanding it or changing the process."""
    try:
        descriptor = open_file_for_reading(path)
    except FileNotFoundError:
        raise MissingEnvironmentError(_MISSING_VALUE) from None
    except OSError:
        raise EnvironmentSettingsError("environment file cannot be read safely") from None
    try:
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise EnvironmentSettingsError("environment must be a regular file")
            raw = handle.read(MAX_ENV_FILE_BYTES + 1)
        if len(raw) > MAX_ENV_FILE_BYTES:
            raise EnvironmentSettingsError("environment file exceeds the size limit")
        contents = raw.decode("utf-8")
    except (OSError, UnicodeError):
        raise EnvironmentSettingsError("environment file is unreadable") from None
    from dotenv.parser import parse_stream

    selected: str | None = None
    found = False
    for entry in parse_stream(StringIO(contents)):
        if entry.error:
            raise EnvironmentSettingsError("environment has invalid dotenv syntax")
        if entry.key == name:
            if found:
                raise EnvironmentSettingsError("selected environment name is duplicated")
            found, selected = True, entry.value
    if not selected:
        raise MissingEnvironmentError(_MISSING_VALUE)
    return SecretStr(selected)


def load_environment_file(path: Path) -> dict[str, str]:
    """Read an explicit dotenv file without expansion or process changes."""
    try:
        descriptor = open_file_for_reading(path)
        with os.fdopen(descriptor, "rb") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                raise EnvironmentSettingsError("environment must be a regular file")
            raw = handle.read(MAX_ENV_FILE_BYTES + 1)
        if len(raw) > MAX_ENV_FILE_BYTES:
            raise EnvironmentSettingsError("environment file exceeds the size limit")
        contents = raw.decode("utf-8")
    except (OSError, UnicodeError):
        raise EnvironmentSettingsError("environment file cannot be read safely") from None
    from dotenv.parser import parse_stream

    values: dict[str, str] = {}
    for entry in parse_stream(StringIO(contents)):
        if entry.error:
            raise EnvironmentSettingsError("environment has invalid dotenv syntax")
        if entry.key is None:
            continue
        if entry.key in values or entry.value is None:
            raise EnvironmentSettingsError("environment names need one assigned value")
        values[entry.key] = entry.value
    return values
