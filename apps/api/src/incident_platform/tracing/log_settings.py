"""Read log settings used by the app and database writer."""

import logging
from types import MappingProxyType
from typing import Final

from incident_platform.common.environment import read_environment

LOG_SCOPE_ENV: Final = "SIMS_LOG_SCOPE"
LOG_DATABASE_URL_ENV: Final = "SIMS_LOG_DATABASE_URL"
LOG_LEVELS: Final = MappingProxyType({
    "DEBUG": logging.DEBUG, "INFO": logging.INFO,
    "WARNING": logging.WARNING, "ERROR": logging.ERROR,
})


def read_log_level() -> int:
    level = read_environment("SIMS_LOG_LEVEL", "INFO").upper()
    if level not in LOG_LEVELS:
        raise ValueError("Choose DEBUG, INFO, WARNING or ERROR for the log level.")
    return LOG_LEVELS[level]


def read_log_schema() -> str:
    """Read the schema used by the log reader and writer."""
    return read_environment("SIMS_LOG_SCHEMA", "public")


def read_log_target() -> tuple[str, str]:
    """Read the database URL and scope used for writing run logs."""
    return read_environment(LOG_DATABASE_URL_ENV, ""), read_environment(LOG_SCOPE_ENV, "")
