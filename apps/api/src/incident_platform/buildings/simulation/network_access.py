"""Check operator access addresses and simulator endpoints."""

import os
import stat
from ipaddress import ip_address
from pathlib import Path
from socket import SOCK_STREAM, getaddrinfo
from urllib.parse import urlsplit


def operator_clients(address: str | None) -> frozenset[str]:
    clients = {"127.0.0.1", "::1"}
    if address:
        value = ip_address(address)
        if not value.is_private or value.is_unspecified or value.is_multicast:
            raise ValueError("The operator ingress must be an explicit private address.")
        clients.add(str(value))
    return frozenset(clients)


def checked_simulator_url(value: str, trusted_host: str | None = None) -> str:
    url = urlsplit(value)
    if (url.scheme != "http" or url.username is not None or url.password is not None
            or not url.hostname or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("Use a credential-free HTTP address for the local simulator.")
    try:
        address = ip_address(url.hostname)
    except ValueError:
        address = None
    if address is not None and address.is_loopback:
        return value.rstrip("/")
    if not trusted_host or url.hostname != trusted_host:
        raise ValueError("Register the exact private simulator host.")
    resolved = getaddrinfo(trusted_host, url.port or 80, type=SOCK_STREAM)
    if not resolved or any(not ip_address(item[4][0]).is_private for item in resolved):
        raise ValueError("The simulator host must resolve only to private addresses.")
    return value.rstrip("/")


def existing_access_key(path: Path) -> str:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_mode & 0o077 or not 16 <= info.st_size <= 256):
            raise ValueError("Use the existing private operator key file.")
        value = stream.read(257).decode("ascii").strip()
    if len(value) < 16 or any(character.isspace() for character in value):
        raise ValueError("The operator key file has an invalid format.")
    return value
