"""Choose a hash for bytes that have already been checked or written."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from hashlib import file_digest, sha256, sha512
from typing import Final, Protocol

from incident_platform.common.json_bytes import JsonWriter, write_stable_json


class HashAlgorithm(StrEnum):
    SHA256 = "sha256"
    SHA512 = "sha512"


class HashFile(Protocol):
    def readinto(self, buffer: bytearray, /) -> int: ...
    def readable(self) -> bool: ...


class HashResult(Protocol):
    def digest(self) -> bytes: ...
    def hexdigest(self) -> str: ...


_HASH_BUILDERS: Final[dict[HashAlgorithm, Callable[[bytes], HashResult]]] = {
    HashAlgorithm.SHA256: sha256,
    HashAlgorithm.SHA512: sha512,
}


@dataclass(frozen=True, slots=True)
class ContentHasher:
    algorithm: HashAlgorithm

    def start(self, data: bytes) -> HashResult:
        return _HASH_BUILDERS[self.algorithm](data)

    def hash_bytes(self, data: bytes) -> str:
        return self.start(data).hexdigest()

    def hash_file(self, stream: HashFile) -> str:
        return file_digest(stream, self.algorithm.value).hexdigest()


def choose_content_hasher(algorithm: str) -> ContentHasher:
    return ContentHasher(HashAlgorithm(algorithm))


# The current storage format fixes this choice. Changing it also needs a data change.
saved_content_hasher: Final = choose_content_hasher(HashAlgorithm.SHA256)
hash_bytes: Final = saved_content_hasher.hash_bytes
hash_file: Final = saved_content_hasher.hash_file


def hash_json(data: object, *, encode: JsonWriter = write_stable_json) -> str:
    return hash_bytes(encode(data))
