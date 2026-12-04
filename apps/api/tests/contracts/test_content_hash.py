"""Check the bytes and hash used by the saved data format."""

from hashlib import sha256, sha512
from io import BytesIO

import pytest

from incident_platform.common.content_hash import (
    HashAlgorithm,
    choose_content_hasher,
    hash_bytes,
    hash_file,
    hash_json,
)
from incident_platform.common.json_bytes import JsonFormat, choose_json_writer, write_stable_json
from incident_platform.persistence.errors import STORAGE_INTEGRITY_MISMATCH, PersistenceError
from incident_platform.persistence.records import checked_bytes


def test_choose_json_writer_keeps_the_saved_format() -> None:
    data = {"paths": ["left", "right"], "reading": -0.0, "name": "café"}
    expected = '{"name":"café","paths":["left","right"],"reading":0}'.encode()
    assert choose_json_writer(JsonFormat.RFC8785)(data) == write_stable_json(data) == expected
    assert hash_json(data) == sha256(expected).hexdigest()
    with pytest.raises(ValueError):
        choose_json_writer("text")


def test_hash_choices_write_expected_lengths_and_detect_changes() -> None:
    data = b"temperature=21\n"
    changed = b"temperature=22\n"
    alternate = choose_content_hasher(HashAlgorithm.SHA512)

    saved_hash = hash_bytes(data)
    other_hash = alternate.hash_bytes(data)
    assert saved_hash == hash_file(BytesIO(data)) == sha256(data).hexdigest()
    assert other_hash == alternate.hash_file(BytesIO(data)) == sha512(data).hexdigest()
    assert (len(saved_hash), len(other_hash)) == (64, 128)
    assert checked_bytes(data, saved_hash) == data
    assert alternate.hash_bytes(changed) != other_hash
    for raw, digest in ((data, other_hash), (changed, saved_hash)):
        with pytest.raises(PersistenceError) as rejected:
            checked_bytes(raw, digest)
        assert rejected.value.code == STORAGE_INTEGRITY_MISMATCH

    with pytest.raises(ValueError):
        choose_content_hasher("md5")
