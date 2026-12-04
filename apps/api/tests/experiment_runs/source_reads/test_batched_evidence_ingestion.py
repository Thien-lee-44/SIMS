from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from incident_platform.persistence import state_store as store


@pytest.mark.asyncio
async def test_batched_saved_evidence_has_one_read_and_keeps_shape(monkeypatch):
    queries = []
    rows = [
        {"run_id": "run1", "evidence_id": "evidence2", "decoded": b"two"},
        {"run_id": "run1", "evidence_id": "evidence1", "decoded": b"one"},
    ]

    async def execute(query):
        queries.append(query)
        return SimpleNamespace(mappings=lambda: SimpleNamespace(all=lambda: rows))

    @asynccontextmanager
    async def read(_engine):
        yield SimpleNamespace(execute=execute)

    monkeypatch.setattr(store, "read_transaction", read)
    monkeypatch.setattr(store, "evidence_from_row", lambda row: row["decoded"])
    test_store = SimpleNamespace(engine=object())
    wanted = ("evidence1", "missing", "evidence2", "evidence1")
    assert await store.PostgresStore.evidence_many(test_store, "run1", wanted) == (b"one", None, b"two", b"one")
    assert len(queries) == 1
    params = queries[0].compile().params
    assert params["run_id_1"] == "run1"
    assert params["evidence_id_1"] == ["evidence1", "missing", "evidence2"]
    assert await store.PostgresStore.evidence_many(test_store, "run1", ()) == ()
    assert len(queries) == 1
    rows.append(rows[0])
    with pytest.raises(ValueError, match="identity mismatch"):
        await store.PostgresStore.evidence_many(test_store, "run1", wanted)
    rows.pop()
    rows[0]["run_id"] = "other"
    with pytest.raises(ValueError, match="identity mismatch"):
        await store.PostgresStore.evidence_many(test_store, "run1", wanted)
