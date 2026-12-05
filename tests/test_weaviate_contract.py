"""Contract test: the ACL check must live in the Weaviate query, not in Python.

This runs with no Weaviate. It pins the security contract of WeaviateStore:
forbidden objects are excluded by the contains_any filter on the acl
property, so they never leave the database. If someone refactors search()
and the ACL check slips out of the query, this test fails.

Mirrors tests/test_sql_contract.py for the pgvector backend.
"""
from __future__ import annotations

from typing import ClassVar

from rag_permissions.acl import User
from rag_permissions.weaviate_store import WeaviateStore


class FakeQuery:
    """Records near_vector calls instead of running them."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def near_vector(self, **kwargs):
        self.calls.append(kwargs)
        return FakeResponse()


class FakeObject:
    def __init__(self, doc_id: str, text: str, acl: list[str]) -> None:
        self.properties = {"doc_id": doc_id, "text": text, "acl": acl}


class FakeResponse:
    # One allowed doc, one forbidden doc, one empty-ACL doc: the fake
    # "database" deliberately returns all three so the test proves the
    # filter was sent, not that Python filtered them.
    objects: ClassVar[list[FakeObject]] = [
        FakeObject("d1", "payments roadmap", ["alice", "team-payments"]),
        FakeObject("d2", "layoff notes", ["mallory"]),
        FakeObject("d5", "orphan", []),
    ]


class FakeCollection:
    def __init__(self) -> None:
        self.query = FakeQuery()


class FakeCollections:
    def __init__(self) -> None:
        self._collection = FakeCollection()

    def get(self, name: str) -> FakeCollection:
        assert name == "RagDoc"
        return self._collection


class FakeClient:
    def __init__(self) -> None:
        self.collections = FakeCollections()


def _store_with_fake_client() -> tuple[WeaviateStore, FakeQuery]:
    store = WeaviateStore.__new__(WeaviateStore)
    store._client = FakeClient()
    store._embed = lambda text: [0.0]  # never actually scored here
    store._collection = store._client.collections.get("RagDoc")
    return store, store._collection.query


def test_acl_check_is_a_weaviate_filter_not_python() -> None:
    store, fake_query = _store_with_fake_client()
    alice = User(id="alice", groups=frozenset({"team-payments"}))

    hits = store.search(alice, "roadmap", top_k=5)

    # The filter went to Weaviate: on the acl property, contains_any,
    # with exactly the user's principals.
    assert len(fake_query.calls) == 1
    filt = fake_query.calls[0]["filters"]
    assert str(filt.target) == "acl"
    assert "CONTAINS_ANY" in str(filt.operator)
    assert list(filt.value) == ["alice", "team-payments"]

    # Defense in depth still holds in Python: only the allowed doc survived.
    assert [d.id for d in hits] == ["d1"]


def test_empty_acl_object_never_matches() -> None:
    store, fake_query = _store_with_fake_client()
    mallory = User(id="mallory", groups=frozenset())

    hits = store.search(mallory, "orphan", top_k=5)

    filt = fake_query.calls[0]["filters"]
    assert list(filt.value) == ["mallory"]  # principal list is never empty
    # The empty-ACL object reaches nobody, even when the "database"
    # hands it to Python. (mallory legitimately sees d2: it is in her ACL.)
    assert "d5" not in [d.id for d in hits]
