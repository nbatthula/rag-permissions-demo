"""Integration tests against a real Weaviate.

Skipped unless WEAVIATE_URL is set. CI runs these against a Weaviate
service container; locally, start one with:

    docker compose up -d
    WEAVIATE_URL=http://localhost:8080 python -m pytest tests/ -q
"""
import os

import pytest

from rag_permissions.acl import Document, User, can_access
from rag_permissions.weaviate_store import COLLECTION_NAME, WeaviateStore

pytestmark = pytest.mark.integration


@pytest.fixture()
def store():
    url = os.environ.get("WEAVIATE_URL")
    if not url:
        pytest.skip("WEAVIATE_URL not set")
    s = WeaviateStore.connect(url)
    if s._client.collections.exists(COLLECTION_NAME):
        s._client.collections.delete(COLLECTION_NAME)
    s.init_schema()
    yield s
    s.close()


def _seed(store: WeaviateStore) -> None:
    store.add(Document(id="d1", text="payments roadmap", acl={"alice", "team-payments"}))
    store.add(Document(id="d2", text="search roadmap", acl={"bob", "team-search"}))
    store.add(Document(id="d3", text="holiday schedule", acl={"team-payments", "team-search"}))
    store.add(Document(id="d4", text="layoff notes", acl={"carol"}))
    store.add(Document(id="d5", text="orphan", acl=set()))


def test_weaviate_never_leaks_across_users(store: WeaviateStore) -> None:
    _seed(store)
    users = [
        User(id="alice", groups={"team-payments"}),
        User(id="bob", groups={"team-search"}),
        User(id="carol", groups={"exec"}),
        User(id="mallory", groups=set()),
    ]
    for user in users:
        for hit in store.search(user, "roadmap layoff", top_k=10):
            assert can_access(user, hit), f"LEAK: {user.id} retrieved {hit.id}"


def test_weaviate_user_sees_own_slice(store: WeaviateStore) -> None:
    _seed(store)
    alice = User(id="alice", groups={"team-payments"})
    visible = {d.id for d in store.search(alice, "roadmap", top_k=10)}
    assert visible <= {"d1", "d3"}
    assert "d4" not in visible and "d5" not in visible


def test_weaviate_empty_acl_reaches_nobody(store: WeaviateStore) -> None:
    _seed(store)
    carol = User(id="carol", groups={"exec"})
    visible = {d.id for d in store.search(carol, "orphan", top_k=10)}
    assert "d5" not in visible
