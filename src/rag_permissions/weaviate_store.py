"""Weaviate backend with retrieval-time ACL enforcement.

Same contract as PgVectorStore: the ACL check lives in the query filter,
so forbidden objects never leave Weaviate. An object with an empty ACL
matches no principal and is never returned (fail closed), the Weaviate
analog of `WHERE acl && %s` in the pgvector backend.

Weaviate holds the vectors (bring-your-own via the insecure demo
embedder, so this runs with no embedding model or API key); the
permission logic is identical either way, which is the point.
"""
from __future__ import annotations

import os
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    # typing.Self is 3.11+; import only for type checkers since
    # `from __future__ import annotations` keeps annotations lazy at runtime.
    from typing import Self

from .acl import Document, User, permission_filter
from .store import Embedder, insecure_demo_embed

COLLECTION_NAME = "RagDoc"


class WeaviateStore:
    """Weaviate backend. The ACL check is a `contains_any` filter on the
    `acl` property, applied before vector ranking, so forbidden objects
    are excluded by the database, never by Python."""

    def __init__(self, client, embed: Embedder) -> None:
        # No weaviate import here on purpose: the client is duck-typed, so
        # the base package stays dependency-free and the contract test can
        # run with a fake collection.
        self._client = client
        self._embed = embed
        self._collection = client.collections.get(COLLECTION_NAME)

    @classmethod
    def connect(
        cls, url: str | None = None, api_key: str | None = None, embed: Embedder | None = None
    ) -> WeaviateStore:
        """Connect and ensure the schema exists. Constructors do no I/O."""
        import weaviate
        from weaviate.auth import Auth

        url = url or os.environ.get("WEAVIATE_URL")
        if not url:
            raise ValueError(
                "WeaviateStore needs a URL: pass url=... or set WEAVIATE_URL"
            )
        parsed = urlsplit(url)
        http_secure = parsed.scheme == "https"
        host = parsed.hostname or "localhost"
        http_port = parsed.port or (443 if http_secure else 80)
        grpc_port = int(os.environ.get("WEAVIATE_GRPC_PORT", "50051"))
        api_key = api_key or os.environ.get("WEAVIATE_API_KEY")
        client = weaviate.connect_to_custom(
            http_host=host,
            http_port=http_port,
            http_secure=http_secure,
            grpc_host=host,
            grpc_port=grpc_port,
            grpc_secure=http_secure,
            auth_credentials=Auth.api_key(api_key) if api_key else None,
        )
        store = cls(client, embed or insecure_demo_embed)
        store.init_schema()
        return store

    def init_schema(self) -> None:
        from weaviate.classes.config import Configure, DataType, Property, Tokenization

        if self._client.collections.exists(COLLECTION_NAME):
            return
        self._client.collections.create(
            name=COLLECTION_NAME,
            description=(
                "Permission-aware RAG demo corpus. Every object carries its "
                "ACL in the acl property; retrieval filters on it before ranking."
            ),
            properties=[
                Property(
                    name="doc_id",
                    data_type=DataType.TEXT,
                    tokenization=Tokenization.FIELD,
                ),
                Property(name="text", data_type=DataType.TEXT),
                # FIELD tokenization keeps each principal ("team-payments")
                # as one token so contains_any matches principals exactly.
                Property(
                    name="acl",
                    data_type=DataType.TEXT_ARRAY,
                    tokenization=Tokenization.FIELD,
                    index_filterable=True,
                ),
            ],
            # Bring-your-own vectors: the demo embeds with a hash-based
            # pseudo-embedder so no embedding module or API key is needed.
            vector_config=Configure.Vectors.self_provided(),
        )

    def add(self, doc: Document) -> None:
        from weaviate.util import generate_uuid5

        embedding = doc.embedding if doc.embedding is not None else self._embed(doc.text)
        object_id = generate_uuid5(doc.id)
        properties = {"doc_id": doc.id, "text": doc.text, "acl": sorted(doc.acl)}
        data = self._collection.data
        if data.exists(object_id):
            data.replace(uuid=object_id, properties=properties, vector=embedding)
        else:
            data.insert(uuid=object_id, properties=properties, vector=embedding)

    def search(self, user: User, query: str, top_k: int = 5) -> list[Document]:
        from weaviate.classes.query import Filter

        principals = [user.id, *sorted(user.groups)]
        response = self._collection.query.near_vector(
            near_vector=self._embed(query),
            # The permission check. Forbidden objects are excluded here,
            # before ranking; they never leave Weaviate.
            filters=Filter.by_property("acl").contains_any(principals),
            limit=top_k,
            return_properties=["doc_id", "text", "acl"],
        )
        docs = [
            Document(
                id=obj.properties["doc_id"],
                text=obj.properties["text"],
                acl=set(obj.properties.get("acl") or []),
            )
            for obj in response.objects
        ]
        # Defense in depth: the filter already enforced the ACL, but the
        # Python-side check is cheap and keeps all backends honest.
        return permission_filter(user, docs)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
