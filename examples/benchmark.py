"""Pre-filter vs post-filter latency: the cost of ranking documents you will discard.

Builds a synthetic corpus where the querying user may see a small slice
(about 0.5 percent, realistic for enterprise search), then times the two
orderings with embedding-similarity ranking:

  pre-filter:   permission check -> score only allowed docs -> top-k
  post-filter:  score every doc -> top-k -> permission check (and discard)

Post-filtering is the common mistake. You pay similarity on the whole
corpus, you rank documents the user must never see (the ranking scores
leak information about them), and forbidden docs can occupy top-k slots,
so the user gets fewer allowed results back. The benchmark measures both
the latency gap and that recall loss.

Runs with zero infrastructure on the in-memory backend. The numbers are
structural (same machine, same scorer), not production absolutes: they
show the cost ratio of the two orderings, which is what the design
decision turns on.

Usage:
    python examples/benchmark.py [--docs 2000] [--queries 10] [--top-k 5]
    python examples/benchmark.py --backend pgvector   # needs DATABASE_URL
    python examples/benchmark.py --backend weaviate   # needs WEAVIATE_URL

The --backend variants time that backend's (pre-filter) search and assert
no leaks; the pre/post comparison itself always runs on the in-memory
backend so the two orderings are measured on identical footing.
"""
from __future__ import annotations

import argparse
import math
import random
import time
from statistics import mean

from rag_permissions.acl import Document, User, can_access, permission_filter
from rag_permissions.store import InMemoryStore, insecure_demo_embed


def _seed(store: InMemoryStore, n_docs: int, user: User, rng: random.Random) -> None:
    topics = ["roadmap", "budget", "hiring", "incident", "launch", "retention"]
    for i in range(n_docs):
        if i % 200 == 0:
            acl = {user.id}  # about 0.5% of the corpus is visible to the user
        else:
            acl = {f"user_{rng.randrange(1, 200)}"}
            if rng.random() < 0.3:
                acl.add(f"group_{rng.randrange(20)}")
        text = f"doc {i} about {rng.choice(topics)} planning notes"
        store.add(
            Document(
                id=f"doc-{i}",
                text=text,
                acl=acl,
                embedding=insecure_demo_embed(text),
            )
        )


def _cosine_norms(docs: list[Document]) -> dict[str, float]:
    return {
        d.id: math.sqrt(sum(x * x for x in d.embedding)) or 1.0 for d in docs
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=2000)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--backend", choices=["memory", "pgvector", "weaviate"],
                        default="memory")
    args = parser.parse_args()

    user = User(id="user_0", groups=frozenset({"group_0"}))
    rng = random.Random(args.seed)
    queries = [f"planning notes about {t}" for t in
               ["roadmap", "budget", "hiring", "incident", "launch"][: args.queries]]

    store = InMemoryStore()
    _seed(store, args.docs, user, rng)
    docs = store._docs
    norms = _cosine_norms(docs)
    visible_frac = len(permission_filter(user, docs)) / len(docs)

    def score(query: str, doc: Document) -> float:
        q = insecure_demo_embed(query)
        qn = math.sqrt(sum(x * x for x in q)) or 1.0
        return sum(a * b for a, b in zip(q, doc.embedding)) / (qn * norms[doc.id])

    pre_times: list[float] = []
    post_times: list[float] = []
    post_recall_loss = 0
    for query in queries * max(1, args.queries // len(queries)):
        # Pre-filter: enforce first, rank only what the user may see.
        t0 = time.perf_counter()
        allowed = permission_filter(user, docs)
        pre_hits = sorted(allowed, key=lambda d: score(query, d), reverse=True)[: args.top_k]
        pre_times.append(time.perf_counter() - t0)

        # Post-filter: rank everything, then discard the forbidden.
        t0 = time.perf_counter()
        ranked = sorted(docs, key=lambda d: score(query, d), reverse=True)[: args.top_k]
        post_hits = permission_filter(user, ranked)
        post_times.append(time.perf_counter() - t0)
        post_recall_loss += args.top_k - len(post_hits)

        for hit in pre_hits + post_hits:
            assert can_access(user, hit), f"LEAK: user_0 retrieved {hit.id}"

    pre_ms, post_ms = mean(pre_times) * 1000, mean(post_times) * 1000
    print(f"corpus: {args.docs} docs, user sees {visible_frac:.1%}")
    print(f"pre-filter:  {pre_ms:7.2f} ms/query  (rank {int(args.docs * visible_frac)} allowed docs)")
    print(f"post-filter: {post_ms:7.2f} ms/query  (rank all {args.docs} docs, then discard)")
    print(f"post-filter costs {post_ms / pre_ms:.1f}x the latency of pre-filter")
    print(f"post-filter recall loss: {post_recall_loss} allowed-result slots "
          f"taken by forbidden docs across {len(pre_times)} queries")

    if args.backend != "memory":
        _time_backend(args.backend, user, queries[0], args.top_k)


def _time_backend(backend: str, user: User, query: str, top_k: int) -> None:
    if backend == "pgvector":
        from rag_permissions.store import PgVectorStore

        store = PgVectorStore.connect()
    else:
        from rag_permissions.weaviate_store import WeaviateStore

        store = WeaviateStore.connect()
    try:
        t0 = time.perf_counter()
        hits = store.search(user, query, top_k=top_k)
        dt = (time.perf_counter() - t0) * 1000
        for hit in hits:
            assert can_access(user, hit), f"LEAK: {hit.id}"
        print(f"{backend}: {dt:.2f} ms/query, {len(hits)} hits, no leaks")
    finally:
        store.close()


if __name__ == "__main__":
    main()
