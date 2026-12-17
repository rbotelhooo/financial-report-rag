from collections import defaultdict

from src.bm25 import bm25_ranking
from src.config import CANDIDATES, HYBRID_SEARCH, RRF_K, TOP_K
from src.ingest import get_collection


def retrieve(query: str, top_k: int = TOP_K, hybrid: bool = HYBRID_SEARCH) -> list[dict]:
    """Devolve os `top_k` chunks mais relevantes para `query`.

    Com `hybrid`, junta duas ordenações: a semântica (embeddings) e a de palavras
    exatas (BM25). Cada resultado é um dict com 'text', 'source', 'page' e 'score'
    (quanto maior, mais relevante).
    """
    collection = get_collection()
    data = collection.get(include=["documents", "metadatas"])
    if not data["ids"]:
        return []

    n_candidates = max(CANDIDATES, top_k)
    vector_ids = collection.query(query_texts=[query], n_results=n_candidates)["ids"][0]
    rankings = [vector_ids]
    if hybrid:
        order = bm25_ranking(query, data["documents"])[:n_candidates]
        rankings.append([data["ids"][i] for i in order])

    # Reciprocal Rank Fusion: soma 1/(k + posição) em cada lista. Usa só as
    # posições, porque as distâncias e os scores BM25 não são comparáveis.
    scores = defaultdict(float)
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (RRF_K + position)

    by_id = {
        chunk_id: (doc, meta)
        for chunk_id, doc, meta in zip(data["ids"], data["documents"], data["metadatas"])
    }
    best = sorted(scores, key=scores.get, reverse=True)[:top_k]
    return [
        {
            "text": by_id[chunk_id][0],
            "source": by_id[chunk_id][1]["source"],
            "page": by_id[chunk_id][1]["page"],
            "score": scores[chunk_id],
        }
        for chunk_id in best
    ]
