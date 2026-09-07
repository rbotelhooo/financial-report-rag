from src.config import TOP_K
from src.ingest import get_collection


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Devolve os `top_k` chunks mais relevantes para `query`.

    Cada resultado é um dict com 'text', 'source', 'page' e 'distance'
    (quanto menor a distância, mais semelhante ao query).
    """
    collection = get_collection()
    results = collection.query(query_texts=[query], n_results=top_k)

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        chunks.append({
            "text": doc,
            "source": meta["source"],
            "page": meta["page"],
            "distance": dist,
        })
    return chunks
