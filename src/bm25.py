import math
import re
from collections import Counter

# Valores habituais: K1 limita o peso de repetir uma palavra no mesmo chunk,
# B ajusta a pontuação ao comprimento do chunk.
K1 = 1.5
B = 0.75


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def bm25_ranking(query: str, documents: list[str]) -> list[int]:
    """Ordena os documentos por BM25 e devolve os seus índices, do melhor para o pior.

    Pontua palavras exatas em comum com a pergunta, dando mais peso às raras.
    Documentos sem nenhuma palavra em comum ficam de fora.
    """
    counts = [Counter(tokenize(doc)) for doc in documents]
    lengths = [sum(c.values()) for c in counts]
    avg_length = sum(lengths) / len(lengths)
    terms = set(tokenize(query))

    scores = [0.0] * len(documents)
    for term in terms:
        doc_freq = sum(term in c for c in counts)
        idf = math.log(1 + (len(documents) - doc_freq + 0.5) / (doc_freq + 0.5))
        for i, c in enumerate(counts):
            tf = c[term]
            scores[i] += idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * lengths[i] / avg_length))

    ranking = sorted(range(len(documents)), key=lambda i: -scores[i])
    return [i for i in ranking if scores[i] > 0]
