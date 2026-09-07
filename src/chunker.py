from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Divide um texto em pedaços de `chunk_size` caracteres, com `overlap`
    caracteres repetidos entre pedaços consecutivos.
    """
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks


def chunk_pages(pages: list[tuple[int, str]], source: str) -> list[dict]:
    """Aplica chunk_text a cada página e junta metadados (ficheiro de origem,
    número de página) a cada chunk resultante.
    """
    chunks = []
    for page_num, text in pages:
        for chunk in chunk_text(text):
            chunks.append({
                "text": chunk,
                "metadata": {"source": source, "page": page_num},
            })
    return chunks
