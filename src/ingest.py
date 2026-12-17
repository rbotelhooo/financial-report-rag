import chromadb

from src.chunker import chunk_pages
from src.config import CHROMA_DB_DIR, COLLECTION_NAME, RAW_PDF_DIR
from src.pdf_loader import load_pdf_pages


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    return client.get_or_create_collection(name=COLLECTION_NAME)


def ingest_pdf(pdf_path, collection) -> int:
    """Processa um PDF e substitui os seus chunks na coleção.

    Apaga primeiro os chunks existentes deste ficheiro: se o tamanho dos chunks
    mudar e passar a haver menos, não ficam restos da indexação anterior.
    """
    source = pdf_path.name
    pages = load_pdf_pages(pdf_path)
    chunks = chunk_pages(pages, source=source)

    if not chunks:
        return 0

    collection.delete(where={"source": source})
    collection.add(
        ids=[f"{source}::{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    return len(chunks)


def ingest_all():
    collection = get_collection()
    pdf_paths = sorted(RAW_PDF_DIR.glob("*.pdf"))

    if not pdf_paths:
        print(f"Nenhum PDF encontrado em {RAW_PDF_DIR}")
        return

    for pdf_path in pdf_paths:
        n = ingest_pdf(pdf_path, collection)
        print(f"{pdf_path.name}: {n} chunks indexados")

    print(f"Total na coleção '{COLLECTION_NAME}': {collection.count()} chunks")


if __name__ == "__main__":
    ingest_all()
