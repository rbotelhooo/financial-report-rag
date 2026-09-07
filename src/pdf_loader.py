from pathlib import Path

from pypdf import PdfReader


def load_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extrai o texto de cada página de um PDF.

    Devolve uma lista de (numero_da_pagina, texto), 1-indexado,
    ignorando páginas sem texto extraível (ex: só imagens).
    """
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append((i, text))
    return pages
