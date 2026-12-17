import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader


def _last_line_pattern(text: str) -> str:
    """Última linha da página com os números trocados por '#'."""
    return re.sub(r"\d+", "#", text.rstrip().rsplit("\n", 1)[-1].strip())


def remove_footers(pages: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Remove o rodapé: a última linha que se repete em pelo menos metade das
    páginas, ignorando os números (ex: "Apple Inc. | 2025 Form 10-K | 39").

    Sem isto, pedaços sem conteúdo útil parecem relevantes para qualquer
    pergunta que mencione a empresa e o ano.
    """
    counts = Counter(_last_line_pattern(text) for _, text in pages)
    footers = {p for p, n in counts.items() if n >= max(3, len(pages) / 2)}

    cleaned = []
    for page_num, text in pages:
        if _last_line_pattern(text) in footers:
            text = text.rstrip().rpartition("\n")[0]
        if text.strip():
            cleaned.append((page_num, text))
    return cleaned


def load_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Extrai o texto de cada página de um PDF, sem rodapés.

    Devolve uma lista de (numero_da_pagina, texto), 1-indexado,
    ignorando páginas sem texto extraível (ex: só imagens).
    """
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text()
        if text and text.strip():
            pages.append((i, text))
    return remove_footers(pages)
