import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = BASE_DIR / "data" / "raw"
CHROMA_DB_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "financial_reports"

# Tamanho dos chunks em caracteres e overlap entre chunks consecutivos, para
# não cortar frases relevantes a meio. O all-MiniLM-L6-v2 só lê os primeiros
# 256 tokens: com 1500 caracteres, o fim de muitos chunks ficava fora da pesquisa.
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Quantos chunks recuperar do ChromaDB por pergunta.
TOP_K = 5

# Pesquisa híbrida: junta a ordenação por embeddings à ordenação por BM25
# (palavras exatas). False = só embeddings.
HYBRID_SEARCH = True

# Quantos chunks cada método propõe antes da fusão, e a constante do
# Reciprocal Rank Fusion (60 é o valor habitual).
CANDIDATES = 50
RRF_K = 60
