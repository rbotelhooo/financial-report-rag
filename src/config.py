import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-3.6-flash"

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_PDF_DIR = BASE_DIR / "data" / "raw"
CHROMA_DB_DIR = BASE_DIR / "data" / "chroma_db"
COLLECTION_NAME = "financial_reports"

# Tamanho dos chunks em caracteres (aprox. 300-400 palavras) e overlap
# entre chunks consecutivos, para não cortar frases relevantes a meio.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

# Quantos chunks recuperar do ChromaDB por pergunta.
TOP_K = 5
