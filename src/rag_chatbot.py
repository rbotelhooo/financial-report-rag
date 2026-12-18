from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_MODEL, TOP_K
from src.retriever import retrieve

SYSTEM_PROMPT = """Es um assistente que responde a perguntas sobre relatórios financeiros e anuais de empresas.

Regras:
- Responde APENAS com base nos excertos de documentos fornecidos no contexto abaixo.
- Se a informação não estiver no contexto, diz claramente que não a encontraste nos documentos, não inventes.
- Sempre que possível, indica a página de onde vem a informação, no formato (fonte: ficheiro, página X).
- Sê direto e conciso; usa números exatos quando existirem no contexto.
- Indica os valores exatamente como aparecem no documento, com a mesma unidade; não convertas unidades (ex: milhões para mil milhões)."""


def build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        parts.append(f"[fonte: {c['source']}, página {c['page']}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def answer(question: str, top_k: int = TOP_K) -> str:
    chunks = retrieve(question, top_k=top_k)
    context = build_context(chunks)

    client = genai.Client(api_key=GEMINI_API_KEY)
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=f"Contexto:\n\n{context}\n\nPergunta: {question}",
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )

    return response.text
