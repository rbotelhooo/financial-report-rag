"""Avalia o RAG sobre eval/questions.json e guarda o resultado em eval/results/.

    ./venv/bin/python -m eval.run_eval baseline              # recuperação + respostas
    ./venv/bin/python -m eval.run_eval teste --retrieval-only  # sem chamar o LLM

Métricas automáticas (só perguntas com resposta no documento):
  - recall@k:   alguma das páginas certas está nos k chunks?
  - evidence@k: o valor da resposta aparece no texto dos k chunks? Mais exigente,
                porque a página certa pode vir num chunk sem o número pedido.

Se a quota diária do Gemini acabar a meio, correr o mesmo comando retoma onde parou.
Para usar outro modelo: GEMINI_MODEL=<modelo> antes do comando.

A correção das respostas é manual: preencher "correct" (true/false) no JSON
gerado e correr `--summary` para ver os totais.
"""
import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from src import config
from src.rag_chatbot import SYSTEM_PROMPT, answer
from src.retriever import retrieve

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def answer_with_retry(question: str, attempts: int = 5) -> str:
    for attempt in range(attempts):
        try:
            return answer(question)
        except Exception as e:
            # 429 = limite por minuto, 500/503 = falha temporária do serviço.
            # O limite diário (PerDay) não se resolve a esperar: pára logo.
            temporary = getattr(e, "code", None) in (429, 500, 503) and "PerDay" not in str(e)
            if not temporary or attempt == attempts - 1:
                raise
            time.sleep(15 * (attempt + 1))


def evaluate_retrieval(questions_file: str) -> list[dict]:
    questions = json.loads((EVAL_DIR / questions_file).read_text())
    results = []
    for q in questions:
        chunks = retrieve(q["question"])
        text = normalise(" ".join(c["text"] for c in chunks))
        result = {
            **q,
            "retrieved_pages": [c["page"] for c in chunks],
            "page_hit": None,
            "evidence_hit": None,
        }
        if q["type"] != "unanswerable":
            result["page_hit"] = any(c["page"] in q["pages"] for c in chunks)
            result["evidence_hit"] = all(e in text for e in q["evidence"])
        results.append(result)
        print(f"  {q['id']:>2} {q['type']:<12} pagina={result['page_hit']} "
              f"valor={result['evidence_hit']} {result['retrieved_pages']}")
    return results


def add_answers(data: dict, path: Path) -> None:
    """Gera as respostas em falta e grava a cada uma, para poder retomar."""
    for result in data["results"]:
        if "answer" not in result:
            result["answer"] = answer_with_retry(result["question"])
            result["correct"] = None
            save(data, path)
            print(f"  resposta {result['id']} ok", flush=True)


def save(data: dict, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def summarise(data: dict) -> None:
    print(f"\n{data['label']}: {data['config']}")
    for kind in ("normal", "revenue", "portugues", "unanswerable", "total"):
        rows = [r for r in data["results"] if kind in (r["type"], "total")]
        line = f"  {kind:<12}"
        answerable = [r for r in rows if r["page_hit"] is not None]
        if answerable:
            n = len(answerable)
            line += (f" recall@k {sum(r['page_hit'] for r in answerable)}/{n}"
                     f" | evidence@k {sum(r['evidence_hit'] for r in answerable)}/{n}")
        judged = [r for r in rows if r.get("correct") is not None]
        if judged:
            line += f" | corretas {sum(r['correct'] for r in judged)}/{len(judged)}"
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label", help="nome do ficheiro de resultados")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--questions", default="questions.json",
                        help="ficheiro de perguntas em eval/ (ex: holdout.json)")
    parser.add_argument("--summary", action="store_true", help="só mostra os totais guardados")
    args = parser.parse_args()
    path = RESULTS_DIR / f"{args.label}.json"

    if args.summary:
        summarise(json.loads(path.read_text()))
        return

    run_config = {
        "chunk_size": config.CHUNK_SIZE,
        "chunk_overlap": config.CHUNK_OVERLAP,
        "top_k": config.TOP_K,
        "hybrid": config.HYBRID_SEARCH,
        "llm": config.GEMINI_MODEL,
        "prompt_sha": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()[:8],
    }
    if path.exists():
        data = json.loads(path.read_text())
        if data["config"] != run_config:
            parser.error(f"{path.name} foi criado com outra configuração; usa outro nome")
    else:
        data = {"label": args.label, "config": run_config, "questions": args.questions,
                "results": evaluate_retrieval(args.questions)}
        save(data, path)

    if not args.retrieval_only:
        add_answers(data, path)
    summarise(data)


if __name__ == "__main__":
    main()
