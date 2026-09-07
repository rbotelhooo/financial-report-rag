# rag-chatbot-financial

Chatbot RAG (Retrieval-Augmented Generation) que responde a perguntas sobre relatórios financeiros/anuais de empresas, com base no conteúdo real dos PDFs (não em conhecimento geral do modelo).

Implementação "à mão", sem LangChain, para expor cada passo do pipeline: extração de PDF, chunking, embeddings, base vetorial e chamada ao LLM.

## Como funciona

```
PDFs (data/raw/)
      │  pdf_loader.py — extrai texto por página
      ▼
   chunker.py — divide o texto em pedaços (~1500 caracteres, overlap 200)
      │
      ▼
   ingest.py — calcula embeddings e guarda no ChromaDB (data/chroma_db/)
      │
      ▼  (uma vez por PDF novo/alterado)

Pergunta do utilizador
      │
      ▼
  retriever.py — procura no ChromaDB os chunks mais semelhantes à pergunta
      │
      ▼
 rag_chatbot.py — monta um prompt (chunks recuperados + pergunta) e
                  chama a API do Gemini
      │
      ▼
      cli.py — mostra a resposta no terminal
```

Os embeddings são calculados localmente com o modelo `all-MiniLM-L6-v2` (via ChromaDB), sem custo e sem depender de outra API. Só a geração da resposta final passa pela API do Gemini.

## Estrutura de ficheiros

| Ficheiro | Responsabilidade |
|---|---|
| `src/config.py` | Caminhos, nome do modelo, tamanho de chunk/overlap, top-k |
| `src/pdf_loader.py` | Extrai texto de um PDF, página a página |
| `src/chunker.py` | Divide texto em chunks com overlap e metadados (fonte, página) |
| `src/ingest.py` | Indexa todos os PDFs de `data/raw/` no ChromaDB |
| `src/retriever.py` | Procura os chunks mais relevantes para uma pergunta |
| `src/rag_chatbot.py` | Monta o prompt e chama a API do Gemini |
| `src/cli.py` | Interface de chat no terminal |

## Setup

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
cp .env.example .env
# edita o .env e define GEMINI_API_KEY (obtém em https://aistudio.google.com/apikey)
```

Coloca um ou mais PDFs de relatórios anuais em `data/raw/`.

## Uso

Indexar os PDFs (corre sempre que adicionares ou alterares um PDF em `data/raw/`):

```bash
./venv/bin/python -m src.ingest
```

Conversar com o chatbot:

```bash
./venv/bin/python -m src.cli
```

### Exemplo real

```
Pergunta: what were the total net sales in fiscal 2025?

In fiscal 2025, total net sales were $416,161 million (or $416.161 billion)
(fonte: apple_2025_annual_report.pdf, página 26, 39, 50, 51).
```

E para uma pergunta fora do documento:

```
Pergunta: what was Microsoft's revenue in 2025?

Não encontrei essa informação nos documentos fornecidos. Os excertos
disponibilizados dizem respeito apenas ao relatório financeiro da Apple Inc.
```

## Testado

- **Não alucina fora do documento**: perguntado sobre a Microsoft, sobre o Mundial de futebol de 2022, e sobre anos da Apple fora do período coberto (2019, 2010) — em todos os casos o chatbot recusa corretamente, em vez de inventar.
- **Cita a fonte correta**: perguntas com vocabulário próximo do documento (ex: "net sales") devolvem sempre o número certo com página(s) de origem.
- **Ingestão idempotente**: correr `ingest.py` várias vezes sobre o mesmo PDF não duplica chunks (upsert por id determinístico).
- **Sessão de chat completa** no `cli.py`, incluindo o comando de saída.

## Limitações conhecidas

- **Vocabulário do documento importa mais do que o idioma da pergunta.** Perguntas com termos genéricos ("revenue", "receita") por vezes não recuperam os chunks corretos, porque o relatório usa sempre o termo técnico "net sales" — a recuperação semântica é sensível a esta diferença. Perguntas alinhadas com a terminologia do documento (ex: "what were the total net sales...") funcionam de forma fiável. Testei também trocar para um modelo de embeddings multilingue (`paraphrase-multilingual-MiniLM-L12-v2`) para perguntas em português — não resolveu, porque a causa não é o idioma, é o vocabulário. Melhorias possíveis: reescrita da pergunta pelo LLM antes da busca (query expansion), ou busca híbrida (semântica + palavra-chave).
- Só foi testado com um documento (10-K da Apple, FY2025). Múltiplas empresas/comparações entre relatórios ainda não foram validadas.

## Notas

- `data/chroma_db/` é gerada automaticamente pelo `ingest.py` e não deve ser commitada (está no `.gitignore`), tal como os próprios PDFs em `data/raw/`, que podem ter direitos de autor.
- O `ingest.py` usa `upsert` com ids determinísticos (`ficheiro::índice`), por isso é seguro correr o script várias vezes sobre o mesmo PDF — não cria duplicados.
- Modelo Gemini configurável em `src/config.py` (`GEMINI_MODEL`).
