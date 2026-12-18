# rag-chatbot-financial

Chatbot RAG (Retrieval-Augmented Generation) que responde a perguntas sobre relatórios financeiros/anuais de empresas, com base no conteúdo real dos PDFs (não em conhecimento geral do modelo).

Implementação "à mão", sem LangChain, para expor cada passo do pipeline: extração de PDF, chunking, embeddings, base vetorial e chamada ao LLM.

## Como funciona

```
PDFs (data/raw/)
      │  pdf_loader.py — extrai texto por página, sem rodapés
      ▼
   chunker.py — divide o texto em pedaços (800 caracteres, overlap 100)
      │
      ▼
   ingest.py — calcula embeddings e guarda no ChromaDB (data/chroma_db/)
      │
      ▼  (uma vez por PDF novo/alterado)

Pergunta do utilizador
      │
      ▼
  retriever.py — junta pesquisa semântica (ChromaDB) e por palavras (bm25.py)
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
| `src/config.py` | Caminhos, nome do modelo, tamanho de chunk/overlap, top-k, pesquisa híbrida |
| `src/pdf_loader.py` | Extrai texto de um PDF, página a página, e remove rodapés |
| `src/chunker.py` | Divide texto em chunks com overlap e metadados (fonte, página) |
| `src/ingest.py` | Indexa todos os PDFs de `data/raw/` no ChromaDB |
| `src/retriever.py` | Procura os chunks mais relevantes para uma pergunta |
| `src/bm25.py` | Pesquisa por palavras exatas (BM25) |
| `src/rag_chatbot.py` | Monta o prompt e chama a API do Gemini |
| `src/cli.py` | Interface de chat no terminal |
| `eval/` | Perguntas de avaliação, script e resultados guardados |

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
- **Ingestão idempotente**: correr `ingest.py` várias vezes sobre o mesmo PDF não duplica chunks (os chunks antigos desse PDF são substituídos).
- **Sessão de chat completa** no `cli.py`, incluindo o comando de saída.

## Avaliação

20 perguntas sobre o 10-K da Apple ([eval/questions.json](eval/questions.json)), com resposta esperada e páginas: 11 normais, 4 que dizem "revenue" em vez de "net sales" e 5 sem resposta no documento.

| | Antes | Só chunks 800/100 | Rodapés + híbrida | Final (+ regra dos números) |
|---|---|---|---|---|
| Chunk / overlap | 1500 / 200 | 800 / 100 | 800 / 100 | 800 / 100 |
| Rodapés removidos | não | não | sim | sim |
| Pesquisa | semântica | semântica | híbrida | híbrida |
| **Recall@5** (página certa nos 5 chunks) | 14/15 | 13/15 | 14/15 | 14/15 |
| **Valor da resposta nos 5 chunks** | 13/15 | 10/15 | 14/15 | 14/15 |
| **Respostas corretas** (verificação manual) | 18/20 | 14/20 | 18/20 | 19/20 |
| Recusas corretas, incluídas acima | 5/5 | 5/5 | 5/5 | 5/5 |

O que se aprendeu:

- **Reduzir os chunks, por si só, piorou os resultados.** 69% dos chunks de 1500 caracteres passavam dos 256 tokens que o `all-MiniLM-L6-v2` lê. Mas esse corte escondia o rodapé "Apple Inc. | 2025 Form 10-K | N": com chunks pequenos passou a contar, e fragmentos sem conteúdo pareciam relevantes para quase tudo.
- **Remover o rodapé** subiu o valor recuperado de 10/15 para 12/15, e **a pesquisa híbrida** para 14/15.
- **O ganho global nestas perguntas é pequeno**: mais uma com o valor recuperado e o mesmo total de respostas certas. Com 20 perguntas, diferenças de uma ou duas não são conclusivas.
- **As 4 perguntas "revenue" já recuperavam o valor certo antes**, por isso não mostram melhoria nesse problema.
- **A regra no prompt** ("valores como no documento, sem converter unidades") eliminou a conversão errada na pergunta de Services. Foi uma única execução, e o LLM não é determinístico.
- O BM25 sozinho chegou a 15/15, mas as perguntas usam o vocabulário do relatório, o que o favorece. Por isso ficou a pesquisa híbrida.

Uma resposta com um valor errado ou contraditório conta como incorreta, mesmo que também traga o certo. As respostas foram geradas com o `gemini-3.5-flash-lite`, porque o plano gratuito só permitia 20 pedidos por dia ao modelo por defeito. As alterações foram escolhidas com estas mesmas perguntas, por isso falta confirmá-las com perguntas novas.

### Perguntas novas

Depois das alterações, corri uma única vez 5 perguntas que nunca tinham sido usadas ([eval/holdout.json](eval/holdout.json)): 3 normais, 1 em português e 1 sem resposta. Acertou **3/5**: duas de valores, sobre o Mac e os acionistas, e a recusa. Falhou:

- **Obrigações de compra a fabricantes:** o chunk certo é o 1.º no BM25 mas o 31.º na pesquisa semântica, e a fusão deixa-o fora dos 5. É o mesmo problema da pergunta dos empregados (33.º na semântica, 1.º no BM25; com chunks de 1500 era o 1.º).
- **Recompras de ações, em português:** nenhuma das pesquisas encontra o chunk (205.º e 38.º).

Por isso não ajustei mais nada: estes resultados contam como limitação.

```bash
./venv/bin/python -m eval.run_eval nome                    # recuperação e respostas
./venv/bin/python -m eval.run_eval nome --retrieval-only   # sem chamar o LLM
./venv/bin/python -m eval.run_eval final --summary         # totais guardados
./venv/bin/python -m eval.run_eval holdout --questions holdout.json
```

## Limitações conhecidas

- **Perguntas em português continuam menos fiáveis.** O modelo de embeddings é inglês e o BM25 só encontra palavras iguais. Em 4 perguntas com "receita", o valor certo foi recuperado em 3 (antes das alterações, em 1).
- **A fusão dá o mesmo peso às duas pesquisas.** Quando uma põe o chunk certo em 1.º e a outra em 30.º, ele perde para chunks medianos nas duas. Foi o que falhou nas perguntas dos empregados e das obrigações de compra. Próximo passo possível: dar mais peso ao BM25 ou aumentar o top-k, testado com perguntas novas.
- **O LLM pode errar ao reescrever números.** Sem a regra no prompt, acrescentou uma vez ao valor certo uma conversão mil vezes maior.
- **7 dos 418 chunks** continuam acima dos 256 tokens (0,26% do texto fica fora), por serem tabelas densas em números.
- Só foi testado com um documento (10-K da Apple, FY2025). Múltiplas empresas/comparações entre relatórios ainda não foram validadas.

## Notas

- `data/chroma_db/` é gerada automaticamente pelo `ingest.py` e não deve ser commitada (está no `.gitignore`), tal como os próprios PDFs em `data/raw/`, que podem ter direitos de autor.
- O `ingest.py` apaga os chunks de um PDF antes de o voltar a indexar, por isso é seguro correr o script várias vezes ou mudar o tamanho dos chunks. É preciso voltar a corrê-lo sempre que `CHUNK_SIZE` ou `CHUNK_OVERLAP` mudem.
- Modelo Gemini configurável em `src/config.py` ou com a variável de ambiente `GEMINI_MODEL`.
