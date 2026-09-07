from src.rag_chatbot import answer


def main():
    print("Chatbot RAG - relatórios financeiros. Escreve 'sair' para terminar.\n")
    while True:
        question = input("Pergunta: ").strip()
        if question.lower() in {"sair", "exit", "quit"}:
            break
        if not question:
            continue

        response = answer(question)
        print(f"\n{response}\n")


if __name__ == "__main__":
    main()
