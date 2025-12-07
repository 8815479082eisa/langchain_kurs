from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_classic.memory import ConversationBufferMemory
from langchain_classic.chains import LLMChain

import os
from dotenv import load_dotenv

# 1) API-Schlüssel wird aus der .env-Datei geladen
load_dotenv()

# 2) PDF-Datei laden
loader = PyPDFLoader("Basler.pdf")
pages = loader.load()

# 3) PDF-Seiten in kleinere Textabschnitte (Chunks) aufteilen
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
documents = text_splitter.split_documents(pages)

# 4) Embeddings berechnen und im VectorStore (Chroma) speichern
vectorstore = Chroma.from_documents(
    documents=documents,
    embedding=OpenAIEmbeddings(),
    persist_directory="./chroma_db",
)

# 5) Aus dem VectorStore einen Retriever bauen (wie eine Suchmaschine über die Dokumente)
retriever = vectorstore.as_retriever()

# 6) Prompt-Template (mit Chat-Verlauf, Kontext und Frage)
prompt = ChatPromptTemplate.from_template(
    """Du bist ein geduldiger und freundlicher Versicherungsassistent. Du führst ein Gespräch mit einem Nutzer über Versicherungsthemen.

Vorheriger Gesprächsverlauf:
{chat_history}

Ausschnitte aus Versicherungsdokumenten:
{context}

Aktuelle Frage:
{question}

Antworte auf Deutsch, klar und verständlich:"""
)

# 7) LLM-Instanz erstellen
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
)

# 8) Memory-Objekt für Chat-Verlauf
memory = ConversationBufferMemory(
    memory_key="chat_history",  # Dieser Name muss mit {chat_history} im Prompt übereinstimmen
    input_key="question",       # Dieser Schlüssel wird als Eingabe der Konversation in der Chain verwendet
    return_messages=False,      # Der Gesprächsverlauf wird als einfacher Text in den Prompt eingefügt
)

# 9) Chain: Prompt + LLM + Memory
chain = LLMChain(
    llm=llm,
    prompt=prompt,
    memory=memory,
)

def main():
    while True:
        user_question = input("Gib deine Frage zum Versicherungsrecht ein (oder 'exit' zum Beenden):\n> ")
        if user_question.lower() == "exit":
            break

        # 10) Entsprechend der Frage relevante Textausschnitte aus dem PDF abrufen
        relevant_docs = retriever.invoke(user_question)

        # 10a) Debug-Ausgabe: Zeige, aus welchen Seiten die Treffer stammen
        print("\nGefundene relevante Abschnitte aus den Versicherungsdokumenten:")
        for i, doc in enumerate(relevant_docs, start=1):
            page = doc.metadata.get("page", "?") # die seite, auf der der abschnitt steht. wenn die antwort nicht auf der gleichen seite ist, gibt ? zurück
            print(f"Abschnitt {i} auf Seite {page}:")
        # 11) Die Inhalte dieser Ausschnitte zu einem gemeinsamen Kontext-String zusammenfügen
        context = "\n\n".join([doc.page_content for doc in relevant_docs])

        # 12) Die Chain mit Frage und Kontext ausführen
        result = chain.invoke({"question": user_question, "context": context})

        # LLMChain liefert standardmäßig ein dict zurück, z. B. {"text": "..."}
        answer_text = result["text"]

        print("\nAntwort vom Versicherungsrechtsassistent:\n")
        print(answer_text)

        pages = {doc.metadata.get("page", "?")} for doc in relevant_docs
        pages_str = ", ".json(str(p) for p in sorted(pages) if p != "?")

        if pages_str:
            print(f"\n(Quellen: Basler.pdf, Seiten: {pages_str})")
        else:
            print("\n(Quellen: Basler.pdf, Seiten: unbekannt)")

if __name__ == "__main__":
    main()
