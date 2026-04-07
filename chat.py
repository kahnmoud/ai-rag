import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()


def run_chat():
    embeddings = OpenAIEmbeddings()
    vector_db = Chroma(
        persist_directory="./db",
        embedding_function=embeddings
    )

    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0
    )

    system_prompt = (
        "Tu es un assistant spécialisé. Utilise le contexte suivant pour répondre. "
        "Si la réponse n'est pas dans le contexte, dis que tu ne sais pas.\n\n"
        "CONTEXTE:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])

    # 🔥 Nouvelle façon v1.x (LCEL)
    rag_chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    query = input("\nPosez votre question : ")
    response = rag_chain.invoke(query)

    print("\n--- RÉPONSE ---")
    print(response)


if __name__ == "__main__":
    run_chat()
