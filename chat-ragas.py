import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 🔥 Ragas imports
from ragas.llms import LangchainLLMWrapper
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from datasets import Dataset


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

    # 🔥 récupérer les documents pour Ragas
    docs = retriever.invoke(query)
    contexts = [doc.page_content for doc in docs]

    # 🔥 réponse du modèle
    response = rag_chain.invoke(query)

    print("\n--- RÉPONSE ---")
    print(response)

    # 🔥 Dataset pour Ragas
    data = {
        "question": [query],
        "answer": [response],
        "contexts": [contexts],
        "reference": ["1 798"]
    }

    dataset = Dataset.from_dict(data)

    # 🔥 Evaluation Ragas
    result = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
        ],
    )

## Utilisare le llm pour la partie ragas
    # ragas_llm = LangchainLLMWrapper(llm)
    #
    # result = evaluate(
    #     dataset,
    #     metrics=[faithfulness, answer_relevancy, context_precision],
    #     llm=ragas_llm
    # )

    print("\n--- SCORES RAGAS ---")
    print(result)


if __name__ == "__main__":
    run_chat()