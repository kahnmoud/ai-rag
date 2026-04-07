import streamlit as st
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough


# 1. Chargement des clés
load_dotenv()

# --- UI ---
st.set_page_config(page_title="POC RAG LCEL", page_icon="🚀")
st.title("🤖 Assistant Documentaire Intelligent (LCEL)")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("📁 Documents")
    uploaded_file = st.file_uploader("Charger un PDF", type="pdf")

    if uploaded_file:
        with open("temp_doc.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("Indexer le document"):
            with st.spinner("Analyse et vectorisation..."):
                loader = PyPDFLoader("temp_doc.pdf")
                docs = loader.load()

                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1000,
                    chunk_overlap=200
                )
                chunks = splitter.split_documents(docs)

                embeddings = OpenAIEmbeddings()
                Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory="./chroma_db"
                )

                st.success("✅ Document indexé avec succès !")

# --- HISTORIQUE ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- CHAT ---
if user_input := st.chat_input("Posez votre question..."):
    st.session_state.messages.append(
        {"role": "user", "content": user_input}
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents..."):
            try:
                # Vector DB
                embeddings = OpenAIEmbeddings()
                vector_db = Chroma(
                    persist_directory="./chroma_db",
                    embedding_function=embeddings
                )

                retriever = vector_db.as_retriever(search_kwargs={"k": 3})

                # LLM
                llm = ChatOpenAI(
                    model="gpt-4o-mini",
                    temperature=0
                )

                # Prompt
                prompt = ChatPromptTemplate.from_messages([
                    (
                        "system",
                        "Tu es un assistant technique. Réponds UNIQUEMENT à partir "
                        "du contexte fourni. Si tu ne sais pas, dis-le.\n\n"
                        "CONTEXTE :\n{context}"
                    ),
                    ("human", "{question}")
                ])

                # 🔥 LCEL : formatage du contexte
                def format_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)

                # 🔥 LCEL PIPELINE PUR
                rag_chain = (
                    {
                        "context": retriever | format_docs,
                        "question": RunnablePassthrough(),
                    }
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                # Exécution
                answer = rag_chain.invoke(user_input)

                st.markdown(answer)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer}
                )

            except Exception as e:
                st.error(
                    "❌ Vous devez d'abord indexer un document.\n\n"
                    f"Détail : {e}"
                )
