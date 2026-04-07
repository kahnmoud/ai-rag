import streamlit as st
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableParallel

# 1. Chargement des clés
load_dotenv()

# --- UI ---
st.set_page_config(page_title="POC RAG Final", page_icon="🚀")
st.title("🛡️ Assistant RAG Professionnel")

if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR ---
with st.sidebar:
    st.header("📂 Documents")
    uploaded_file = st.file_uploader("Charger un PDF", type="pdf")

    if uploaded_file:
        with open("temp_doc.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())

        if st.button("Indexer le document"):
            with st.spinner("Analyse et vectorisation..."):
                loader = PyPDFLoader("temp_doc.pdf")
                docs = loader.load()
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.split_documents(docs)
                
                embeddings = OpenAIEmbeddings()
                Chroma.from_documents(
                    documents=chunks,
                    embedding=embeddings,
                    persist_directory="./chroma_db"
                )
                st.success("✅ Document prêt !")

    st.divider()
    if st.button("🗑️ Effacer la base de données"):
        if os.path.exists("./chroma_db"):
            import shutil
            shutil.rmtree("./chroma_db")
            st.success("Base supprimée.")
            st.rerun()

# --- HISTORIQUE ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- CHAT LOGIC ---
if user_input := st.chat_input("DGFIP: Posez votre question..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Recherche des sources..."):
            try:
                embeddings = OpenAIEmbeddings()
                vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
                retriever = vector_db.as_retriever(search_kwargs={"k": 3})
                llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

                # Prompt
                prompt = ChatPromptTemplate.from_messages([
                    ("system", "Réponds UNIQUEMENT via le contexte :\n\n{context}"),
                    ("human", "{question}")
                ])

                def format_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)

                # 🔥 LCEL AVANCÉ : On utilise RunnableParallel pour garder les docs
                # Cela permet de récupérer la réponse ET les documents sources
                rag_chain_from_docs = (
                    RunnablePassthrough.assign(context=(lambda x: format_docs(x["context"])))
                    | prompt
                    | llm
                    | StrOutputParser()
                )

                rag_chain_with_sources = RunnableParallel(
                    {"context": retriever, "question": RunnablePassthrough()}
                ).assign(answer=rag_chain_from_docs)

                # Exécution
                output = rag_chain_with_sources.invoke(user_input)
                
                answer = output["answer"]
                docs = output["context"]

                # Extraction des pages (métadonnées)
                pages = [str(d.metadata.get('page', 0) + 1) for d in docs]
                source_text = f"\n\n**Sources (Pages) :** {', '.join(list(set(pages)))}"

                # Affichage
                full_response = answer + source_text
                st.markdown(full_response)
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})

            except Exception as e:
                st.error(f"Erreur : {e}")
