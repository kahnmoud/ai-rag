import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Charger les variables d'environnement (clé API)
load_dotenv()


def run_ingestion():
    # --- ÉTAPE 1 : CHARGEMENT ---
    print("Chargement du document...")
    loader = PyPDFLoader("data/Regards-sur-le-foncier-18-Marches-fonciers-Senegal-Version-finale.pdf")
    pages = loader.load()

    # --- ÉTAPE 2 : DECOUPAGE (CHUNKING) ---
    print("Découpage en morceaux...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_documents(pages)
    print(f"Nombre de morceaux créés : {len(chunks)}")

    # --- ÉTAPE 3 : EMBEDDINGS ET STOCKAGE ---
    print("Création des vecteurs et stockage dans ChromaDB...")
    embeddings = OpenAIEmbeddings()

    # On crée la base de données locale dans le dossier 'db'
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./db"
    )

    print("✅ Ingestion terminée ! La base de données est prête localement.")


if __name__ == "__main__":
    run_ingestion()