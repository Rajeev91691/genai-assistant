from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from utils.loaders import load_documents
import os

def ingest_and_index(file_path):
    documents = load_documents(file_path)
    
    # ✅ Define embeddings BEFORE using them
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")

    vector_store = FAISS.from_documents(documents, embeddings)

    if not os.path.exists("vector_store"):
        os.makedirs("vector_store")
    vector_store.save_local("vector_store")
