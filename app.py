import streamlit as st
from ingest import ingest_and_index
from utils.qa_chain import build_qa_chain
import os

st.set_page_config(page_title="IndustryInsightGPT", layout="centered")
st.title("💼 IndustryInsightGPT")
st.write("Upload a document and ask questions about it!")

uploaded_file = st.file_uploader("Uvenv\Scripts\activatevenv\Scripts\activatepload document (PDF, CSV, TXT)", type=["pdf", "csv", "txt"])

if uploaded_file:
    save_path = os.path.join("data", uploaded_file.name)
    with open(save_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success("✅ File uploaded successfully!")

    with st.spinner("Indexing document..."):
        ingest_and_index(save_path)
    st.success("🔍 Document indexed successfully!")

    qa_chain = build_qa_chain()

    
    query = st.text_input("Ask a question from your uploaded document:")
    if query:
        with st.spinner("Generating summarized answer..."):
            result = qa_chain(query)
            st.markdown("### Summary:")
            st.success(result["summary"])

            st.markdown("#### Source Document Snippet:")
            for doc in result["source_documents"]:
                st.info(doc.page_content[:300] + "...")
