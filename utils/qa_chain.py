from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from transformers import pipeline


def build_qa_chain():
    # Load embeddings and FAISS index
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-MiniLM-L3-v2")
    vector_store = FAISS.load_local("vector_store", embeddings, allow_dangerous_deserialization=True)

    # Load base text-generation model
    qa_pipeline = pipeline("text2text-generation", model="google/flan-t5-base", max_new_tokens=512)
    llm = HuggingFacePipeline(pipeline=qa_pipeline)

    # Build base RAG chain
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vector_store.as_retriever(),
        return_source_documents=True
    )

    # Wrap RAG with summarization
    def summarized_qa(query):
        result = qa(query)

        # Summarize the result
        summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")
        summary = summarizer(result["result"], max_length=60, min_length=15, do_sample=False)[0]["summary_text"]

        return {
            "summary": summary,
            "source_documents": result["source_documents"]
        }

    return summarized_qa
