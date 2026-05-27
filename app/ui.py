import os
import sys
import streamlit as st

sys.path.append(os.path.abspath("."))

from app.ingest import ingest_pdf
from app.rag_chain import ask_question


UPLOAD_DIR = "data/regulatory_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


st.set_page_config(
    page_title="Regulatory Compliance RAG",
    layout="wide"
)

st.title("Regulatory Compliance Intelligence System")
st.write("Upload regulatory PDFs, ingest them into pgvector, and ask compliance questions.")


tab1, tab2 = st.tabs(["Ingest PDF", "Ask Question"])


with tab1:
    st.header("Upload and Ingest Regulatory PDF")

    uploaded_file = st.file_uploader(
        "Upload a PDF file",
        type=["pdf"]
    )

    if uploaded_file is not None:
        file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)

        with open(file_path, "wb") as file:
            file.write(uploaded_file.getbuffer())

        st.success(f"File saved successfully: {file_path}")

        if st.button("Ingest PDF"):
            with st.spinner("Ingesting PDF... Loading, chunking, embedding, and storing in vector DB"):
                try:
                    total_chunks = ingest_pdf(file_path)
                    st.success(f"PDF ingested successfully! Total chunks: {total_chunks}")
                except Exception as e:
                    st.error("Ingestion failed.")
                    st.exception(e)


with tab2:
    st.header("Ask Compliance Question")

    question = st.text_input(
        "Enter your compliance question",
        placeholder="Example: What is the maximum LTV ratio for gold loans?"
    )

    if st.button("Ask Question"):
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving relevant clauses and generating answer..."):
                result = ask_question(question)

            st.subheader("Answer")
            st.write(result["answer"])

            st.subheader("Confidence Score")
            st.write(result["confidence_score"])

            st.subheader("Citations")
            st.json(result["citations"])

            st.subheader("Disclaimer")
            st.write(result["disclaimer"])