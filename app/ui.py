import os
import sys
import streamlit as st

sys.path.append(os.path.abspath("."))

from app.ingest import ingest_pdf


UPLOAD_DIR = "data/regulatory_docs"

os.makedirs(UPLOAD_DIR, exist_ok=True)


st.set_page_config(
    page_title="Regulatory Compliance RAG",
    layout="wide"
)

st.title("Regulatory Compliance Intelligence System")
st.write("Upload regulatory PDFs and ingest them into PostgreSQL pgvector.")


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
                ingest_pdf(file_path)
                st.success("PDF ingested successfully!")
            except Exception as e:
                st.error("Ingestion failed.")
                st.exception(e)