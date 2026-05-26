import os
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.db import get_vector_store


load_dotenv(override=True)


def ingest_pdf(file_path):
    print("Ingestion Started")

    # 1. Load PDF
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    print("Pages:", len(docs))

    # 2. Metadata enrichment
    for doc in docs:
        doc.metadata.update({
            "source": file_path,
            "document_name": os.path.basename(file_path),
            "document_extension": "pdf",
            "page": doc.metadata.get("page"),
            "last_updated": os.path.getmtime(file_path),
            "regulation_type": "Regulatory Compliance"
        })

    # 3. Chunking
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    chunks = splitter.split_documents(docs)
    print("Total Chunks:", len(chunks))

    # Verification: print sample chunks
    if len(chunks) > 0:
        print("\n--- Sample Chunk 1 ---")
        print(chunks[0].page_content[:500])
        print("Metadata:", chunks[0].metadata)

    if len(chunks) > 1:
        print("\n--- Sample Chunk 2 ---")
        print(chunks[1].page_content[:500])
        print("Metadata:", chunks[1].metadata)

        # 4. Store chunks + embeddings in pgvector
    print("Connecting to vector store...")

    vector_store = get_vector_store(
        collection_name="regulatory_compliance",
        pre_delete_collection=True  # use True once for clean testing
    )

    ids = [
        f"{chunk.metadata['document_name']}_page_{chunk.metadata['page']}_chunk_{i}"
        for i, chunk in enumerate(chunks)
    ]

    print("Storing chunks into pgvector...")

    for i, chunk in enumerate(chunks):
        vector_store.add_documents(
            [chunk],
            ids=[ids[i]]
        )
        print(f"Stored chunk {i + 1}/{len(chunks)}")

    print("====== Ingestion Completed Successfully! ======")
    return len(chunks)

if __name__ == "__main__":
    ingest_pdf("data/regulatory_docs/Capstone_Project_1_Regulatory_Compliance_System_FAQ.pdf")