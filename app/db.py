import os
from dotenv import load_dotenv

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector

load_dotenv(override=True)

def get_embedding_model():
    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-2",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        output_dimensionality=1536,
        task_type="RETRIEVAL_DOCUMENT",  # optimized for indexing
    )



def get_vector_store(collection_name="regulatory_compliance", pre_delete_collection=False):
    embeddings = get_embedding_model()

    return PGVector(
        embeddings=embeddings,
        collection_name=collection_name,
        connection=os.getenv("PG_CONNECTION_STRING"),
        pre_delete_collection=pre_delete_collection,
        use_jsonb=True,
    )