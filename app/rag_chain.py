import os
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from app.db import get_vector_store


load_dotenv(override=True)


def retrieve_chunks(query: str, k: int = 5):
    """
    Retrieve top-k relevant chunks from pgvector.
    """
    vector_store = get_vector_store(
        collection_name="regulatory_compliance",
        pre_delete_collection=False
    )

    results = vector_store.similarity_search_with_score(query, k=k)
    return results


def build_context(results):
    """
    Convert retrieved documents into context for the LLM.
    """
    context = ""

    for i, (doc, score) in enumerate(results, start=1):
        context += f"""
Source {i}
Document Name: {doc.metadata.get("document_name")}
Page: {doc.metadata.get("page")}
Source Path: {doc.metadata.get("source")}
Similarity Score: {score}

Content:
{doc.page_content}
"""

    return context


def ask_question(query: str):
    """
    Full RAG flow:
    question -> retrieval -> context -> Gemini answer -> citations
    """
    results = retrieve_chunks(query, k=5)

    if not results:
        return {
            "query": query,
            "answer": "I could not find this in the uploaded documents.",
            "citations": [],
            "confidence_score": 0,
            "disclaimer": "This answer is generated from uploaded regulatory documents and should be reviewed by a compliance officer."
        }

    context = build_context(results)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-pro-preview",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0,
        max_tokens=2000
    )

    prompt = f"""
You are a regulatory compliance assistant for BFSI.

Answer the user's question using ONLY the provided context.

Rules:
1. Do not guess.
2. If the answer is not available in the context, say: "I could not find this in the uploaded documents."
3. Include citations using document name and page number.
4. Keep the answer clear and compliance-focused.
5. Include rule summary and compliance obligations.

Context:
{context}

User Question:
{query}

Return the response in this format:

Answer:
Rule Summary:
Compliance Obligations:
Citations:
Disclaimer:
"""

    response = llm.invoke(prompt)

    citations = []
    for doc, score in results:
        citations.append({
            "document_name": doc.metadata.get("document_name"),
            "page": doc.metadata.get("page"),
            "source": doc.metadata.get("source"),
            "score": float(score)
        })

    best_score = float(results[0][1])
    confidence_score = max(0, min(1, round(1 - best_score, 2)))

    return {
        "query": query,
        "answer": response.content,
        "citations": citations,
        "confidence_score": confidence_score,
        "disclaimer": "This answer is generated from uploaded regulatory documents and should be reviewed by a compliance officer."
    }


if __name__ == "__main__":
    result = ask_question("What is the maximum LTV ratio for gold loans?")
    print(result["answer"])
    print("\nCitations:")
    print(result["citations"])