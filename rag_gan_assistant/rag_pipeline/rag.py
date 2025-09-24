# rag_pipeline/rag.py

from rag_pipeline.retriever import build_faiss_index, search_index
from llm.gemini_client import generate_answer  # absolute import from project root

def rag_query(corpus, query):
    index, _ = build_faiss_index(corpus)
    top_docs = search_index(index, query, corpus, k=3)
    context = "\n".join(top_docs)
    prompt = (
        f"Answer the question using ONLY the context below. Cite sources.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\nAnswer:"
    )
    return generate_answer(prompt)
