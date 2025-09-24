import streamlit as st
import os
import sys

# Add project root to Python path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Import from rag_pipeline
from rag_pipeline.rag import rag_query
from rag_pipeline.document_ingestion import extract_text_from_pdf, extract_text_from_image

st.set_page_config(page_title="AI Knowledge Assistant", layout="wide")
st.title("AI Knowledge Assistant (RAG + Gemini)")

# Load documents
corpus = []
doc_folder = os.path.join(PROJECT_ROOT, "docs")

if not os.path.exists(doc_folder):
    st.warning(f"Document folder not found: {doc_folder}")
else:
    for filename in os.listdir(doc_folder):
        file_path = os.path.join(doc_folder, filename)
        try:
            if filename.lower().endswith(".pdf"):
                text = extract_text_from_pdf(file_path)
                if text:
                    corpus.append(text)
            elif filename.lower().endswith((".png", ".jpg", ".jpeg")):
                text = extract_text_from_image(file_path)
                if text:
                    corpus.append(text)
        except Exception as e:
            st.error(f"Failed to process {filename}: {e}")

if not corpus:
    st.info("No documents loaded. Please add PDFs or images to the 'docs' folder.")

# User query
query = st.text_input("Ask your question:")

if st.button("Get Answer") and query.strip():
    if corpus:
        with st.spinner("Generating answer..."):
            answer = rag_query(corpus, query)
            st.markdown("**Answer:**")
            st.write(answer)
    else:
        st.warning("No documents available to answer your question.")
