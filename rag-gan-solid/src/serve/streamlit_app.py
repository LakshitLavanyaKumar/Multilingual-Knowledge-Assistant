"""
Streamlit demo application for RAG-GAN system.
"""
import streamlit as st
import json
import time
import pandas as pd
from typing import Dict, Any, List, Optional
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def init_session_state():
    """Initialize Streamlit session state variables."""
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    
    if 'orchestrator' not in st.session_state:
        st.session_state.orchestrator = None
    
    if 'baseline_orchestrator' not in st.session_state:
        st.session_state.baseline_orchestrator = None


def load_sample_data() -> List[Dict[str, Any]]:
    """Load sample data for demonstration."""
    return [
        {
            "id": "sample_1",
            "query": "What are the eligibility criteria for PM-KISAN scheme?",
            "passage": "The PM-KISAN scheme provides income support to all landholding farmer families. Eligible farmers include small and marginal farmers who own cultivable land. The scheme excludes institutional landholders and farmers who are income tax payees.",
            "answer": "PM-KISAN scheme is for landholding farmer families, especially small and marginal farmers with cultivable land, excluding institutional landholders and income tax payees.",
            "language": "en",
            "source": "sample"
        },
        {
            "id": "sample_2", 
            "query": "पीएम किसान योजना के लिए पात्रता क्या है?",
            "passage": "पीएम-किसान योजना सभी भूमिधारक किसान परिवारों को आय सहायता प्रदान करती है। पात्र किसानों में छोटे और सीमांत किसान शामिल हैं जो खेती योग्य भूमि के मालिक हैं।",
            "answer": "पीएम-किसान योजना भूमिधारक किसान परिवारों के लिए है, विशेषकर छोटे और सीमांत किसान जिनके पास खेती योग्य भूमि है।",
            "language": "hi",
            "source": "sample"
        }
    ]


def create_mock_orchestrator():
    """Create a mock orchestrator for demonstration."""
    
    class MockRetriever:
        def retrieve(self, query: str, top_k: int, language: str):
            sample_data = load_sample_data()
            # Simple keyword matching for demo
            results = []
            for item in sample_data:
                if query.lower() in item['passage'].lower() or query.lower() in item['query'].lower():
                    item['retrieval_score'] = 0.85
                    item['rank'] = len(results) + 1
                    results.append(item)
            
            # Add some additional dummy results
            if len(results) < top_k:
                for i in range(len(results), top_k):
                    results.append({
                        "id": f"dummy_{i}",
                        "passage": f"Sample passage {i+1} for demonstration purposes.",
                        "retrieval_score": 0.5 - i * 0.1,
                        "rank": i + 1,
                        "language": language,
                        "source": "dummy"
                    })
            
            return results[:top_k]
        
        def get_index_size(self):
            return 1000
    
    class MockGenerator:
        def generate(self, query: str, passages: List[Dict], language: str, **kwargs):
            # Simple template-based generation for demo
            top_passage = passages[0] if passages else {}
            answer = f"Based on the retrieved information, here's what I found: {top_passage.get('passage', 'No relevant information found')}. This answers your question about: {query}"
            return answer
        
        def get_model_info(self):
            return {
                "model_name": "mock-generator",
                "type": "demonstration"
            }
    
    # Import the orchestrator
    try:
        from ..serve.orchestrator import RAGOrchestrator
        return RAGOrchestrator(MockRetriever(), MockGenerator())
    except ImportError:
        # Fallback if imports don't work
        return None


def display_query_interface():
    """Display the main query interface."""
    st.header("🤖 RAG-GAN Multilingual Assistant")
    
    # Language selection
    col1, col2 = st.columns([2, 1])
    
    with col1:
        query = st.text_input(
            "Enter your question:",
            placeholder="Type your question in any supported language...",
            help="Ask questions about government schemes, policies, or any topic in the knowledge base."
        )
    
    with col2:
        language = st.selectbox(
            "Language:",
            options=["auto", "en", "hi", "bn", "te", "ta", "mr", "gu", "kn", "ml", "pa", "as", "or", "ur"],
            index=0,
            help="Select language or use 'auto' for automatic detection"
        )
    
    # Advanced settings
    with st.expander("Advanced Settings"):
        col1, col2, col3 = st.columns(3)
        
        with col1:
            top_k = st.slider("Number of passages to retrieve:", 1, 20, 5)
        
        with col2:
            temperature = st.slider("Generation temperature:", 0.0, 1.0, 0.0, 0.1)
        
        with col3:
            max_length = st.slider("Max answer length:", 50, 500, 256)
    
    # Query button
    if st.button("🔍 Search & Generate Answer", type="primary"):
        if query.strip():
            process_query(query, language, top_k, temperature, max_length)
        else:
            st.warning("Please enter a question.")


def process_query(query: str, language: str, top_k: int, temperature: float, max_length: int):
    """Process a user query and display results."""
    
    if st.session_state.orchestrator is None:
        st.session_state.orchestrator = create_mock_orchestrator()
    
    if st.session_state.orchestrator is None:
        st.error("Failed to initialize the RAG system. Please check the setup.")
        return
    
    # Show loading spinner
    with st.spinner("Processing your query..."):
        try:
            # Get answer from orchestrator
            result = st.session_state.orchestrator.answer_query(
                query=query,
                language=language if language != "auto" else "en",
                top_k=top_k,
                gen_kwargs={
                    "temperature": temperature,
                    "max_length": max_length
                }
            )
            
            # Add to history
            st.session_state.query_history.append(result)
            
            # Display results
            display_results(result)
            
        except Exception as e:
            st.error(f"Error processing query: {str(e)}")
            logger.error(f"Query processing error: {e}")


def display_results(result: Dict[str, Any]):
    """Display query results."""
    
    # Answer section
    st.subheader("📝 Generated Answer")
    st.write(result["answer"])
    
    # Metadata
    metadata = result.get("metadata", {})
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Retrieval Time", f"{metadata.get('retrieval_time', 0):.3f}s")
    
    with col2:
        st.metric("Generation Time", f"{metadata.get('generation_time', 0):.3f}s")
    
    with col3:
        st.metric("Total Time", f"{metadata.get('total_time', 0):.3f}s")
    
    # Retrieved passages
    st.subheader("📚 Retrieved Passages")
    
    passages = result.get("passages", [])
    if passages:
        for i, passage in enumerate(passages):
            with st.expander(f"Passage {i+1} (Score: {passage.get('retrieval_score', 0):.3f})"):
                st.write(passage.get('passage', ''))
                
                # Passage metadata
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.caption(f"ID: {passage.get('id', 'N/A')}")
                with col2:
                    st.caption(f"Language: {passage.get('language', 'N/A')}")
                with col3:
                    st.caption(f"Source: {passage.get('source', 'N/A')}")
    else:
        st.info("No relevant passages found.")


def display_comparison_mode():
    """Display comparison between baseline and augmented retrievers."""
    
    st.header("🔄 Baseline vs Augmented Comparison")
    
    st.info("This mode compares results between baseline retriever and GAN-augmented retriever.")
    
    query = st.text_input("Enter query for comparison:", key="comparison_query")
    language = st.selectbox("Language:", ["en", "hi", "bn", "as", "or"], key="comparison_lang")
    
    if st.button("Compare Results"):
        if query.strip():
            # Mock comparison for demonstration
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🔷 Baseline Retriever")
                st.write("**Answer:** This is the baseline answer using the original retriever.")
                
                with st.expander("Baseline Passages"):
                    st.write("1. Baseline passage 1 (Score: 0.72)")
                    st.write("2. Baseline passage 2 (Score: 0.68)")
            
            with col2:
                st.subheader("🔶 Augmented Retriever")
                st.write("**Answer:** This is the improved answer using GAN-augmented retriever.")
                
                with st.expander("Augmented Passages"):
                    st.write("1. Augmented passage 1 (Score: 0.89)")
                    st.write("2. Augmented passage 2 (Score: 0.85)")
            
            # Comparison metrics
            st.subheader("📊 Comparison Metrics")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Passage Overlap", "40%")
            
            with col2:
                st.metric("Score Improvement", "+0.15")
            
            with col3:
                st.metric("Answer Quality", "Better")


def display_query_history():
    """Display query history."""
    
    st.header("📋 Query History")
    
    if st.session_state.query_history:
        for i, result in enumerate(reversed(st.session_state.query_history)):
            with st.expander(f"Query {len(st.session_state.query_history) - i}: {result['query'][:50]}..."):
                st.write(f"**Language:** {result['language']}")
                st.write(f"**Answer:** {result['answer']}")
                
                metadata = result.get('metadata', {})
                st.write(f"**Time:** {metadata.get('total_time', 0):.3f}s")
                st.write(f"**Passages:** {metadata.get('num_passages', 0)}")
        
        if st.button("Clear History"):
            st.session_state.query_history.clear()
            st.rerun()
    else:
        st.info("No queries in history yet.")


def display_system_info():
    """Display system information and metrics."""
    
    st.header("⚙️ System Information")
    
    if st.session_state.orchestrator:
        try:
            health = st.session_state.orchestrator.health_check()
            system_info = st.session_state.orchestrator.get_system_info()
            
            # Health status
            if health["status"] == "healthy":
                st.success("✅ System Status: Healthy")
            else:
                st.error("❌ System Status: Unhealthy")
            
            # Component information
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🔍 Retriever")
                retriever_info = system_info.get("retriever", {})
                st.write(f"**Type:** {retriever_info.get('type', 'Unknown')}")
                st.write(f"**Index Size:** {retriever_info.get('index_size', 'Unknown')}")
            
            with col2:
                st.subheader("🤖 Generator")
                generator_info = system_info.get("generator", {})
                st.write(f"**Type:** {generator_info.get('type', 'Unknown')}")
                model_info = generator_info.get('info', {})
                st.write(f"**Model:** {model_info.get('model_name', 'Unknown')}")
            
            # Cache information
            st.subheader("💾 Cache")
            cache_info = system_info.get("cache", {})
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Cache Enabled", "✅" if cache_info.get('enabled') else "❌")
            
            with col2:
                st.metric("Cache Size", cache_info.get('size', 0))
            
            with col3:
                st.metric("Cache TTL", f"{cache_info.get('ttl', 0)}s")
            
        except Exception as e:
            st.error(f"Error getting system info: {e}")
    else:
        st.warning("System not initialized.")


def main():
    """Main Streamlit application."""
    
    # Page configuration
    st.set_page_config(
        page_title="RAG-GAN Multilingual Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Initialize session state
    init_session_state()
    
    # Sidebar navigation
    st.sidebar.title("🛠️ Navigation")
    
    page = st.sidebar.radio(
        "Choose a page:",
        [
            "🔍 Query Interface",
            "🔄 Comparison Mode", 
            "📋 Query History",
            "⚙️ System Info"
        ]
    )
    
    # Sample queries in sidebar
    st.sidebar.subheader("💡 Sample Queries")
    sample_queries = [
        "What is PM-KISAN scheme?",
        "How to apply for Aadhaar card?",
        "Education loan eligibility criteria",
        "Healthcare schemes for farmers",
        "Digital India initiatives"
    ]
    
    for query in sample_queries:
        if st.sidebar.button(query, key=f"sample_{query}"):
            st.session_state.sample_query = query
    
    # Display selected page
    if page == "🔍 Query Interface":
        display_query_interface()
    elif page == "🔄 Comparison Mode":
        display_comparison_mode()
    elif page == "📋 Query History":
        display_query_history()
    elif page == "⚙️ System Info":
        display_system_info()
    
    # Footer
    st.sidebar.markdown("---")
    st.sidebar.markdown("**RAG-GAN System** v1.0")
    st.sidebar.markdown("Built with Streamlit 🎈")


if __name__ == "__main__":
    main()