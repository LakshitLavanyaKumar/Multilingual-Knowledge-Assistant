#!/usr/bin/env python3
"""
Demo script to showcase the RAG-GAN system capabilities.
"""
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ingest.dataset_loader import create_sample_data
from retriever.dpr_retriever import DPRRetriever
from retriever.retriever_base import RetrieverConfig
from generator.rag_generator import RAGGenerator
from generator.generator_base import GeneratorConfig
from serve.orchestrator import RAGOrchestrator


def create_demo_system():
    """Create a working demo system with sample data."""
    
    print("🚀 Creating RAG-GAN Demo System...")
    
    # 1. Create sample data
    print("📊 Generating sample data...")
    sample_data = create_sample_data(n_samples=50)
    print(f"Created {len(sample_data)} sample passages")
    
    # 2. Setup retriever
    print("🔍 Setting up retriever...")
    retriever_config = RetrieverConfig(
        embedding_dim=768,
        batch_size=8,  # Smaller for demo
        epochs=1,      # Quick training
        max_seq_len_passage=128
    )
    
    retriever = DPRRetriever(retriever_config)
    
    # Note: In real setup, you'd train the retriever
    # For demo, we'll use a mock that returns sample data
    class MockRetriever:
        def __init__(self, data):
            self.data = data
        
        def retrieve(self, query, top_k, language):
            # Simple keyword matching for demo
            results = []
            for item in self.data:
                if any(word.lower() in item['passage'].lower() 
                      for word in query.lower().split()):
                    item['retrieval_score'] = 0.85
                    item['rank'] = len(results) + 1
                    results.append(item.copy())
                    if len(results) >= top_k:
                        break
            
            # Fill with random items if needed
            while len(results) < top_k and len(results) < len(self.data):
                for item in self.data:
                    if item not in results:
                        item['retrieval_score'] = 0.5
                        item['rank'] = len(results) + 1
                        results.append(item.copy())
                        break
            
            return results[:top_k]
        
        def get_index_size(self):
            return len(self.data)
    
    mock_retriever = MockRetriever(sample_data)
    
    # 3. Setup generator
    print("🤖 Setting up generator...")
    generator_config = GeneratorConfig(
        model_name="google/mt5-small",  # Lightweight for demo
        max_context_tokens=512,
        max_generation_length=128,
        temperature=0.0
    )
    
    # Mock generator for demo
    class MockGenerator:
        def generate(self, query, passages, language, **kwargs):
            if passages:
                top_passage = passages[0]
                answer = f"Based on the retrieved information: {top_passage['passage'][:100]}..."
            else:
                answer = "I couldn't find relevant information for your query."
            return answer
        
        def get_model_info(self):
            return {"model_name": "mock-generator", "type": "demo"}
    
    mock_generator = MockGenerator()
    
    # 4. Create orchestrator
    print("🎯 Creating orchestrator...")
    orchestrator = RAGOrchestrator(
        retriever=mock_retriever,
        generator=mock_generator,
        cache_enabled=True
    )
    
    return orchestrator


def run_demo_queries(orchestrator):
    """Run sample queries to demonstrate the system."""
    
    print("\n" + "="*60)
    print("🎮 Running Demo Queries")
    print("="*60)
    
    demo_queries = [
        ("What is PM-KISAN scheme?", "en"),
        ("How to apply for passport?", "en"),
        ("Education loan eligibility", "en"),
        ("पीएम किसान योजना क्या है?", "hi"),
        ("শিক্ষা ঋণের যোগ্যতা", "bn")
    ]
    
    for i, (query, language) in enumerate(demo_queries, 1):
        print(f"\n--- Query {i} ---")
        print(f"Query: {query}")
        print(f"Language: {language}")
        
        # Get answer
        result = orchestrator.answer_query(
            query=query,
            language=language,
            top_k=3
        )
        
        print(f"Answer: {result['answer'][:200]}...")
        print(f"Retrieved {len(result['passages'])} passages")
        print(f"Time: {result['metadata']['total_time']:.3f}s")
        
        # Show top passage
        if result['passages']:
            top_passage = result['passages'][0]
            print(f"Top passage (score: {top_passage['retrieval_score']:.3f}): {top_passage['passage'][:100]}...")


def show_system_info(orchestrator):
    """Display system information."""
    
    print("\n" + "="*60)
    print("⚙️ System Information")
    print("="*60)
    
    # Health check
    health = orchestrator.health_check()
    print(f"Status: {health['status']}")
    
    # System info
    info = orchestrator.get_system_info()
    print(f"Retriever: {info['retriever']['type']}")
    print(f"Index size: {info['retriever']['index_size']}")
    print(f"Generator: {info['generator']['type']}")
    print(f"Cache enabled: {info['cache']['enabled']}")


def main():
    """Main demo function."""
    
    print("🌟 Welcome to RAG-GAN Multilingual Assistant Demo!")
    print("This demo showcases the system capabilities with sample data.")
    print()
    
    try:
        # Create demo system
        orchestrator = create_demo_system()
        
        # Show system info
        show_system_info(orchestrator)
        
        # Run demo queries
        run_demo_queries(orchestrator)
        
        print("\n" + "="*60)
        print("✅ Demo completed successfully!")
        print("="*60)
        print("\nNext steps:")
        print("1. Train with real data: python scripts/train_retriever.py")
        print("2. Launch Streamlit: streamlit run src/serve/streamlit_app.py")
        print("3. Launch API: uvicorn src.serve.api:app")
        print()
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        print("This is expected if dependencies are not fully installed.")
        print("Please install requirements: pip install -r requirements.txt")


if __name__ == "__main__":
    main()