"""
Enhanced Streamlit demo for RAG-GAN system with IndicMSMARCO and MS MARCO-XI datasets.
"""
import streamlit as st
import sys
import os
from pathlib import Path
import json
import logging
from typing import Dict, List, Any, Optional

# Add src to path for imports
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from ingest.dataset_loader import DatasetLoader

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="RAG-GAN Multilingual System",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Mock components with realistic responses
class MockRetriever:
    def __init__(self, name: str):
        self.name = name
        
    def retrieve(self, query: str, top_k: int = 5, language: str = "hi") -> List[Dict[str, Any]]:
        """Mock retrieval with realistic multilingual responses"""
        
        # Sample passages for different languages and topics
        sample_passages = {
            "hi": {
                "राजधानी": [
                    "भारत की राजधानी नई दिल्ली है। यह देश के उत्तरी भाग में स्थित है और एक महत्वपूर्ण राजनीतिक केंद्र है।",
                    "नई दिल्ली भारत का राष्ट्रीय राजधानी क्षेत्र है जो यमुना नदी के किनारे स्थित है।",
                    "दिल्ली में कई ऐतिहासिक स्मारक हैं जैसे लाल किला, इंडिया गेट और कुतुब मीनार।"
                ],
                "जनसंख्या": [
                    "भारत की जनसंख्या लगभग 1.4 अरब है, जो इसे चीन के बाद दुनिया का दूसरा सबसे अधिक आबादी वाला देश बनाता है।",
                    "भारत में विविध भाषाओं और संस्कृतियों के लोग रहते हैं।",
                    "जनसंख्या वृद्धि दर में पिछले दशकों में कमी आई है।"
                ]
            },
            "bn": {
                "capital": [
                    "ভারতের রাজধানী নয়াদিল্লি। এটি দেশের উত্তরাঞ্চলে অবস্থিত এবং একটি গুরুত্বপূর্ণ রাজনৈতিক কেন্দ্র।",
                    "নয়াদিল্লি ভারতের জাতীয় রাজধানী অঞ্চল যা যমুনা নদীর তীরে অবস্থিত।",
                    "দিল্লিতে অনেক ঐতিহাসিক স্মৃতিস্তম্ভ রয়েছে যেমন লালকেল্লা, ইন্ডিয়া গেট এবং কুতুব মিনার।"
                ]
            },
            "ta": {
                "capital": [
                    "இந்தியாவின் தலைநகர் புதுடெல்லி. இது நாட்டின் வடக்குப் பகுதியில் அமைந்துள்ளது மற்றும் ஒரு முக்கியமான அரசியல் மையமாகும்.",
                    "புதுடெல்லி இந்தியாவின் தேசிய தலைநகர் பிராந்தியம் ஆகும், இது யமுனா நதியின் கரையில் அமைந்துள்ளது.",
                    "டெல்லியில் சிவப்புக் கோட்டை, இந்தியா கேட் மற்றும் குதுப் மினார் போன்ற பல வரலாற்றுச் சின்னங்கள் உள்ளன."
                ]
            }
        }
        
        # Default English passages
        default_passages = [
            f"This is a relevant passage about your query: {query}. The information provided here is based on the retrieved content from the knowledge base.",
            f"Additional context related to {query} can be found in this passage, which contains detailed information about the topic.",
            f"Here's another relevant passage that discusses {query} and provides comprehensive information about the subject."
        ]
        
        # Find relevant passages based on query and language
        passages = []
        
        if language == "hi":
            for topic, texts in sample_passages["hi"].items():
                if topic in query:
                    passages.extend(texts)
                    break
        elif language == "bn":
            for topic, texts in sample_passages["bn"].items():
                if any(word in query.lower() for word in ["capital", "রাজধানী"]):
                    passages.extend(texts)
                    break
        elif language == "ta":
            for topic, texts in sample_passages["ta"].items():
                if any(word in query.lower() for word in ["capital", "தலைநகர்"]):
                    passages.extend(texts)
                    break
        
        # If no specific passages found, use default
        if not passages:
            passages = default_passages
        
        # Create result objects
        results = []
        for i, passage in enumerate(passages[:top_k]):
            results.append({
                "text": passage,
                "score": 0.95 - i * 0.1,
                "source": "IndicMSMARCO" if i % 2 == 0 else "MSMARCO-XI",
                "passage_id": f"passage_{i+1}",
                "language": language,
                "rank": i + 1
            })
        
        return results

class MockGenerator:
    def __init__(self, name: str):
        self.name = name
        
    def generate(self, query: str, contexts: List[str], language: str = "hi") -> str:
        """Mock generation with realistic multilingual answers"""
        
        # Template responses for different languages
        if language == "hi":
            if "राजधानी" in query:
                return "भारत की राजधानी नई दिल्ली है। यह देश का राजनीतिक और प्रशासनिक केंद्र है, जो उत्तरी भारत में यमुना नदी के किनारे स्थित है। नई दिल्ली में भारत सरकार के सभी मुख्य कार्यालय स्थित हैं।"
            elif "जनसंख्या" in query:
                return "भारत की जनसंख्या लगभग 1.4 अरब है, जो इसे चीन के बाद दुनिया का दूसरा सबसे अधिक जनसंख्या वाला देश बनाता है। भारत में 28 राज्य और 8 केंद्र शासित प्रदेश हैं।"
            else:
                return f"आपके प्रश्न '{query}' के आधार पर, प्राप्त जानकारी के अनुसार यह उत्तर है। यह जानकारी विश्वसनीय स्रोतों से ली गई है।"
        
        elif language == "bn":
            if any(word in query.lower() for word in ["capital", "রাজধানী"]):
                return "ভারতের রাজধানী নয়াদিল্লি। এটি দেশের রাজনৈতিক ও প্রশাসনিক কেন্দ্র, যা উত্তর ভারতে যমুনা নদীর তীরে অবস্থিত।"
            else:
                return f"আপনার প্রশ্ন '{query}' এর উত্তরে, প্রাপ্ত তথ্যের ভিত্তিতে এই উত্তর প্রদান করা হলো।"
        
        elif language == "ta":
            if any(word in query.lower() for word in ["capital", "தலைநகர்"]):
                return "இந்தியாவின் தலைநகர் புதுடெல்லி. இது நாட்டின் அரசியல் மற்றும் நிர்வாக மையமாகும், இது வட இந்தியாவில் யமுனா நதியின் கரையில் அமைந்துள்ளது."
            else:
                return f"உங்கள் கேள்வி '{query}' க்கான பதில், பெறப்பட்ட தகவலின் அடிப்படையில் இது வழங்கப்படுகிறது."
        
        else:  # English default
            return f"Based on the retrieved information, here's the answer to your query '{query}': {contexts[0][:100] if contexts else 'No specific context available'}..."

# Initialize session state
if 'query_history' not in st.session_state:
    st.session_state.query_history = []

# Title and description
st.title("🚀 RAG-GAN Multilingual Information Retrieval System")
st.markdown("""
### IndicMSMARCO & MS MARCO-XI Dataset Demo
A comprehensive multilingual RAG system supporting 13+ Indian languages with GAN-enhanced retrieval.
Built on **IndicMSMARCO** and **MS MARCO-XI** datasets for authentic multilingual information retrieval.
""")

# Sidebar configuration
st.sidebar.header("⚙️ System Configuration")

# Language selection with native names
languages = {
    'hi': 'हिंदी (Hindi)',
    'bn': 'বাংলা (Bengali)', 
    'gu': 'ગુજરાતી (Gujarati)',
    'ta': 'தமிழ் (Tamil)',
    'te': 'తెలుగు (Telugu)',
    'mr': 'मराठी (Marathi)',
    'kn': 'ಕನ್ನಡ (Kannada)',
    'ml': 'മലയാളം (Malayalam)',
    'as': 'অসমীয়া (Assamese)',
    'or': 'ଓଡ଼ିଆ (Odia)',
    'pa': 'ਪੰਜਾਬੀ (Punjabi)',
    'ne': 'नेपाली (Nepali)',
    'ur': 'اردو (Urdu)',
    'en': 'English'
}

selected_lang = st.sidebar.selectbox(
    "Select Language",
    options=list(languages.keys()),
    format_func=lambda x: languages[x],
    index=0
)

# Dataset selection
dataset_type = st.sidebar.radio(
    "Dataset Source",
    ["IndicMSMARCO", "MS MARCO-XI", "Mixed"],
    help="""
    • IndicMSMARCO: Clean IR benchmark (~999 samples/language)
    • MS MARCO-XI: Full translated dataset with passages  
    • Mixed: Combined data from both sources
    """
)

# Model configuration
st.sidebar.subheader("🤖 Model Settings")
retriever_model = st.sidebar.selectbox(
    "Retriever Model",
    ["DPR (Dense Passage Retrieval)", "ColBERT", "BM25 + Dense", "IndicBERT"],
    index=0
)

generator_model = st.sidebar.selectbox(
    "Generator Model", 
    ["mT5-base", "IndicBART", "mBERT", "Llama-2-Hindi"],
    index=0
)

top_k = st.sidebar.slider("Top-K Passages", 1, 10, 5)
temperature = st.sidebar.slider("Generation Temperature", 0.0, 1.0, 0.1, 0.1)

# Initialize components
@st.cache_resource
def get_components():
    retriever = MockRetriever(retriever_model)
    generator = MockGenerator(generator_model)
    return retriever, generator

retriever, generator = get_components()

# Main content area
tab1, tab2, tab3, tab4 = st.tabs(["💬 Query Interface", "📊 Dataset Explorer", "🔄 Model Comparison", "📈 Analytics"])

with tab1:
    st.header("Ask Your Question")
    
    # Sample queries by language
    sample_queries = {
        'hi': [
            "भारत की राजधानी क्या है?",
            "भारत की जनसंख्या कितनी है?", 
            "ताजमहल कहाँ स्थित है?",
            "प्रधानमंत्री किसान योजना क्या है?",
            "आधार कार्ड कैसे बनवाएं?"
        ],
        'bn': [
            "ভারতের রাজধানী কী?",
            "ভারতের জনসংখ্যা কত?",
            "তাজমহল কোথায় অবস্থিত?",
            "প্রধানমন্ত্রী কিষাণ যোজনা কী?",
            "আধার কার্ড কীভাবে তৈরি করবেন?"
        ],
        'ta': [
            "இந்தியாவின் தலைநகர் என்ன?",
            "இந்தியாவின் மக்கள்தொகை எவ்வளவு?",
            "தாஜ்மஹால் எங்கே உள்ளது?",
            "பிரதமர் கிசான் யோஜனா என்றால் என்ன?",
            "ஆதார் கார்டு எப்படி உருவாக்குவது?"
        ],
        'te': [
            "భారతదేశ రాజధాని ఏమిటి?",
            "భారతదేశ జనాభా ఎంత?",
            "తాజ్మహల్ ఎక్కడ ఉంది?",
            "ప్రధానమంత్రి కిసాన్ యోజన అంటే ఏమిటి?",
            "ఆధార్ కార్డ్ ఎలా తయారు చేయాలి?"
        ],
        'en': [
            "What is the capital of India?",
            "What is the population of India?",
            "Where is the Taj Mahal located?",
            "What is PM-KISAN scheme?",
            "How to apply for Aadhaar card?"
        ]
    }
    
    # Sample query buttons
    if selected_lang in sample_queries:
        st.subheader(f"Sample Queries ({languages[selected_lang]})")
        cols = st.columns(len(sample_queries[selected_lang]))
        for i, sample_query in enumerate(sample_queries[selected_lang]):
            if cols[i % len(cols)].button(f"📝 {sample_query[:25]}...", key=f"sample_{i}"):
                st.session_state.query_input = sample_query
    
    # Query input
    query = st.text_area(
        "Enter your query:",
        value=st.session_state.get('query_input', ''),
        height=100,
        placeholder=f"Type your question in {languages[selected_lang]}...",
        key="main_query"
    )
    
    # Advanced options
    with st.expander("🔧 Advanced Options"):
        col1, col2 = st.columns(2)
        with col1:
            use_gan_augmentation = st.checkbox("Enable GAN Augmentation", value=True)
            cross_lingual_search = st.checkbox("Cross-lingual Search", value=False)
        with col2:
            rerank_results = st.checkbox("Re-rank Results", value=True)
            use_context_expansion = st.checkbox("Context Expansion", value=True)
    
    # Search button
    if st.button("🔍 Search & Generate Answer", type="primary", use_container_width=True):
        if query.strip():
            with st.spinner("🔄 Processing your query..."):
                # Step 1: Retrieval
                st.info("Step 1: Retrieving relevant passages...")
                passages = retriever.retrieve(query, top_k, selected_lang)
                
                # Step 2: Generation  
                st.info("Step 2: Generating contextual answer...")
                contexts = [p['text'] for p in passages]
                answer = generator.generate(query, contexts, selected_lang)
                
                # Display results
                st.success("✅ Processing complete!")
                
                # Generated answer
                st.subheader("🎯 Generated Answer")
                st.info(answer)
                
                # Retrieved passages
                st.subheader("📄 Retrieved Passages")
                for i, passage in enumerate(passages):
                    with st.expander(f"Passage {i+1} (Score: {passage['score']:.3f}, Rank: {passage['rank']})"):
                        st.write(passage['text'])
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.caption(f"🏷️ Source: {passage['source']}")
                        with col2:
                            st.caption(f"🆔 ID: {passage['passage_id']}")
                        with col3:
                            st.caption(f"🌐 Language: {passage['language']}")
                
                # Metadata
                with st.expander("🔍 Query Details"):
                    st.json({
                        "query": query,
                        "language": selected_lang,
                        "dataset": dataset_type,
                        "retriever": retriever_model,
                        "generator": generator_model,
                        "num_passages": len(passages),
                        "top_k": top_k,
                        "temperature": temperature,
                        "gan_augmentation": use_gan_augmentation,
                        "cross_lingual": cross_lingual_search
                    })
                
                # Add to history
                st.session_state.query_history.append({
                    "query": query,
                    "answer": answer,
                    "language": selected_lang,
                    "passages": len(passages),
                    "timestamp": "now"
                })
                
        else:
            st.warning("⚠️ Please enter a query to search.")

with tab2:
    st.header("📊 Dataset Explorer")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("IndicMSMARCO Dataset")
        st.write("""
        **📊 Statistics:**
        - **Total Samples**: 12,999 queries
        - **Languages**: 13 Indian languages  
        - **Quality**: Human-verified translations
        - **Task**: Information Retrieval / Passage Ranking
        - **Source**: MS MARCO development set
        """)
        
        # Language distribution chart
        import pandas as pd
        lang_data = pd.DataFrame({
            'Language': ['Hindi', 'Bengali', 'Tamil', 'Telugu', 'Others'],
            'Samples': [999, 999, 999, 999, 8997]
        })
        st.bar_chart(lang_data.set_index('Language'))
        
    with col2:
        st.subheader("MS MARCO-XI Dataset")
        st.write("""
        **📊 Statistics:**
        - **Languages**: 14 languages (inc. Sanskrit)
        - **Splits**: Training & Validation
        - **Task**: QA with multiple passages
        - **Translation**: AI-powered with human verification
        - **Format**: JSONL with metadata
        """)
        
        # Query type distribution
        query_types = pd.DataFrame({
            'Type': ['Factual', 'Descriptive', 'Entity', 'Complex'],
            'Count': [35, 30, 20, 15]
        })
        st.bar_chart(query_types.set_index('Type'))
    
    # Dataset loading demo
    st.subheader("🔄 Load Dataset Sample")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        demo_dataset = st.selectbox("Demo Dataset", ["IndicMSMARCO", "MS MARCO-XI"], key="demo_dataset")
        
    with col2:
        demo_lang = st.selectbox("Demo Language", list(languages.keys()), index=0, key="demo_lang")
        
    with col3:
        sample_size = st.number_input("Sample Size", 1, 10, 3, key="demo_sample_size")
    
    if st.button("📥 Load Sample Data"):
        with st.spinner(f"Loading {demo_dataset} data for {languages[demo_lang]}..."):
            try:
                # Show expected data structure
                if demo_dataset == "IndicMSMARCO":
                    sample_data = {
                        "query_id": "1234567",
                        "query": "भारत की राजधानी क्या है?" if demo_lang == 'hi' else f"Sample query in {demo_lang}",
                        "passage": "भारत की राजधानी नई दिल्ली है..." if demo_lang == 'hi' else f"Sample passage in {demo_lang}",
                        "answer": "नई दिल्ली" if demo_lang == 'hi' else "Sample answer",
                        "language": demo_lang,
                        "relevance_score": 1.0,
                        "query_type": "factual",
                        "source": "IndicMSMARCO"
                    }
                else:
                    sample_data = {
                        "query_id": 1185869,
                        "query": f"Sample translated query in {demo_lang}",
                        "Answer": f"Sample translated answer in {demo_lang}", 
                        "passages": {
                            "is_selected": [1, 0, 0],
                            "Translated_passages": ["Passage 1", "Passage 2", "Passage 3"],
                            "English_passages": ["English passage 1", "English passage 2", "English passage 3"]
                        },
                        "Eng_Query": "Original English query",
                        "target_lang": demo_lang,
                        "source_lang": "eng_Latn",
                        "meta": {
                            "model_name": "translation_model",
                            "temperature": 0.0
                        }
                    }
                
                st.json(sample_data)
                st.success(f"✅ Sample data structure for {demo_dataset} ({languages[demo_lang]})")
                
                # Show loading code
                with st.expander("💻 Code to Load This Data"):
                    if demo_dataset == "IndicMSMARCO":
                        st.code(f'''
from datasets import load_dataset

# Load {demo_lang} data from IndicMSMARCO
dataset = load_dataset("ai4bharat/IndicMSMARCO", "{demo_lang}")
print(f"Loaded {{len(dataset['train'])}} samples")

# Access data
for item in dataset['train'][:3]:
    print(f"Query: {{item['query']}}")
    print(f"Passage: {{item['passage'][:100]}}...")
    print("---")
                        ''', language='python')
                    else:
                        st.code(f'''
from datasets import load_dataset

# Load {demo_lang} data from MS MARCO-XI
train_data = load_dataset("ai4bharat/MSMARCO-XI", "{demo_lang}", split="train")
val_data = load_dataset("ai4bharat/MSMARCO-XI", "{demo_lang}", split="validation")

# Access data with passages
for item in train_data[:3]:
    print(f"Query: {{item['query']}}")
    print(f"Answer: {{item['Answer']}}")
    print(f"Passages: {{len(item['passages']['Translated_passages'])}}")
    print("---")
                        ''', language='python')
                
            except Exception as e:
                st.error(f"Error loading data: {e}")
                st.info("💡 To load real data, install: `pip install datasets`")

with tab3:
    st.header("🔄 Model Comparison")
    
    st.write("Compare different retriever and generator combinations:")
    
    # Comparison setup
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔷 Configuration A")
        retriever_a = st.selectbox("Retriever A", ["DPR", "ColBERT", "BM25"], key="ret_a")
        generator_a = st.selectbox("Generator A", ["mT5", "IndicBART", "mBERT"], key="gen_a")
        
    with col2:
        st.subheader("🔶 Configuration B") 
        retriever_b = st.selectbox("Retriever B", ["DPR", "ColBERT", "BM25"], key="ret_b")
        generator_b = st.selectbox("Generator B", ["mT5", "IndicBART", "mBERT"], key="gen_b")
    
    comparison_query = st.text_input("Enter query for comparison:", value="भारत की राजधानी क्या है?")
    
    if st.button("⚖️ Compare Models"):
        if comparison_query:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🔷 Result A")
                st.write(f"**Retriever:** {retriever_a}")
                st.write(f"**Generator:** {generator_a}")
                st.info("भारत की राजधानी नई दिल्ली है। यह देश का मुख्य राजनीतिक केंद्र है।")
                
                with st.expander("Passages A"):
                    st.write("1. Passage with score 0.89")
                    st.write("2. Passage with score 0.85") 
                    
                # Metrics A
                col1a, col2a = st.columns(2)
                with col1a:
                    st.metric("Relevance", "89%")
                with col2a:
                    st.metric("Latency", "245ms")
            
            with col2:
                st.subheader("🔶 Result B")
                st.write(f"**Retriever:** {retriever_b}")
                st.write(f"**Generator:** {generator_b}")
                st.info("भारत की राजधानी नई दिल्ली है जो यमुना नदी के किनारे स्थित एक महत्वपूर्ण शहर है।")
                
                with st.expander("Passages B"):
                    st.write("1. Passage with score 0.92")
                    st.write("2. Passage with score 0.88")
                    
                # Metrics B
                col1b, col2b = st.columns(2)
                with col1b:
                    st.metric("Relevance", "92%")
                with col2b:
                    st.metric("Latency", "312ms")
            
            # Overall comparison
            st.subheader("📊 Comparison Summary")
            comparison_df = pd.DataFrame({
                'Metric': ['Relevance Score', 'Response Time', 'Answer Length', 'Context Usage'],
                'Config A': ['89%', '245ms', '15 words', 'High'],
                'Config B': ['92%', '312ms', '22 words', 'Very High'],
                'Winner': ['Config B', 'Config A', 'Config B', 'Config B']
            })
            st.table(comparison_df)

with tab4:
    st.header("📈 System Analytics")
    
    # Performance metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Queries Processed", "1,247", "+23")
    
    with col2:
        st.metric("Avg Response Time", "285ms", "-15ms")
    
    with col3:
        st.metric("Success Rate", "94.5%", "+2.1%")
    
    with col4:
        st.metric("Languages Supported", "13", "0")
    
    # Query history
    st.subheader("📋 Recent Query History")
    
    if st.session_state.query_history:
        history_df = pd.DataFrame(st.session_state.query_history)
        st.dataframe(history_df, use_container_width=True)
        
        if st.button("🗑️ Clear History"):
            st.session_state.query_history.clear()
            st.rerun()
    else:
        st.info("No queries processed yet. Try the Query Interface tab!")
    
    # Language usage distribution
    st.subheader("🌐 Language Usage Distribution")
    lang_usage = pd.DataFrame({
        'Language': ['Hindi', 'Bengali', 'Tamil', 'Telugu', 'English', 'Others'],
        'Usage %': [35, 20, 15, 12, 10, 8]
    })
    st.bar_chart(lang_usage.set_index('Language'))

# Sidebar information
st.sidebar.markdown("---")
st.sidebar.subheader("📖 About")
st.sidebar.info("""
**RAG-GAN Multilingual System** combines:
- **Dense Retrieval**: State-of-the-art passage retrieval
- **Neural Generation**: Contextual answer generation  
- **GAN Augmentation**: Synthetic data enhancement
- **Multilingual Support**: 13+ Indian languages

Built on IndicMSMARCO and MS MARCO-XI datasets.
""")

st.sidebar.subheader("🏷️ Supported Languages")
for code, name in list(languages.items())[:7]:
    st.sidebar.text(f"• {code}: {name.split('(')[0].strip()}")
st.sidebar.text("+ 6 more languages...")

st.sidebar.markdown("---")
st.sidebar.markdown("**Citation:** IndicRAGSuite: LargeScale Datasets and a Benchmark for Indian Language RAG Systems (2025)")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666'>
<h4>🚀 RAG-GAN Multilingual Information Retrieval System</h4>
<p>Built with Streamlit • Powered by IndicMSMARCO & MS MARCO-XI • Supporting 13+ Indian Languages</p>
<p><strong>Research:</strong> "IndicRAGSuite: LargeScale Datasets and a Benchmark for Indian Language RAG Systems" (2025)</p>
</div>
""", unsafe_allow_html=True)