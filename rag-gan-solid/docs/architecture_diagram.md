# RAG-GAN Multilingual System - High-Level Architecture

## System Overview
```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         RAG-GAN MULTILINGUAL SYSTEM                            │
│                     (Retrieval-Augmented Generation with GAN)                  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

## 🏗️ Architecture Flow Diagram

```mermaid
graph TB
    %% User Interface Layer
    UI[🌐 Streamlit Demo App<br/>FastAPI Endpoints] --> ORCH[🎯 RAG Orchestrator]
    
    %% Core RAG Components
    ORCH --> RET[🔍 Retriever<br/>DPR/ColBERT + FAISS]
    ORCH --> GEN[🤖 Generator<br/>RAG + Synthetic Query]
    ORCH --> DISC[🎭 Discriminator<br/>Quality Filtering]
    
    %% Data Sources
    DS1[📊 IndicMSMARCO<br/>13 Languages] --> INGEST[📥 Data Ingestion<br/>Normalization]
    DS2[📊 MS MARCO-XI<br/>Multilingual] --> INGEST
    
    %% Tokenization & Embeddings
    INGEST --> TOK[🔤 Tokenizer Factory<br/>mBERT/IndicBERT/mT5]
    TOK --> EMB[🧮 Embeddings<br/>Vector Store]
    
    %% Vector Storage
    EMB --> FAISS[🗄️ FAISS Index<br/>Dense Retrieval]
    FAISS --> RET
    
    %% GAN Training Pipeline
    GEN --> GAN_GEN[🎲 GAN Generator<br/>Seq2Seq Synthetic Queries]
    DISC --> GAN_DISC[🔍 GAN Discriminator<br/>BERT-based Quality Filter]
    GAN_GEN --> AUG[⚡ Augmentation Manager<br/>Dataset Enhancement]
    GAN_DISC --> AUG
    
    %% Training & Evaluation
    AUG --> TRAIN[🏋️ Training Pipeline<br/>W&B Tracking]
    TRAIN --> EVAL[📈 Evaluation Framework<br/>Metrics & Benchmarks]
    
    %% Configuration & Deployment
    CONFIG[⚙️ Configuration System<br/>YAML/Environment] --> ORCH
    DOCKER[🐳 Docker Deployment<br/>Containerized Services] --> UI
    
    %% Styling
    classDef interface fill:#e1f5fe
    classDef core fill:#f3e5f5
    classDef data fill:#e8f5e8
    classDef storage fill:#fff3e0
    classDef training fill:#fce4ec
    classDef deployment fill:#f1f8e9
    
    class UI,ORCH interface
    class RET,GEN,DISC core
    class DS1,DS2,INGEST,TOK,EMB data
    class FAISS storage
    class GAN_GEN,GAN_DISC,AUG,TRAIN,EVAL training
    class CONFIG,DOCKER deployment
```

## 🏛️ System Architecture Layers

### 1. **Presentation Layer** 🌐
```
┌─────────────────────────────────────┐
│  🖥️  Streamlit Demo Interface      │
│  🔌  FastAPI REST Endpoints        │
│  📱  Interactive Query Interface   │
└─────────────────────────────────────┘
```

### 2. **Orchestration Layer** 🎯
```
┌─────────────────────────────────────┐
│  🎯  RAG Orchestrator               │
│  ├── Query Processing              │
│  ├── Component Coordination        │
│  ├── Response Generation           │
│  └── Multilingual Routing          │
└─────────────────────────────────────┘
```

### 3. **Core RAG Components** 🤖
```
┌─────────────────┬─────────────────┬─────────────────┐
│  🔍 RETRIEVER   │  🤖 GENERATOR   │  🎭 DISCRIMINATOR│
│                 │                 │                 │
│ • DPR Dense     │ • RAG Generator │ • Quality Filter│
│ • ColBERT       │ • Synthetic Gen │ • BERT-based    │
│ • FAISS Index   │ • Context Aware │ • Score Ranking │
│ • Multilingual  │ • 13 Languages  │ • GAN Training  │
└─────────────────┴─────────────────┴─────────────────┘
```

### 4. **Data Processing Pipeline** 📊
```
┌─────────────────────────────────────────────────────────────┐
│  📥 DATA INGESTION & PROCESSING                            │
│                                                             │
│  IndicMSMARCO ──┐                                          │
│  MS MARCO-XI ───┼──► Normalization ──► Tokenization ──┐   │
│  Custom Data ───┘                                      │   │
│                                                         │   │
│  ┌─────────────────────────────────────────────────────┘   │
│  │                                                         │
│  ▼                                                         │
│  🔤 TOKENIZER FACTORY                                      │
│  ├── mBERT (Multilingual)                                 │
│  ├── IndicBERT (Indic Languages)                          │
│  ├── mT5 (Generation)                                     │
│  └── Language-specific routing                            │
└─────────────────────────────────────────────────────────────┘
```

### 5. **Storage & Indexing Layer** 🗄️
```
┌─────────────────────────────────────┐
│  🗄️  VECTOR STORAGE                │
│                                     │
│  ┌─────────────────────────────────┐ │
│  │  FAISS Dense Index              │ │
│  │  ├── Query Embeddings          │ │
│  │  ├── Passage Embeddings        │ │
│  │  ├── Multilingual Support      │ │
│  │  └── Similarity Search         │ │
│  └─────────────────────────────────┘ │
└─────────────────────────────────────┘
```

### 6. **GAN Training & Augmentation** ⚡
```
┌─────────────────────────────────────────────────────────────┐
│  🎲 GAN TRAINING PIPELINE                                   │
│                                                             │
│  ┌─────────────────┐    ┌─────────────────┐                │
│  │  GAN Generator  │◄──►│ GAN Discriminator│                │
│  │                 │    │                 │                │
│  │ • Seq2Seq Model │    │ • BERT-based    │                │
│  │ • Synthetic Q's │    │ • Quality Score │                │
│  │ • Multilingual  │    │ • Real vs Fake  │                │
│  └─────────────────┘    └─────────────────┘                │
│           │                       │                        │
│           └───────────────────────┘                        │
│                       │                                    │
│  ┌─────────────────────▼─────────────────────┐             │
│  │     ⚡ AUGMENTATION MANAGER               │             │
│  │     ├── Dataset Enhancement               │             │
│  │     ├── Quality Filtering                │             │
│  │     ├── Synthetic Data Generation        │             │
│  │     └── Cross-lingual Expansion          │             │
│  └───────────────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────┘
```

## 🔄 Data Flow Sequence

```
1. 📊 DATASET LOADING
   IndicMSMARCO/MS MARCO-XI → Data Ingestion → Normalization

2. 🔤 TOKENIZATION
   Raw Text → Tokenizer Factory → Language-specific Embeddings

3. 🗄️ INDEXING
   Embeddings → FAISS Index → Vector Storage

4. 🔍 QUERY PROCESSING
   User Query → Language Detection → Appropriate Tokenizer

5. 📈 RETRIEVAL
   Query Embedding → FAISS Search → Top-K Passages

6. 🤖 GENERATION
   Query + Context → RAG Generator → Answer Generation

7. 🎭 QUALITY CONTROL
   Generated Answer → Discriminator → Quality Score

8. 📊 RESPONSE
   Filtered Answer → UI → User Interface
```

## 🎯 Key Features

### 🌍 **Multilingual Support**
- **13 Indian Languages**: Hindi, Bengali, Tamil, Telugu, Malayalam, Kannada, Gujarati, Marathi, Punjabi, Urdu, Assamese, Odia, Nepali
- **Cross-lingual Retrieval**: Query in one language, retrieve from any language
- **Language-specific Models**: IndicBERT for Indic languages, mBERT for multilingual

### 🧠 **Advanced RAG Architecture**
- **Dense Retrieval**: DPR and ColBERT implementations
- **Vector Indexing**: FAISS for efficient similarity search
- **Context-aware Generation**: RAG with retrieved passage integration
- **Quality Filtering**: Discriminator-based answer validation

### 🎲 **GAN Augmentation**
- **Synthetic Query Generation**: Seq2Seq models for data augmentation
- **Quality Discrimination**: BERT-based real vs synthetic classification
- **Dataset Enhancement**: Automatic expansion of training data
- **Adversarial Training**: Generator-Discriminator competition

### 🏗️ **Production-Ready Architecture**
- **SOLID Principles**: Modular, extensible design
- **Configuration Management**: YAML-based settings
- **Docker Deployment**: Containerized services
- **API Endpoints**: FastAPI for integration
- **Interactive Demo**: Streamlit interface

## 📊 Performance Metrics

```
┌─────────────────────────────────────┐
│  📈 EVALUATION FRAMEWORK            │
│                                     │
│  Retrieval Metrics:                 │
│  ├── MRR@10, NDCG@10               │
│  ├── Recall@K (K=1,5,10,100)       │
│  └── Cross-lingual Effectiveness   │
│                                     │
│  Generation Metrics:               │
│  ├── BLEU, ROUGE, BERTScore        │
│  ├── Semantic Similarity           │
│  └── Human Evaluation              │
│                                     │
│  GAN Metrics:                      │
│  ├── Generator Loss                │
│  ├── Discriminator Accuracy        │
│  └── Data Quality Improvement      │
└─────────────────────────────────────┘
```

## 🚀 Deployment Architecture

```
┌─────────────────────────────────────────────────────────────┐
│  🐳 DOCKER CONTAINERIZATION                                │
│                                                             │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │
│  │   Frontend  │  │   Backend   │  │   Storage   │        │
│  │             │  │             │  │             │        │
│  │ • Streamlit │  │ • FastAPI   │  │ • FAISS     │        │
│  │ • Nginx     │  │ • RAG Core  │  │ • Models    │        │
│  │ • Port 8501 │  │ • Port 8000 │  │ • Data      │        │
│  └─────────────┘  └─────────────┘  └─────────────┘        │
│                                                             │
│  docker-compose.yml orchestrates all services              │
└─────────────────────────────────────────────────────────────┘
```

---

This architecture provides a comprehensive, scalable, and production-ready multilingual RAG system with GAN-based augmentation capabilities for Indian languages.