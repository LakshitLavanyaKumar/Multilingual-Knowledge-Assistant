# RAG-GAN: Multilingual Retrieval-Augmented Generation with GAN-based Synthetic Query Augmentation

A modular, production-ready multilingual Retrieval-Augmented Generation (RAG) system for Indian languages with GAN-based synthetic query augmentation to improve retrieval performance in low-resource Indic languages.

## 🎯 Project Overview

This project implements a comprehensive RAG system that:
- **Retrieves** relevant passages using Dense Passage Retrieval (DPR) or ColBERT
- **Generates** answers using multilingual language models (mT5, Mistral, IndicGPT)
- **Augments** training data with synthetic queries generated using GAN-based approaches
- **Evaluates** performance with comprehensive metrics for both retrieval and generation
- **Serves** the system via FastAPI and Streamlit interfaces

## 🏗️ Architecture

### High-Level Components

1. **Data Ingestion & Preprocessing** - Load IndicMSMARCO + MS MARCO-XI datasets
2. **Retriever** - Dense retriever (DPR) with FAISS indexing
3. **Generator** - Multilingual RAG generator using mT5/Mistral
4. **GAN Augmentation** - Synthetic query generation with discriminator filtering
5. **Evaluation** - Comprehensive metrics (Recall@k, MRR, BLEU, ROUGE, BERTScore)
6. **Serving** - FastAPI + Streamlit dashboard

### System Flow

```
User Query → RAG Orchestrator:
├── Retriever → Top-K passages
├── Generator → Answer from context
└── Dashboard → Display results

Offline Training:
├── Data ingestion → Preprocess → Train baseline retriever
├── Train GAN → Generate synthetic queries
├── Augment dataset → Re-train retriever
└── Evaluate → Compare performance
```

## 📁 Project Structure

```
rag-gan-solid/
├── data/                       # Raw + processed datasets
├── docker/                     # Docker configuration
├── notebooks/                  # Jupyter notebooks for experiments
├── src/
│   ├── ingest/                 # Dataset loading and normalization
│   ├── preprocess/             # Text preprocessing utilities
│   ├── tokenizers/             # Multilingual tokenizer factory
│   ├── retriever/              # DPR and ColBERT implementations
│   ├── generator/              # RAG and synthetic generators
│   ├── gan/                    # GAN training pipeline
│   ├── discriminator/          # BERT-based discriminator
│   ├── augmentation/           # Augmentation management
│   ├── evaluation/             # Metrics and evaluation
│   ├── serve/                  # API and Streamlit app
│   └── utils/                  # Common utilities
├── experiments/                # Experiment results and configs
├── scripts/                    # Training and evaluation scripts
├── config.yaml                 # Main configuration file
├── requirements.txt            # Python dependencies
└── README.md                   # This file
```

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd rag-gan-solid

# Create Python 3.11 virtual environment (recommended)
python3.11 -m venv .venv311
source .venv311/bin/activate  # Linux/Mac
# or
.venv311\Scripts\activate     # Windows

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure System

Edit `config.yaml` to set up your data paths, model preferences, and experiment settings:

```yaml
data:
  indic_ms_marco_path: "data/indic_msmarco/"
  ms_marco_xi_path: "data/ms_marco_xi/"

retriever:
  type: "dpr"
  embedding_dim: 768
  batch_size: 64

generator:
  model_name: "google/mt5-small"
  max_context_tokens: 1024
```

### 3. Prepare Data

```python
from src.ingest.dataset_loader import DatasetLoader, create_sample_data

# Create sample data for testing
sample_data = create_sample_data(n_samples=1000)

# Or load real datasets
loader = DatasetLoader()
data = loader.load_and_normalize("indic_ms_marco", "data/indic_msmarco/")
```

### 4. Train Baseline Retriever

```python
from src.retriever.dpr_retriever import DPRRetriever
from src.retriever.retriever_base import RetrieverConfig

# Configure and train retriever
config = RetrieverConfig(embedding_dim=768, epochs=3)
retriever = DPRRetriever(config)

# Fit on your data
retriever.fit(passages=your_passage_data)

# Save trained retriever
retriever.save("models/baseline_retriever")
```

### 5. Launch Demo

```bash
# Start Streamlit demo
streamlit run src/serve/streamlit_app.py

# Or launch API server
uvicorn src.serve.api:app --host 0.0.0.0 --port 8000
```

## 🔧 Core Components

### Retriever Interface

All retrievers implement the `RetrieverInterface`:

```python
from src.retriever.retriever_base import RetrieverInterface

class MyRetriever(RetrieverInterface):
    def fit(self, passages: List[Dict]) -> None:
        # Build index from passages
        pass
    
    def retrieve(self, query: str, top_k: int, language: str) -> List[Dict]:
        # Return top-k passages with scores
        pass
```

### Generator Interface

All generators implement the `GeneratorInterface`:

```python
from src.generator.generator_base import GeneratorInterface

class MyGenerator(GeneratorInterface):
    def generate(self, query: str, passages: List[Dict], language: str) -> str:
        # Generate answer from context
        pass
```

### Tokenizer Factory

Language-specific tokenization:

```python
from src.tokenizers.tokenizer_factory import tokenizer_factory

# Get language-specific tokenizer
tokenizer = tokenizer_factory.get_tokenizer("hi")  # Hindi
tokenizer = tokenizer_factory.get_tokenizer("bn")  # Bengali
tokenizer = tokenizer_factory.get_tokenizer("en")  # English
```

## 🎯 Supported Languages

- **Hindi (hi)** - IndicBERT tokenizer
- **Bengali (bn)** - IndicBERT tokenizer  
- **Telugu (te)** - IndicBERT tokenizer
- **Tamil (ta)** - IndicBERT tokenizer
- **Marathi (mr)** - IndicBERT tokenizer
- **Gujarati (gu)** - IndicBERT tokenizer
- **Kannada (kn)** - IndicBERT tokenizer
- **Malayalam (ml)** - IndicBERT tokenizer
- **Punjabi (pa)** - IndicBERT tokenizer
- **Assamese (as)** - IndicBERT tokenizer
- **Odia (or)** - IndicBERT tokenizer
- **Urdu (ur)** - IndicBERT tokenizer
- **English (en)** - mBERT tokenizer

## 🧪 Experiments

### Experiment Matrix

| Experiment | Retriever | Training Data | Augmentation | Expected Improvement |
|------------|-----------|---------------|--------------|---------------------|
| Baseline-DPR | DPR | IndicMSMARCO | None | Baseline metrics |
| Baseline-ColBERT | ColBERT | IndicMSMARCO | None | Baseline metrics |
| Aug-GAN-A | DPR | + Synthetic (AS, OD) | GAN filtering | +10-15% Recall@10 |
| Aug-GAN-B | ColBERT | + Synthetic | GAN filtering | +10-15% Recall@10 |

### Running Experiments

```bash
# Train baseline retriever
python scripts/train_retriever.py --config experiments/baseline_config.yaml

# Train GAN and generate synthetic queries
python scripts/train_gan.py --config experiments/gan_config.yaml

# Evaluate on test set
python scripts/evaluate.py --retriever models/augmented_retriever --test_data data/test.json
```

## 📊 Evaluation Metrics

### Retrieval Metrics
- **Recall@k** (k=1,5,10) - Fraction of relevant documents retrieved
- **MRR** - Mean Reciprocal Rank
- **nDCG@k** - Normalized Discounted Cumulative Gain

### Generation Metrics  
- **BLEU** - N-gram overlap with reference
- **ROUGE-L** - Longest common subsequence
- **BERTScore** - Semantic similarity using BERT embeddings
- **Exact Match** - Exact string match with reference

### Example Results

```
Language | Baseline Recall@10 | Augmented Recall@10 | Δ Relative
---------|-------------------|--------------------|-----------
Hindi    | 0.42             | 0.54              | +28.6%
Bengali  | 0.38             | 0.47              | +23.7%
Assamese | 0.30             | 0.41              | +36.7%
Odia     | 0.28             | 0.38              | +35.7%
```

## 🐳 Docker Deployment

```bash
# Build Docker image
docker build -t rag-gan-solid .

# Run with GPU support
docker run --gpus all -p 8000:8000 -p 8501:8501 rag-gan-solid

# Or use docker-compose
docker-compose up --build
```

## 🔬 Research & Development

### Adding New Retrievers

1. Implement `RetrieverInterface`
2. Add to `src/retriever/` directory
3. Update config options
4. Test with evaluation pipeline

### Adding New Generators

1. Implement `GeneratorInterface`
2. Add to `src/generator/` directory
3. Update tokenizer mappings if needed
4. Test with orchestrator

### Custom GAN Architectures

1. Extend base GAN classes in `src/gan/`
2. Implement custom discriminator
3. Update augmentation pipeline
4. Run ablation studies

## 📚 References

- **Dense Passage Retrieval**: Karpukhin et al., 2020
- **ColBERT**: Khattab & Zaharia, 2020
- **IndicBERT**: Kakwani et al., 2020
- **mT5**: Xue et al., 2021
- **SeqGAN**: Yu et al., 2017

## 🤝 Contributing

1. Fork the repository
2. Create feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open Pull Request

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 📧 Contact

For questions, issues, or collaborations:
- Create an issue on GitHub
- Email: [your-email@domain.com]

## 🙏 Acknowledgments

- AI4Bharat for IndicBERT and Indic language resources
- HuggingFace for transformers and datasets libraries
- Facebook Research for FAISS vector search
- Google Research for T5/mT5 models