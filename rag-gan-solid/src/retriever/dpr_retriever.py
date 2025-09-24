"""
Dense Passage Retrieval (DPR) implementation for multilingual retrieval.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path
import json
import pickle

from ..retriever.retriever_base import RetrieverInterface, RetrieverConfig
from ..tokenizers.tokenizer_factory import tokenizer_factory


logger = logging.getLogger(__name__)


class DPREncoder(nn.Module):
    """DPR encoder model with projection head."""
    
    def __init__(self, 
                 model_name: str,
                 embedding_dim: int = 768,
                 projection_dim: Optional[int] = None):
        super().__init__()
        
        try:
            from transformers import AutoModel
            self.encoder = AutoModel.from_pretrained(model_name)
            self.hidden_size = self.encoder.config.hidden_size
        except ImportError:
            raise ImportError("transformers library is required for DPR")
        
        # Projection head
        if projection_dim and projection_dim != self.hidden_size:
            self.projection = nn.Linear(self.hidden_size, projection_dim)
            self.output_dim = projection_dim
        else:
            self.projection = nn.Identity()
            self.output_dim = self.hidden_size
    
    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        """Forward pass through encoder."""
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0]
        
        # Apply projection
        projected = self.projection(pooled_output)
        
        # L2 normalize
        normalized = F.normalize(projected, p=2, dim=1)
        
        return normalized


class DPRRetriever(RetrieverInterface):
    """Dense Passage Retrieval implementation."""
    
    def __init__(self, config: RetrieverConfig):
        self.config = config
        
        # Initialize encoders
        self.query_encoder = None
        self.passage_encoder = None
        
        # Index components
        self.vector_index = None
        self.passage_data = []
        self.id_to_passage = {}
        
        # Training components
        self.optimizer = None
        self.scheduler = None
        
        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initialized DPR retriever with config: {config.__dict__}")
    
    def _initialize_encoders(self, model_name: str = "ai4bharat/indic-bert"):
        """Initialize query and passage encoders."""
        try:
            self.query_encoder = DPREncoder(
                model_name=model_name,
                embedding_dim=self.config.embedding_dim
            ).to(self.device)
            
            # Share weights between query and passage encoders (can be separate)
            self.passage_encoder = DPREncoder(
                model_name=model_name,
                embedding_dim=self.config.embedding_dim
            ).to(self.device)
            
            logger.info(f"Initialized encoders with model: {model_name}")
            
        except Exception as e:
            logger.error(f"Error initializing encoders: {e}")
            raise
    
    def fit(self, passages: List[Dict[str, Any]], **kwargs) -> None:
        """Build index from passages."""
        logger.info(f"Building index from {len(passages)} passages")
        
        # Initialize encoders if needed
        if self.query_encoder is None:
            model_name = kwargs.get('model_name', 'ai4bharat/indic-bert')
            self._initialize_encoders(model_name)
        
        # Store passage data
        self.passage_data = passages
        self.id_to_passage = {p['id']: p for p in passages}
        
        # Encode all passages
        passage_embeddings = self._encode_passages_batch(passages)
        
        # Build vector index
        self._build_vector_index(passage_embeddings)
        
        logger.info("Index building completed")
    
    def _encode_passages_batch(self, passages: List[Dict[str, Any]]) -> torch.Tensor:
        """Encode passages in batches."""
        all_embeddings = []
        
        self.passage_encoder.eval()
        with torch.no_grad():
            # Process in batches
            batch_size = self.config.batch_size
            for i in range(0, len(passages), batch_size):
                batch = passages[i:i + batch_size]
                
                # Prepare batch
                texts = [p['passage'] for p in batch]
                languages = [p['language'] for p in batch]
                
                # Tokenize
                batch_inputs = self._tokenize_batch(texts, languages, 'passage')
                
                # Encode
                embeddings = self.passage_encoder(**batch_inputs)
                all_embeddings.append(embeddings.cpu())
                
                if (i // batch_size + 1) % 10 == 0:
                    logger.info(f"Encoded {i + len(batch)}/{len(passages)} passages")
        
        return torch.cat(all_embeddings, dim=0)
    
    def _tokenize_batch(self, texts: List[str], languages: List[str], text_type: str):
        """Tokenize batch of texts."""
        # Use appropriate max length
        max_length = (self.config.max_seq_len_query if text_type == 'query' 
                     else self.config.max_seq_len_passage)
        
        # For simplicity, use default tokenizer (can be improved with language-specific)
        tokenizer = tokenizer_factory.get_tokenizer()
        
        inputs = tokenizer(
            texts,
            max_length=max_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        # Move to device
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    def _build_vector_index(self, embeddings: torch.Tensor):
        """Build FAISS vector index."""
        try:
            import faiss
            
            # Convert to numpy
            embeddings_np = embeddings.numpy().astype('float32')
            
            # Create index
            if self.config.index_type == "faiss_flat":
                self.vector_index = faiss.IndexFlatIP(embeddings_np.shape[1])
            elif self.config.index_type == "faiss_ivf":
                # IVF with cosine similarity
                quantizer = faiss.IndexFlatIP(embeddings_np.shape[1])
                self.vector_index = faiss.IndexIVFFlat(
                    quantizer, embeddings_np.shape[1], 
                    min(100, len(embeddings_np) // 10)
                )
                self.vector_index.train(embeddings_np)
            else:
                # Default to flat index
                self.vector_index = faiss.IndexFlatIP(embeddings_np.shape[1])
            
            # Add vectors
            self.vector_index.add(embeddings_np)
            
            # Set search parameters
            if hasattr(self.vector_index, 'nprobe'):
                self.vector_index.nprobe = getattr(self.config, 'nprobe', 32)
            
            logger.info(f"Built {self.config.index_type} index with {self.vector_index.ntotal} vectors")
            
        except ImportError:
            logger.error("FAISS not available, using simple similarity search")
            self.vector_index = None
            self.passage_embeddings = embeddings
    
    def encode_query(self, query: str, language: str) -> torch.Tensor:
        """Encode a single query."""
        if self.query_encoder is None:
            raise ValueError("Query encoder not initialized")
        
        self.query_encoder.eval()
        with torch.no_grad():
            inputs = self._tokenize_batch([query], [language], 'query')
            embedding = self.query_encoder(**inputs)
            return embedding[0]
    
    def encode_passage(self, passage: str, language: str) -> torch.Tensor:
        """Encode a single passage."""
        if self.passage_encoder is None:
            raise ValueError("Passage encoder not initialized")
        
        self.passage_encoder.eval()
        with torch.no_grad():
            inputs = self._tokenize_batch([passage], [language], 'passage')
            embedding = self.passage_encoder(**inputs)
            return embedding[0]
    
    def retrieve(self, query: str, top_k: int, language: str, **kwargs) -> List[Dict[str, Any]]:
        """Retrieve top-k passages for query."""
        if self.vector_index is None and not hasattr(self, 'passage_embeddings'):
            raise ValueError("Index not built")
        
        # Encode query
        query_embedding = self.encode_query(query, language)
        
        if self.vector_index is not None:
            # FAISS search
            query_np = query_embedding.cpu().numpy().astype('float32').reshape(1, -1)
            scores, indices = self.vector_index.search(query_np, top_k)
            
            # Prepare results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < len(self.passage_data):
                    passage_data = self.passage_data[idx].copy()
                    passage_data['retrieval_score'] = float(score)
                    passage_data['rank'] = len(results) + 1
                    results.append(passage_data)
        else:
            # Simple similarity search
            similarities = torch.mm(query_embedding.unsqueeze(0), self.passage_embeddings.t())
            top_indices = similarities.topk(top_k, dim=1)[1][0]
            
            results = []
            for i, idx in enumerate(top_indices):
                passage_data = self.passage_data[idx].copy()
                passage_data['retrieval_score'] = float(similarities[0, idx])
                passage_data['rank'] = i + 1
                results.append(passage_data)
        
        return results
    
    def train_step(self, 
                   batch: Dict[str, torch.Tensor], 
                   hard_negatives: bool = True) -> float:
        """Single training step with contrastive loss."""
        self.query_encoder.train()
        self.passage_encoder.train()
        
        # Extract batch components
        query_inputs = {k: v for k, v in batch.items() if k.startswith('query_')}
        pos_inputs = {k[4:]: v for k, v in batch.items() if k.startswith('pos_')}
        neg_inputs = {k[4:]: v for k, v in batch.items() if k.startswith('neg_')}
        
        # Encode
        query_embeds = self.query_encoder(**query_inputs)
        pos_embeds = self.passage_encoder(**pos_inputs)
        neg_embeds = self.passage_encoder(**neg_inputs)
        
        # Contrastive loss (in-batch negatives)
        batch_size = query_embeds.size(0)
        
        # Positive scores
        pos_scores = torch.sum(query_embeds * pos_embeds, dim=1)
        
        # Negative scores
        neg_scores = torch.sum(query_embeds * neg_embeds, dim=1)
        
        # In-batch negatives (all other positive passages as negatives)
        all_pos_scores = torch.mm(query_embeds, pos_embeds.t())
        
        # Create labels (diagonal is positive)
        labels = torch.arange(batch_size).to(self.device)
        
        # Cross-entropy loss
        loss = F.cross_entropy(all_pos_scores, labels)
        
        # Add explicit negative loss
        neg_loss = F.margin_ranking_loss(
            pos_scores, neg_scores,
            torch.ones(batch_size).to(self.device),
            margin=0.1
        )
        
        total_loss = loss + 0.1 * neg_loss
        
        return total_loss
    
    def save(self, path: str) -> None:
        """Save retriever to disk."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save models
        if self.query_encoder:
            torch.save(self.query_encoder.state_dict(), save_path / "query_encoder.pt")
        if self.passage_encoder:
            torch.save(self.passage_encoder.state_dict(), save_path / "passage_encoder.pt")
        
        # Save index
        if self.vector_index:
            try:
                import faiss
                faiss.write_index(self.vector_index, str(save_path / "faiss_index.bin"))
            except:
                logger.warning("Could not save FAISS index")
        
        # Save passage data and config
        with open(save_path / "passage_data.json", 'w', encoding='utf-8') as f:
            json.dump(self.passage_data, f, ensure_ascii=False, indent=2)
        
        with open(save_path / "config.pkl", 'wb') as f:
            pickle.dump(self.config, f)
        
        logger.info(f"Saved retriever to {path}")
    
    def load(self, path: str) -> None:
        """Load retriever from disk."""
        load_path = Path(path)
        
        # Load config
        with open(load_path / "config.pkl", 'rb') as f:
            self.config = pickle.load(f)
        
        # Load passage data
        with open(load_path / "passage_data.json", 'r', encoding='utf-8') as f:
            self.passage_data = json.load(f)
            self.id_to_passage = {p['id']: p for p in self.passage_data}
        
        # Initialize and load encoders
        self._initialize_encoders()
        
        if (load_path / "query_encoder.pt").exists():
            self.query_encoder.load_state_dict(
                torch.load(load_path / "query_encoder.pt", map_location=self.device)
            )
        
        if (load_path / "passage_encoder.pt").exists():
            self.passage_encoder.load_state_dict(
                torch.load(load_path / "passage_encoder.pt", map_location=self.device)
            )
        
        # Load index
        if (load_path / "faiss_index.bin").exists():
            try:
                import faiss
                self.vector_index = faiss.read_index(str(load_path / "faiss_index.bin"))
            except:
                logger.warning("Could not load FAISS index")
        
        logger.info(f"Loaded retriever from {path}")
    
    def get_index_size(self) -> int:
        """Get number of passages in index."""
        return len(self.passage_data)