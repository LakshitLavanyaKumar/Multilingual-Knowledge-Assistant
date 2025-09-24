"""
Abstract base classes for retriever components following SOLID principles.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np


class RetrieverInterface(ABC):
    """Abstract interface for all retriever implementations."""
    
    @abstractmethod
    def fit(self, passages: List[Dict[str, Any]], **kwargs) -> None:
        """Build index/fit retriever from passages.
        
        Args:
            passages: List of passage dictionaries with schema:
                {id, query, passage, answer, language, source, meta}
        """
        pass
    
    @abstractmethod
    def encode_query(self, query: str, language: str) -> np.ndarray:
        """Encode a single query to vector representation.
        
        Args:
            query: Query text
            language: Language code (e.g., 'hi', 'bn', 'en')
            
        Returns:
            Query embedding vector
        """
        pass
    
    @abstractmethod
    def encode_passage(self, passage: str, language: str) -> np.ndarray:
        """Encode a single passage to vector representation.
        
        Args:
            passage: Passage text
            language: Language code
            
        Returns:
            Passage embedding vector
        """
        pass
    
    @abstractmethod
    def retrieve(self, query: str, top_k: int, language: str, **kwargs) -> List[Dict[str, Any]]:
        """Return top_k passages with scores for given query.
        
        Args:
            query: Query text
            top_k: Number of passages to retrieve
            language: Language code
            
        Returns:
            List of dictionaries with passage info and retrieval scores
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save retriever model and index to disk."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load retriever model and index from disk."""
        pass
    
    @abstractmethod
    def get_index_size(self) -> int:
        """Get number of passages in the index."""
        pass


class VectorIndexInterface(ABC):
    """Abstract interface for vector index implementations (FAISS, ScaNN, etc.)."""
    
    @abstractmethod
    def add_vectors(self, vectors: np.ndarray, ids: List[str]) -> None:
        """Add vectors to the index."""
        pass
    
    @abstractmethod
    def search(self, query_vector: np.ndarray, top_k: int) -> tuple:
        """Search for top_k similar vectors.
        
        Returns:
            (scores, indices) tuple
        """
        pass
    
    @abstractmethod
    def save_index(self, path: str) -> None:
        """Save index to disk."""
        pass
    
    @abstractmethod
    def load_index(self, path: str) -> None:
        """Load index from disk."""
        pass


class RetrieverConfig:
    """Configuration class for retriever hyperparameters."""
    
    def __init__(self,
                 embedding_dim: int = 768,
                 max_seq_len_query: int = 64,
                 max_seq_len_passage: int = 256,
                 batch_size: int = 64,
                 learning_rate: float = 2e-5,
                 projection_lr: float = 1e-4,
                 epochs: int = 3,
                 index_type: str = "faiss_ivf",
                 distance_metric: str = "cosine",
                 **kwargs):
        self.embedding_dim = embedding_dim
        self.max_seq_len_query = max_seq_len_query
        self.max_seq_len_passage = max_seq_len_passage
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.projection_lr = projection_lr
        self.epochs = epochs
        self.index_type = index_type
        self.distance_metric = distance_metric
        
        # Store additional config
        for key, value in kwargs.items():
            setattr(self, key, value)