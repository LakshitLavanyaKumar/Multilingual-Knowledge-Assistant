"""
Abstract base class for discriminator components following SOLID principles.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple


class DiscriminatorInterface(ABC):
    """Abstract interface for discriminator implementations."""
    
    @abstractmethod
    def score(self, query: str, passage: str, language: str = None) -> float:
        """Score query-passage pair for authenticity.
        
        Args:
            query: Query text
            passage: Passage text
            language: Optional language code
            
        Returns:
            Score between 0-1 (higher = more likely real/authentic)
        """
        pass
    
    @abstractmethod
    def score_batch(self, 
                   queries: List[str], 
                   passages: List[str], 
                   languages: List[str] = None) -> List[float]:
        """Score multiple query-passage pairs.
        
        Args:
            queries: List of query texts
            passages: List of passage texts
            languages: Optional list of language codes
            
        Returns:
            List of scores
        """
        pass
    
    @abstractmethod
    def train(self, 
             real_pairs: List[Tuple[str, str]], 
             fake_pairs: List[Tuple[str, str]],
             languages: List[str] = None,
             **kwargs) -> None:
        """Train discriminator on real vs synthetic pairs.
        
        Args:
            real_pairs: List of (query, passage) tuples from real data
            fake_pairs: List of (query, passage) tuples from synthetic data
            languages: Optional language codes for each pair
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save discriminator model to disk."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load discriminator model from disk."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        pass


class DiscriminatorConfig:
    """Configuration class for discriminator hyperparameters."""
    
    def __init__(self,
                 model_name: str = "ai4bharat/indic-bert",
                 max_seq_length: int = 512,
                 learning_rate: float = 2e-5,
                 batch_size: int = 16,
                 epochs: int = 3,
                 dropout: float = 0.1,
                 threshold: float = 0.8,
                 gradient_penalty_weight: float = 10.0,
                 **kwargs):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.dropout = dropout
        self.threshold = threshold
        self.gradient_penalty_weight = gradient_penalty_weight
        
        # Store additional config
        for key, value in kwargs.items():
            setattr(self, key, value)