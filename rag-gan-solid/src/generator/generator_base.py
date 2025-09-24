"""
Abstract base classes for generator components following SOLID principles.
"""
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class GeneratorInterface(ABC):
    """Abstract interface for all generator implementations."""
    
    @abstractmethod
    def generate(self, 
                query: str, 
                passages: List[Dict[str, Any]], 
                language: str, 
                **kwargs) -> str:
        """Generate answer from query and retrieved passages.
        
        Args:
            query: Input query text
            passages: List of retrieved passage dictionaries
            language: Language code for generation
            **kwargs: Additional generation parameters (temperature, max_length, etc.)
            
        Returns:
            Generated answer text
        """
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save generator model to disk."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load generator model from disk."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information (name, parameters, etc.)."""
        pass


class SyntheticGeneratorInterface(ABC):
    """Abstract interface for synthetic query generation."""
    
    @abstractmethod
    def generate_queries(self, 
                        passage: str, 
                        language: str, 
                        n_samples: int = 3,
                        **kwargs) -> List[str]:
        """Generate synthetic queries for a given passage.
        
        Args:
            passage: Input passage text
            language: Target language for queries
            n_samples: Number of queries to generate
            **kwargs: Generation parameters
            
        Returns:
            List of generated query strings
        """
        pass
    
    @abstractmethod
    def train(self, training_data: List[Dict[str, Any]], **kwargs) -> None:
        """Train the synthetic generator on passage-query pairs.
        
        Args:
            training_data: List of {passage, query, language} dictionaries
        """
        pass


class GeneratorConfig:
    """Configuration class for generator hyperparameters."""
    
    def __init__(self,
                 model_name: str = "google/mt5-small",
                 max_context_tokens: int = 1024,
                 max_generation_length: int = 256,
                 temperature: float = 0.0,
                 top_p: float = 0.9,
                 top_k: int = 50,
                 num_beams: int = 4,
                 do_sample: bool = False,
                 learning_rate: float = 5e-5,
                 batch_size: int = 8,
                 epochs: int = 3,
                 **kwargs):
        self.model_name = model_name
        self.max_context_tokens = max_context_tokens
        self.max_generation_length = max_generation_length
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.num_beams = num_beams
        self.do_sample = do_sample
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Store additional config
        for key, value in kwargs.items():
            setattr(self, key, value)