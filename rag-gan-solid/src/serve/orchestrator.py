"""
RAG Orchestrator - Main system coordinator for retrieval and generation.
"""
from typing import Dict, List, Any, Optional
import logging
import time

from ..retriever.retriever_base import RetrieverInterface
from ..generator.generator_base import GeneratorInterface


logger = logging.getLogger(__name__)


class RAGOrchestrator:
    """Main orchestrator for RAG system combining retrieval and generation."""
    
    def __init__(self, 
                 retriever: RetrieverInterface, 
                 generator: GeneratorInterface,
                 cache_enabled: bool = True,
                 cache_ttl: int = 3600):
        """
        Initialize RAG orchestrator.
        
        Args:
            retriever: Retriever implementation
            generator: Generator implementation  
            cache_enabled: Whether to enable response caching
            cache_ttl: Cache time-to-live in seconds
        """
        self.retriever = retriever
        self.generator = generator
        self.cache_enabled = cache_enabled
        self.cache_ttl = cache_ttl
        
        # Simple in-memory cache
        self._cache = {}
        
        logger.info("Initialized RAG orchestrator")
    
    def answer_query(self, 
                    query: str, 
                    language: str, 
                    top_k: int = 5,
                    use_cache: bool = True,
                    gen_kwargs: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Answer a query using retrieval and generation.
        
        Args:
            query: User query
            language: Language code
            top_k: Number of passages to retrieve
            use_cache: Whether to use cache
            gen_kwargs: Additional generation parameters
            
        Returns:
            Dictionary with query, passages, answer, metadata
        """
        start_time = time.time()
        
        # Check cache
        cache_key = f"{query}_{language}_{top_k}"
        if use_cache and self.cache_enabled and cache_key in self._cache:
            cached_result = self._cache[cache_key]
            if time.time() - cached_result['timestamp'] < self.cache_ttl:
                logger.info(f"Returning cached result for query: {query[:50]}...")
                return cached_result['result']
        
        try:
            # Step 1: Retrieve relevant passages
            retrieval_start = time.time()
            passages = self.retriever.retrieve(query, top_k, language)
            retrieval_time = time.time() - retrieval_start
            
            logger.info(f"Retrieved {len(passages)} passages in {retrieval_time:.3f}s")
            
            # Step 2: Generate answer
            generation_start = time.time()
            answer = self.generator.generate(
                query=query,
                passages=passages,
                language=language,
                **(gen_kwargs or {})
            )
            generation_time = time.time() - generation_start
            
            logger.info(f"Generated answer in {generation_time:.3f}s")
            
            # Prepare result
            total_time = time.time() - start_time
            result = {
                "query": query,
                "language": language,
                "passages": passages,
                "answer": answer,
                "metadata": {
                    "retrieval_time": retrieval_time,
                    "generation_time": generation_time,
                    "total_time": total_time,
                    "num_passages": len(passages),
                    "top_k": top_k,
                    "timestamp": time.time()
                }
            }
            
            # Cache result
            if use_cache and self.cache_enabled:
                self._cache[cache_key] = {
                    "result": result,
                    "timestamp": time.time()
                }
            
            return result
            
        except Exception as e:
            logger.error(f"Error answering query: {e}")
            return {
                "query": query,
                "language": language,
                "passages": [],
                "answer": f"I apologize, but I encountered an error: {str(e)}",
                "metadata": {
                    "error": str(e),
                    "total_time": time.time() - start_time,
                    "timestamp": time.time()
                }
            }
    
    def batch_answer(self, 
                    queries: List[str],
                    languages: List[str],
                    top_k: int = 5,
                    gen_kwargs: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """Answer multiple queries in batch."""
        
        results = []
        for query, language in zip(queries, languages):
            result = self.answer_query(
                query=query,
                language=language,
                top_k=top_k,
                gen_kwargs=gen_kwargs
            )
            results.append(result)
        
        return results
    
    def compare_retrievers(self,
                          query: str,
                          language: str,
                          baseline_retriever: RetrieverInterface,
                          top_k: int = 5) -> Dict[str, Any]:
        """Compare current retriever with baseline retriever."""
        
        # Get results from current retriever
        current_passages = self.retriever.retrieve(query, top_k, language)
        current_answer = self.generator.generate(query, current_passages, language)
        
        # Get results from baseline retriever  
        baseline_passages = baseline_retriever.retrieve(query, top_k, language)
        baseline_answer = self.generator.generate(query, baseline_passages, language)
        
        return {
            "query": query,
            "language": language,
            "current": {
                "passages": current_passages,
                "answer": current_answer
            },
            "baseline": {
                "passages": baseline_passages,
                "answer": baseline_answer
            },
            "comparison": {
                "passage_overlap": self._calculate_passage_overlap(current_passages, baseline_passages),
                "score_difference": self._calculate_score_difference(current_passages, baseline_passages)
            }
        }
    
    def _calculate_passage_overlap(self, passages1: List[Dict], passages2: List[Dict]) -> float:
        """Calculate overlap between two passage lists."""
        ids1 = set(p.get('id', '') for p in passages1)
        ids2 = set(p.get('id', '') for p in passages2)
        
        if not ids1 or not ids2:
            return 0.0
        
        overlap = len(ids1.intersection(ids2))
        return overlap / max(len(ids1), len(ids2))
    
    def _calculate_score_difference(self, passages1: List[Dict], passages2: List[Dict]) -> float:
        """Calculate average score difference between passage lists."""
        if not passages1 or not passages2:
            return 0.0
        
        scores1 = [p.get('retrieval_score', 0.0) for p in passages1]
        scores2 = [p.get('retrieval_score', 0.0) for p in passages2]
        
        avg_score1 = sum(scores1) / len(scores1)
        avg_score2 = sum(scores2) / len(scores2)
        
        return avg_score1 - avg_score2
    
    def get_system_info(self) -> Dict[str, Any]:
        """Get information about the RAG system."""
        return {
            "retriever": {
                "type": type(self.retriever).__name__,
                "index_size": self.retriever.get_index_size() if hasattr(self.retriever, 'get_index_size') else None
            },
            "generator": {
                "type": type(self.generator).__name__,
                "info": self.generator.get_model_info() if hasattr(self.generator, 'get_model_info') else {}
            },
            "cache": {
                "enabled": self.cache_enabled,
                "size": len(self._cache),
                "ttl": self.cache_ttl
            }
        }
    
    def clear_cache(self):
        """Clear the response cache."""
        self._cache.clear()
        logger.info("Cleared response cache")
    
    def health_check(self) -> Dict[str, Any]:
        """Perform system health check."""
        health = {
            "status": "healthy",
            "components": {},
            "timestamp": time.time()
        }
        
        try:
            # Test retriever
            if hasattr(self.retriever, 'get_index_size'):
                index_size = self.retriever.get_index_size()
                health["components"]["retriever"] = {
                    "status": "healthy" if index_size > 0 else "unhealthy",
                    "index_size": index_size
                }
            else:
                health["components"]["retriever"] = {"status": "unknown"}
            
            # Test generator
            if hasattr(self.generator, 'get_model_info'):
                model_info = self.generator.get_model_info()
                health["components"]["generator"] = {
                    "status": "healthy",
                    "model_info": model_info
                }
            else:
                health["components"]["generator"] = {"status": "unknown"}
            
        except Exception as e:
            health["status"] = "unhealthy"
            health["error"] = str(e)
            logger.error(f"Health check failed: {e}")
        
        return health