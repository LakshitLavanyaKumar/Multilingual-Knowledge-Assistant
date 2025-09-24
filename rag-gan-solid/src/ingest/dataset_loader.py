"""
Data loading and normalization for IndicMSMARCO and MS MARCO-XI datasets.
"""
from typing import Dict, List, Any, Optional
import json
import pandas as pd
from pathlib import Path
import logging


logger = logging.getLogger(__name__)


class DatasetLoader:
    """Unified loader for multiple datasets with normalization to canonical schema."""
    
    CANONICAL_SCHEMA = {
        "id": str,
        "query": str,  # Can be None
        "passage": str,
        "answer": str,  # Can be None
        "language": str,
        "source": str,
        "meta": dict
    }
    
    def __init__(self):
        self.supported_datasets = {
            "indic_ms_marco": self._load_indic_ms_marco,
            "ms_marco_xi": self._load_ms_marco_xi,
            "custom_json": self._load_custom_json,
            "csv": self._load_csv
        }
    
    def load_and_normalize(self, 
                          dataset_name: str, 
                          data_path: str, 
                          **kwargs) -> List[Dict[str, Any]]:
        """Load dataset and normalize to canonical schema.
        
        Args:
            dataset_name: Name of dataset type
            data_path: Path to dataset files
            **kwargs: Additional loading parameters
            
        Returns:
            List of normalized data dictionaries
        """
        if dataset_name not in self.supported_datasets:
            raise ValueError(f"Unsupported dataset: {dataset_name}")
        
        logger.info(f"Loading {dataset_name} from {data_path}")
        raw_data = self.supported_datasets[dataset_name](data_path, **kwargs)
        
        normalized_data = []
        for item in raw_data:
            normalized = self._normalize_item(item, dataset_name)
            if normalized:
                normalized_data.append(normalized)
        
        logger.info(f"Loaded and normalized {len(normalized_data)} items")
        return normalized_data
    
    def _normalize_item(self, item: Dict[str, Any], source: str) -> Optional[Dict[str, Any]]:
        """Normalize single item to canonical schema."""
        try:
            normalized = {
                "id": str(item.get("id", item.get("qid", ""))),
                "query": item.get("query", item.get("question")),
                "passage": item.get("passage", item.get("context", item.get("doc_text", ""))),
                "answer": item.get("answer", item.get("answers")),
                "language": item.get("language", item.get("lang", "unknown")),
                "source": source,
                "meta": item.get("meta", {})
            }
            
            # Validation
            if not normalized["passage"]:
                logger.warning(f"Empty passage for item {normalized['id']}")
                return None
            
            # Handle answer field (can be list or string)
            if isinstance(normalized["answer"], list):
                normalized["answer"] = normalized["answer"][0] if normalized["answer"] else None
            
            return normalized
            
        except Exception as e:
            logger.error(f"Error normalizing item: {e}")
            return None
    
    def _load_indic_ms_marco(self, data_path: str, **kwargs) -> List[Dict[str, Any]]:
        """Load IndicMSMARCO dataset from HuggingFace."""
        try:
            # Load from HuggingFace datasets
            try:
                from datasets import load_dataset
                
                # If data_path is a language code, use it as config
                if data_path in ['as', 'bn', 'gu', 'hi', 'kn', 'ml', 'mr', 'ne', 'or', 'pa', 'ta', 'te', 'ur']:
                    dataset = load_dataset("ai4bharat/IndicMSMARCO", data_path, **kwargs)
                    logger.info(f"Loaded IndicMSMARCO for language: {data_path}")
                else:
                    # Try as dataset name/path
                    dataset = load_dataset(data_path, **kwargs)
                
                # Convert to list and normalize field names
                data = []
                for item in dataset['train']:
                    normalized_item = {
                        'id': str(item.get('query_id', item.get('id', ''))),
                        'query': item.get('query', ''),
                        'passage': item.get('passage', item.get('text', '')),
                        'answer': item.get('answer', ''),
                        'language': item.get('language', data_path if len(data_path) == 2 else 'unknown'),
                        'query_type': item.get('query_type', 'unknown'),
                        'relevance_score': item.get('relevance_score', 1.0),
                        'passage_id': item.get('passage_id', ''),
                        'title': item.get('title', ''),
                        'source': 'IndicMSMARCO'
                    }
                    data.append(normalized_item)
                
                return data
                
            except ImportError:
                logger.warning("HuggingFace datasets not available, trying local files")
                return self._load_local_jsonl(data_path)
                
        except Exception as e:
            logger.error(f"Error loading IndicMSMARCO: {e}")
            return []
    
    def _load_ms_marco_xi(self, data_path: str, **kwargs) -> List[Dict[str, Any]]:
        """Load MS MARCO-XI dataset from HuggingFace."""
        try:
            # Load from HuggingFace datasets
            try:
                from datasets import load_dataset
                
                # If data_path is a language code, use it as config for MS MARCO-XI
                if data_path in ['as', 'bn', 'gu', 'hi', 'kn', 'ml', 'mr', 'ne', 'or', 'pa', 'sa', 'ta', 'te', 'ur']:
                    # Load both train and validation splits
                    train_data = load_dataset("ai4bharat/MSMARCO-XI", data_path, split="train", **kwargs)
                    try:
                        val_data = load_dataset("ai4bharat/MSMARCO-XI", data_path, split="validation", **kwargs)
                    except:
                        val_data = []
                    logger.info(f"Loaded MS MARCO-XI for language: {data_path}")
                else:
                    # Try as dataset name/path
                    train_data = load_dataset(data_path, split="train", **kwargs)
                    val_data = []
                
                # Combine train and validation data
                all_data = list(train_data) + (list(val_data) if val_data else [])
                
                # Convert to normalized format
                data = []
                for item in all_data:
                    # Handle passages which might be a dict with lists
                    passages = item.get('passages', {})
                    if isinstance(passages, dict):
                        translated_passages = passages.get('Translated_passages', [])
                        is_selected = passages.get('is_selected', [])
                    else:
                        translated_passages = []
                        is_selected = []
                    
                    # Find the selected passage (if any)
                    selected_passage = ""
                    if is_selected and translated_passages:
                        try:
                            selected_idx = is_selected.index(1) if 1 in is_selected else 0
                            selected_passage = translated_passages[selected_idx] if selected_idx < len(translated_passages) else ""
                        except (ValueError, IndexError):
                            selected_passage = translated_passages[0] if translated_passages else ""
                    
                    normalized_item = {
                        'id': str(item.get('query_id', '')),
                        'query': item.get('query', ''),
                        'passage': selected_passage,
                        'answer': item.get('Answer', item.get('answer', '')),
                        'language': item.get('target_lang', data_path if len(data_path) == 2 else 'unknown'),
                        'query_type': item.get('query_type', 'unknown'),
                        'relevance_score': 1.0,  # MS MARCO-XI doesn't have explicit relevance scores
                        'passages': translated_passages,  # Keep all passages for reference
                        'english_query': item.get('Eng_Query', ''),
                        'english_answer': item.get('Eng_Answer', ''),
                        'source': 'MSMARCO-XI',
                        'meta': item.get('meta', {})
                    }
                    data.append(normalized_item)
                
                return data
                
            except ImportError:
                logger.warning("HuggingFace datasets not available, trying local files")
                return self._load_local_jsonl(data_path)
                
        except Exception as e:
            logger.error(f"Error loading MS MARCO-XI: {e}")
            return []
    
    def _load_local_jsonl(self, data_path: str) -> List[Dict[str, Any]]:
        """Load local JSONL file."""
        try:
            data = []
            with open(data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line.strip()))
            return data
        except Exception as e:
            logger.error(f"Error loading local JSONL file {data_path}: {e}")
            return []
    
    def _load_custom_json(self, data_path: str, **kwargs) -> List[Dict[str, Any]]:
        """Load custom JSON dataset."""
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                if data_path.endswith('.jsonl'):
                    data = []
                    for line in f:
                        data.append(json.loads(line.strip()))
                    return data
                else:
                    return json.load(f)
        except Exception as e:
            logger.error(f"Error loading custom JSON: {e}")
            return []
    
    def _load_csv(self, data_path: str, **kwargs) -> List[Dict[str, Any]]:
        """Load CSV dataset."""
        try:
            df = pd.read_csv(data_path, **kwargs)
            return df.to_dict('records')
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            return []
    
    def split_data(self, 
                   data: List[Dict[str, Any]], 
                   train_ratio: float = 0.8, 
                   val_ratio: float = 0.1,
                   stratify_by: str = "language") -> Dict[str, List[Dict[str, Any]]]:
        """Split data into train/val/test sets with stratification.
        
        Args:
            data: Normalized data list
            train_ratio: Proportion for training
            val_ratio: Proportion for validation
            stratify_by: Field to stratify by
            
        Returns:
            Dictionary with 'train', 'val', 'test' splits
        """
        from collections import defaultdict
        import random
        
        # Group by stratification field
        grouped = defaultdict(list)
        for item in data:
            key = item.get(stratify_by, 'unknown')
            grouped[key].append(item)
        
        train_data, val_data, test_data = [], [], []
        
        for group, items in grouped.items():
            random.shuffle(items)
            n = len(items)
            
            train_end = int(n * train_ratio)
            val_end = train_end + int(n * val_ratio)
            
            train_data.extend(items[:train_end])
            val_data.extend(items[train_end:val_end])
            test_data.extend(items[val_end:])
        
        return {
            'train': train_data,
            'val': val_data,
            'test': test_data
        }
    
    def save_normalized_data(self, 
                           data: List[Dict[str, Any]], 
                           output_path: str,
                           format: str = "jsonl"):
        """Save normalized data to file."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "jsonl":
            with open(output_path, 'w', encoding='utf-8') as f:
                for item in data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
        elif format == "json":
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Saved {len(data)} items to {output_path}")


def create_sample_data(n_samples: int = 100) -> List[Dict[str, Any]]:
    """Create sample synthetic data for development/testing."""
    import random
    
    languages = ['hi', 'bn', 'as', 'or', 'en']
    sample_queries = [
        "What is the capital of India?",
        "How to apply for passport?",
        "Government scheme for farmers",
        "Education loan eligibility",
        "Healthcare benefits"
    ]
    
    sample_passages = [
        "New Delhi is the capital city of India and serves as the seat of government.",
        "To apply for a passport, you need to visit the passport office with required documents.",
        "The PM-KISAN scheme provides financial assistance to farmers across India.",
        "Education loans are available for students pursuing higher education with various eligibility criteria.",
        "Government healthcare schemes provide medical insurance and treatment facilities."
    ]
    
    data = []
    for i in range(n_samples):
        item = {
            "id": f"sample_{i}",
            "query": random.choice(sample_queries),
            "passage": random.choice(sample_passages),
            "answer": f"Sample answer {i}",
            "language": random.choice(languages),
            "source": "synthetic_sample",
            "meta": {"created": "development"}
        }
        data.append(item)
    
    return data