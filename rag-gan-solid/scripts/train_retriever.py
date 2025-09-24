#!/usr/bin/env python3
"""
Training script for DPR retriever.
"""
import argparse
import logging
import yaml
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from ingest.dataset_loader import DatasetLoader, create_sample_data
from retriever.dpr_retriever import DPRRetriever
from retriever.retriever_base import RetrieverConfig


def setup_logging(level="INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/train_retriever.log'),
            logging.StreamHandler()
        ]
    )


def load_config(config_path):
    """Load configuration from YAML file."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def prepare_data(config):
    """Load and prepare training data."""
    loader = DatasetLoader()
    
    # Load dataset
    if config['data'].get('use_sample_data', False):
        print("Using sample data for development...")
        data = create_sample_data(n_samples=config['data'].get('sample_size', 1000))
    else:
        print("Loading real dataset...")
        data = loader.load_and_normalize(
            dataset_name=config['data']['dataset_name'],
            data_path=config['data']['dataset_path']
        )
    
    # Split data
    splits = loader.split_data(
        data=data,
        train_ratio=config['data'].get('train_ratio', 0.8),
        val_ratio=config['data'].get('val_ratio', 0.1),
        stratify_by=config['data'].get('stratify_by', 'language')
    )
    
    print(f"Data splits: Train={len(splits['train'])}, Val={len(splits['val'])}, Test={len(splits['test'])}")
    
    return splits


def train_retriever(config, data_splits):
    """Train the DPR retriever."""
    
    # Create retriever config
    retriever_config = RetrieverConfig(**config['retriever'])
    
    # Initialize retriever
    retriever = DPRRetriever(retriever_config)
    
    # Prepare passages (combine train and val for index building)
    all_passages = data_splits['train'] + data_splits['val']
    
    print(f"Building index with {len(all_passages)} passages...")
    
    # Fit retriever
    retriever.fit(
        passages=all_passages,
        model_name=config['retriever'].get('model_name', 'ai4bharat/indic-bert')
    )
    
    # Save model
    output_path = config['training']['output_path']
    Path(output_path).mkdir(parents=True, exist_ok=True)
    
    retriever.save(output_path)
    print(f"Saved retriever to {output_path}")
    
    return retriever


def evaluate_retriever(retriever, test_data, config):
    """Quick evaluation of the trained retriever."""
    
    print("Running quick evaluation...")
    
    # Sample a few test queries
    test_queries = [item for item in test_data if item.get('query')][:10]
    
    total_retrieved = 0
    for item in test_queries:
        query = item['query']
        language = item['language']
        
        # Retrieve passages
        results = retriever.retrieve(
            query=query,
            top_k=config['evaluation'].get('top_k', 5),
            language=language
        )
        
        total_retrieved += len(results)
        print(f"Query: {query[:50]}... | Retrieved: {len(results)} passages")
    
    print(f"Average passages retrieved: {total_retrieved / len(test_queries):.1f}")


def main():
    parser = argparse.ArgumentParser(description="Train DPR retriever")
    parser.add_argument("--config", type=str, default="config.yaml", help="Config file path")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level")
    parser.add_argument("--use-sample", action="store_true", help="Use sample data for testing")
    
    args = parser.parse_args()
    
    # Setup
    setup_logging(args.log_level)
    config = load_config(args.config)
    
    # Override sample data usage
    if args.use_sample:
        config['data']['use_sample_data'] = True
    
    print("=== Training DPR Retriever ===")
    print(f"Config: {args.config}")
    print(f"Output: {config['training']['output_path']}")
    
    try:
        # Prepare data
        data_splits = prepare_data(config)
        
        # Train retriever
        retriever = train_retriever(config, data_splits)
        
        # Quick evaluation
        evaluate_retriever(retriever, data_splits['test'], config)
        
        print("=== Training completed successfully! ===")
        
    except Exception as e:
        logging.error(f"Training failed: {e}")
        raise


if __name__ == "__main__":
    main()