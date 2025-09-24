"""
Augmentation Manager for synthetic data generation and dataset enhancement.
"""
from typing import List, Dict, Any, Optional, Tuple
import logging
import json
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter
import random
from tqdm import tqdm

from ..generator.rag_generator import SyntheticQueryGenerator
from ..discriminator.bert_discriminator import BERTDiscriminator
from ..gan.gan_trainer import GANTrainer, GANConfig


logger = logging.getLogger(__name__)


class AugmentationConfig:
    """Configuration for data augmentation."""
    
    def __init__(self,
                 target_augmentation_ratio: float = 0.5,
                 min_quality_score: float = 0.7,
                 max_synthetic_per_passage: int = 3,
                 min_passage_length: int = 50,
                 max_passage_length: int = 1000,
                 diversity_threshold: float = 0.3,
                 language_balance_weight: float = 0.2,
                 quality_weight: float = 0.8,
                 batch_size: int = 32,
                 save_intermediate: bool = True,
                 output_format: str = "json",  # json, jsonl, csv
                 **kwargs):
        
        self.target_augmentation_ratio = target_augmentation_ratio
        self.min_quality_score = min_quality_score
        self.max_synthetic_per_passage = max_synthetic_per_passage
        self.min_passage_length = min_passage_length
        self.max_passage_length = max_passage_length
        self.diversity_threshold = diversity_threshold
        self.language_balance_weight = language_balance_weight
        self.quality_weight = quality_weight
        self.batch_size = batch_size
        self.save_intermediate = save_intermediate
        self.output_format = output_format
        
        # Store additional config
        for key, value in kwargs.items():
            setattr(self, key, value)


class AugmentationManager:
    """Manager for comprehensive data augmentation using GAN-based generation."""
    
    def __init__(self, 
                 config: AugmentationConfig,
                 generator: SyntheticQueryGenerator,
                 discriminator: BERTDiscriminator,
                 gan_trainer: Optional[GANTrainer] = None):
        """
        Initialize augmentation manager.
        
        Args:
            config: Augmentation configuration
            generator: Trained synthetic query generator
            discriminator: Trained discriminator for quality filtering
            gan_trainer: Optional GAN trainer for advanced augmentation
        """
        self.config = config
        self.generator = generator
        self.discriminator = discriminator
        self.gan_trainer = gan_trainer
        
        # Data tracking
        self.original_data = []
        self.synthetic_data = []
        self.augmented_dataset = []
        
        # Quality metrics
        self.generation_stats = {
            "total_generated": 0,
            "accepted": 0,
            "rejected_quality": 0,
            "rejected_diversity": 0,
            "rejected_length": 0
        }
        
        logger.info("Initialized augmentation manager")
    
    def augment_dataset(self, 
                       original_dataset: List[Dict[str, Any]],
                       passages: List[Dict[str, Any]],
                       target_size: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Augment dataset with synthetic query-passage pairs.
        
        Args:
            original_dataset: Original query-passage pairs
            passages: Available passages for generation
            target_size: Target size of augmented dataset
            
        Returns:
            Augmented dataset with original + synthetic data
        """
        logger.info(f"Starting dataset augmentation from {len(original_dataset)} original samples")
        
        # Store original data
        self.original_data = original_dataset.copy()
        
        # Calculate target synthetic data size
        if target_size is None:
            target_synthetic = int(len(original_dataset) * self.config.target_augmentation_ratio)
        else:
            target_synthetic = max(0, target_size - len(original_dataset))
        
        logger.info(f"Target synthetic samples: {target_synthetic}")
        
        # Analyze original data distribution
        data_analysis = self._analyze_data_distribution(original_dataset)
        
        # Generate synthetic data
        synthetic_data = self._generate_synthetic_data(
            passages=passages,
            target_size=target_synthetic,
            distribution_guide=data_analysis
        )
        
        # Quality filtering
        filtered_synthetic = self._filter_synthetic_data(synthetic_data)
        
        # Diversity filtering
        diverse_synthetic = self._ensure_diversity(filtered_synthetic)
        
        # Balance across languages
        balanced_synthetic = self._balance_languages(diverse_synthetic, data_analysis)
        
        # Combine original and synthetic data
        self.augmented_dataset = self._merge_datasets(original_dataset, balanced_synthetic)
        
        # Generate augmentation report
        report = self._generate_augmentation_report()
        
        logger.info(f"Augmentation completed. Final dataset size: {len(self.augmented_dataset)}")
        logger.info(f"Added {len(balanced_synthetic)} synthetic samples")
        
        return self.augmented_dataset, report
    
    def _analyze_data_distribution(self, dataset: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Analyze distribution of original dataset."""
        
        analysis = {
            "language_distribution": defaultdict(int),
            "query_length_stats": [],
            "passage_length_stats": [],
            "query_types": defaultdict(int),
            "total_samples": len(dataset)
        }
        
        for item in dataset:
            language = item.get('language', 'unknown')
            query = item.get('query', '')
            passage = item.get('passage', '')
            query_type = item.get('query_type', 'unknown')
            
            analysis["language_distribution"][language] += 1
            analysis["query_length_stats"].append(len(query.split()))
            analysis["passage_length_stats"].append(len(passage.split()))
            analysis["query_types"][query_type] += 1
        
        # Calculate statistics
        analysis["avg_query_length"] = np.mean(analysis["query_length_stats"]) if analysis["query_length_stats"] else 0
        analysis["avg_passage_length"] = np.mean(analysis["passage_length_stats"]) if analysis["passage_length_stats"] else 0
        
        logger.info(f"Data analysis: {dict(analysis['language_distribution'])}")
        
        return analysis
    
    def _generate_synthetic_data(self, 
                               passages: List[Dict[str, Any]],
                               target_size: int,
                               distribution_guide: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate synthetic query-passage pairs."""
        
        logger.info(f"Generating {target_size} synthetic samples")
        
        synthetic_data = []
        attempts = 0
        max_attempts = target_size * 3  # Allow multiple attempts per target
        
        # Filter and prepare passages
        valid_passages = self._filter_passages_for_generation(passages)
        
        if not valid_passages:
            logger.warning("No valid passages for synthetic generation")
            return []
        
        # Generate with progress tracking
        with tqdm(total=target_size, desc="Generating synthetic data") as pbar:
            while len(synthetic_data) < target_size and attempts < max_attempts:
                # Sample passage
                passage_data = random.choice(valid_passages)
                passage = passage_data.get('passage', '')
                language = passage_data.get('language', 'en')
                passage_id = passage_data.get('id', f"synth_{attempts}")
                
                # Generate queries for this passage
                try:
                    synthetic_queries = self.generator.generate_queries(
                        passage=passage,
                        language=language,
                        n_samples=min(self.config.max_synthetic_per_passage, 
                                    target_size - len(synthetic_data))
                    )
                    
                    # Process generated queries
                    for query in synthetic_queries:
                        if query and len(synthetic_data) < target_size:
                            synthetic_item = {
                                'query': query,
                                'passage': passage,
                                'passage_id': passage_id,
                                'language': language,
                                'is_synthetic': True,
                                'generation_method': 'synthetic_query_generator',
                                'source_passage_id': passage_data.get('id', '')
                            }
                            
                            synthetic_data.append(synthetic_item)
                            pbar.update(1)
                            
                            self.generation_stats["total_generated"] += 1
                
                except Exception as e:
                    logger.warning(f"Error generating synthetic queries: {e}")
                
                attempts += 1
        
        logger.info(f"Generated {len(synthetic_data)} synthetic samples in {attempts} attempts")
        
        return synthetic_data
    
    def _filter_passages_for_generation(self, passages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter passages suitable for synthetic generation."""
        
        valid_passages = []
        
        for passage_data in passages:
            passage = passage_data.get('passage', '')
            
            # Length filtering
            passage_length = len(passage.split())
            if (passage_length < self.config.min_passage_length or 
                passage_length > self.config.max_passage_length):
                continue
            
            # Quality filtering (basic checks)
            if not passage.strip():
                continue
            
            # Remove passages that are too repetitive
            words = passage.lower().split()
            if len(set(words)) / len(words) < 0.3:  # Less than 30% unique words
                continue
            
            valid_passages.append(passage_data)
        
        logger.info(f"Filtered to {len(valid_passages)} valid passages from {len(passages)}")
        
        return valid_passages
    
    def _filter_synthetic_data(self, synthetic_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Filter synthetic data based on quality scores."""
        
        logger.info("Filtering synthetic data by quality")
        
        filtered_data = []
        
        # Batch processing for efficiency
        batch_size = self.config.batch_size
        
        for i in range(0, len(synthetic_data), batch_size):
            batch = synthetic_data[i:i + batch_size]
            
            # Prepare batch data
            queries = [item['query'] for item in batch]
            passages = [item['passage'] for item in batch]
            languages = [item['language'] for item in batch]
            
            # Get quality scores
            try:
                quality_scores = self.discriminator.score_batch(queries, passages, languages)
                
                # Filter based on quality threshold
                for item, score in zip(batch, quality_scores):
                    if score >= self.config.min_quality_score:
                        item['quality_score'] = score
                        filtered_data.append(item)
                        self.generation_stats["accepted"] += 1
                    else:
                        self.generation_stats["rejected_quality"] += 1
                        
            except Exception as e:
                logger.warning(f"Error in quality filtering: {e}")
                # Fallback: keep data without scores
                for item in batch:
                    item['quality_score'] = 0.5  # Neutral score
                    filtered_data.append(item)
        
        logger.info(f"Quality filtering: {len(filtered_data)}/{len(synthetic_data)} samples passed")
        
        return filtered_data
    
    def _ensure_diversity(self, synthetic_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Ensure diversity in synthetic data."""
        
        logger.info("Ensuring diversity in synthetic data")
        
        diverse_data = []
        query_signatures = set()
        
        for item in synthetic_data:
            query = item['query'].lower().strip()
            
            # Create query signature (simplified)
            words = query.split()
            if len(words) >= 3:
                signature = tuple(sorted(words[:3]))  # First 3 words, sorted
            else:
                signature = tuple(sorted(words))
            
            # Check diversity
            if signature not in query_signatures:
                query_signatures.add(signature)
                diverse_data.append(item)
                
            elif len(diverse_data) < len(synthetic_data) * 0.8:  # Allow some similarity
                # Calculate similarity with existing queries
                is_diverse = self._check_query_diversity(query, diverse_data)
                
                if is_diverse:
                    diverse_data.append(item)
                else:
                    self.generation_stats["rejected_diversity"] += 1
            else:
                self.generation_stats["rejected_diversity"] += 1
        
        logger.info(f"Diversity filtering: {len(diverse_data)}/{len(synthetic_data)} samples kept")
        
        return diverse_data
    
    def _check_query_diversity(self, query: str, existing_data: List[Dict[str, Any]]) -> bool:
        """Check if query is diverse enough compared to existing data."""
        
        query_words = set(query.lower().split())
        
        # Sample some existing queries for comparison
        sample_size = min(50, len(existing_data))
        sample_indices = random.sample(range(len(existing_data)), sample_size)
        
        for idx in sample_indices:
            existing_query = existing_data[idx]['query'].lower()
            existing_words = set(existing_query.split())
            
            # Calculate Jaccard similarity
            if existing_words:
                similarity = len(query_words.intersection(existing_words)) / len(query_words.union(existing_words))
                
                if similarity > (1 - self.config.diversity_threshold):
                    return False
        
        return True
    
    def _balance_languages(self, 
                          synthetic_data: List[Dict[str, Any]], 
                          distribution_guide: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Balance synthetic data across languages."""
        
        logger.info("Balancing synthetic data across languages")
        
        # Group by language
        language_groups = defaultdict(list)
        for item in synthetic_data:
            language = item['language']
            language_groups[language].append(item)
        
        # Calculate target distribution
        original_dist = distribution_guide["language_distribution"]
        total_original = distribution_guide["total_samples"]
        
        balanced_data = []
        
        for language, original_count in original_dist.items():
            if language not in language_groups:
                continue
            
            # Calculate target synthetic count for this language
            target_ratio = original_count / total_original
            available_synthetic = language_groups[language]
            
            # Apply language balance weight
            target_count = int(len(synthetic_data) * target_ratio * self.config.language_balance_weight)
            actual_count = min(target_count, len(available_synthetic))
            
            # Select best quality samples for this language
            available_synthetic.sort(key=lambda x: x.get('quality_score', 0), reverse=True)
            selected = available_synthetic[:actual_count]
            
            balanced_data.extend(selected)
            
            logger.info(f"Language {language}: selected {len(selected)}/{len(available_synthetic)} samples")
        
        return balanced_data
    
    def _merge_datasets(self, 
                       original_data: List[Dict[str, Any]], 
                       synthetic_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Merge original and synthetic datasets."""
        
        # Mark original data
        for item in original_data:
            item['is_synthetic'] = False
        
        # Combine datasets
        merged_data = original_data + synthetic_data
        
        # Shuffle for training
        random.shuffle(merged_data)
        
        logger.info(f"Merged dataset: {len(original_data)} original + {len(synthetic_data)} synthetic = {len(merged_data)} total")
        
        return merged_data
    
    def _generate_augmentation_report(self) -> Dict[str, Any]:
        """Generate comprehensive augmentation report."""
        
        report = {
            "augmentation_summary": {
                "original_samples": len(self.original_data),
                "synthetic_samples": len(self.synthetic_data),
                "final_dataset_size": len(self.augmented_dataset),
                "augmentation_ratio": len(self.synthetic_data) / len(self.original_data) if self.original_data else 0
            },
            "generation_statistics": self.generation_stats.copy(),
            "quality_metrics": {},
            "language_distribution": {},
            "config": self.config.__dict__
        }
        
        # Language distribution in final dataset
        lang_dist = defaultdict(int)
        synthetic_lang_dist = defaultdict(int)
        
        for item in self.augmented_dataset:
            language = item.get('language', 'unknown')
            lang_dist[language] += 1
            
            if item.get('is_synthetic', False):
                synthetic_lang_dist[language] += 1
        
        report["language_distribution"] = {
            "total": dict(lang_dist),
            "synthetic": dict(synthetic_lang_dist)
        }
        
        # Quality metrics for synthetic data
        if self.synthetic_data:
            quality_scores = [item.get('quality_score', 0) for item in self.synthetic_data]
            report["quality_metrics"] = {
                "mean_quality_score": np.mean(quality_scores),
                "min_quality_score": np.min(quality_scores),
                "max_quality_score": np.max(quality_scores),
                "std_quality_score": np.std(quality_scores)
            }
        
        return report
    
    def save_augmented_dataset(self, output_path: str, include_metadata: bool = True) -> None:
        """Save augmented dataset to file."""
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Prepare data for saving
        save_data = []
        for item in self.augmented_dataset:
            save_item = item.copy()
            
            # Optionally remove metadata
            if not include_metadata:
                metadata_keys = ['generation_method', 'source_passage_id', 'quality_score']
                for key in metadata_keys:
                    save_item.pop(key, None)
            
            save_data.append(save_item)
        
        # Save based on format
        if self.config.output_format == "json":
            with open(output_path.with_suffix('.json'), 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        elif self.config.output_format == "jsonl":
            with open(output_path.with_suffix('.jsonl'), 'w', encoding='utf-8') as f:
                for item in save_data:
                    f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        else:  # Default to JSON
            with open(output_path.with_suffix('.json'), 'w', encoding='utf-8') as f:
                json.dump(save_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved augmented dataset to {output_path}")
    
    def get_augmentation_statistics(self) -> Dict[str, Any]:
        """Get detailed augmentation statistics."""
        
        stats = {
            "dataset_sizes": {
                "original": len(self.original_data),
                "synthetic_generated": self.generation_stats["total_generated"],
                "synthetic_accepted": len(self.synthetic_data),
                "final_augmented": len(self.augmented_dataset)
            },
            "filtering_statistics": self.generation_stats.copy(),
            "acceptance_rates": {}
        }
        
        # Calculate acceptance rates
        total_generated = self.generation_stats["total_generated"]
        if total_generated > 0:
            stats["acceptance_rates"] = {
                "overall_acceptance": self.generation_stats["accepted"] / total_generated,
                "quality_rejection_rate": self.generation_stats["rejected_quality"] / total_generated,
                "diversity_rejection_rate": self.generation_stats["rejected_diversity"] / total_generated
            }
        
        return stats