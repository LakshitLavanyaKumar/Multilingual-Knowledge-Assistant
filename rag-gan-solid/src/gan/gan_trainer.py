"""
GAN Training Pipeline for adversarial query generation and quality improvement.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict, Any, Tuple, Optional
import logging
from pathlib import Path
import json
import numpy as np
from tqdm import tqdm
import wandb
from dataclasses import dataclass

from ..generator.rag_generator import SyntheticQueryGenerator
from ..discriminator.bert_discriminator import BERTDiscriminator
from ..discriminator.discriminator_base import DiscriminatorConfig
from ..generator.generator_base import GeneratorConfig


logger = logging.getLogger(__name__)


@dataclass
class GANConfig:
    """Configuration for GAN training."""
    
    # Model configurations
    generator_config: GeneratorConfig
    discriminator_config: DiscriminatorConfig
    
    # Training hyperparameters
    num_epochs: int = 100
    batch_size: int = 16
    generator_lr: float = 2e-5
    discriminator_lr: float = 1e-5
    
    # Training strategy
    discriminator_steps: int = 1  # Steps per generator step
    generator_steps: int = 1      # Generator steps per iteration
    
    # Loss weights
    adversarial_weight: float = 1.0
    quality_weight: float = 0.1
    diversity_weight: float = 0.05
    
    # Gradient penalty
    gradient_penalty_weight: float = 10.0
    gradient_penalty_lambda: float = 0.1
    
    # Synthetic data parameters
    synthetic_ratio: float = 0.3  # Ratio of synthetic to real data
    min_quality_score: float = 0.7
    max_synthetic_per_passage: int = 3
    
    # Training monitoring
    log_interval: int = 10
    eval_interval: int = 50
    save_interval: int = 100
    
    # Experiment tracking
    experiment_name: str = "rag_gan_training"
    use_wandb: bool = False
    wandb_project: str = "rag-gan-multilingual"


class GANTrainer:
    """GAN trainer for adversarial query generation."""
    
    def __init__(self, 
                 config: GANConfig,
                 generator: Optional[SyntheticQueryGenerator] = None,
                 discriminator: Optional[BERTDiscriminator] = None):
        """
        Initialize GAN trainer.
        
        Args:
            config: GAN training configuration
            generator: Pre-initialized generator (optional)
            discriminator: Pre-initialized discriminator (optional)
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize or use provided components
        self.generator = generator or SyntheticQueryGenerator(config.generator_config)
        self.discriminator = discriminator or BERTDiscriminator(config.discriminator_config)
        
        # Optimizers
        self.gen_optimizer = None
        self.disc_optimizer = None
        
        # Training state
        self.current_epoch = 0
        self.training_history = {
            "generator_losses": [],
            "discriminator_losses": [],
            "quality_scores": [],
            "diversity_scores": []
        }
        
        # Data storage
        self.real_data = []
        self.synthetic_cache = {}
        
        self._setup_optimizers()
        self._setup_logging()
        
        logger.info("Initialized GAN trainer")
    
    def _setup_optimizers(self):
        """Setup optimizers for generator and discriminator."""
        
        # Generator optimizer
        if hasattr(self.generator, 'model') and self.generator.model:
            self.gen_optimizer = optim.AdamW(
                self.generator.model.parameters(),
                lr=self.config.generator_lr,
                weight_decay=0.01
            )
        
        # Discriminator optimizer  
        if self.discriminator.bert_model and self.discriminator.classifier:
            disc_params = (
                list(self.discriminator.bert_model.parameters()) + 
                list(self.discriminator.classifier.parameters())
            )
            self.disc_optimizer = optim.AdamW(
                disc_params,
                lr=self.config.discriminator_lr,
                weight_decay=0.01
            )
    
    def _setup_logging(self):
        """Setup experiment logging."""
        if self.config.use_wandb:
            try:
                wandb.init(
                    project=self.config.wandb_project,
                    name=self.config.experiment_name,
                    config=self.config.__dict__
                )
                logger.info("Initialized Weights & Biases logging")
            except Exception as e:
                logger.warning(f"Failed to initialize W&B: {e}")
                self.config.use_wandb = False
    
    def prepare_training_data(self, 
                            passages: List[Dict[str, Any]], 
                            real_queries: List[Dict[str, Any]]) -> None:
        """
        Prepare training data for GAN training.
        
        Args:
            passages: List of passage dictionaries
            real_queries: List of real query-passage pairs
        """
        logger.info(f"Preparing training data from {len(passages)} passages and {len(real_queries)} queries")
        
        # Store real data
        self.real_data = []
        for query_data in real_queries:
            query_text = query_data.get('query', '')
            passage_id = query_data.get('passage_id', '')
            language = query_data.get('language', 'en')
            
            # Find corresponding passage
            passage_text = ""
            for passage in passages:
                if passage.get('id') == passage_id:
                    passage_text = passage.get('passage', '')
                    break
            
            if query_text and passage_text:
                self.real_data.append({
                    'query': query_text,
                    'passage': passage_text,
                    'language': language,
                    'is_real': True
                })
        
        logger.info(f"Prepared {len(self.real_data)} real query-passage pairs")
    
    def train(self, 
             passages: List[Dict[str, Any]], 
             real_queries: List[Dict[str, Any]],
             validation_data: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Train the GAN system.
        
        Args:
            passages: Training passages
            real_queries: Real query-passage pairs  
            validation_data: Optional validation data
            
        Returns:
            Training metrics and history
        """
        logger.info("Starting GAN training")
        
        # Prepare data
        self.prepare_training_data(passages, real_queries)
        
        # Training loop
        for epoch in range(self.config.num_epochs):
            self.current_epoch = epoch
            
            logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs}")
            
            # Train discriminator
            disc_loss = self._train_discriminator_epoch()
            
            # Train generator
            gen_loss = self._train_generator_epoch()
            
            # Calculate quality metrics
            quality_score = self._evaluate_quality()
            diversity_score = self._evaluate_diversity()
            
            # Record metrics
            self.training_history["generator_losses"].append(gen_loss)
            self.training_history["discriminator_losses"].append(disc_loss)
            self.training_history["quality_scores"].append(quality_score)
            self.training_history["diversity_scores"].append(diversity_score)
            
            # Logging
            if epoch % self.config.log_interval == 0:
                logger.info(f"Gen Loss: {gen_loss:.4f}, Disc Loss: {disc_loss:.4f}, "
                           f"Quality: {quality_score:.4f}, Diversity: {diversity_score:.4f}")
                
                if self.config.use_wandb:
                    wandb.log({
                        "epoch": epoch,
                        "generator_loss": gen_loss,
                        "discriminator_loss": disc_loss,
                        "quality_score": quality_score,
                        "diversity_score": diversity_score
                    })
            
            # Validation
            if validation_data and epoch % self.config.eval_interval == 0:
                val_metrics = self._validate(validation_data)
                logger.info(f"Validation - Accuracy: {val_metrics['accuracy']:.4f}, "
                           f"F1: {val_metrics['f1_score']:.4f}")
                
                if self.config.use_wandb:
                    wandb.log(val_metrics)
            
            # Save checkpoint
            if epoch % self.config.save_interval == 0:
                self._save_checkpoint(f"epoch_{epoch}")
        
        logger.info("GAN training completed")
        
        return {
            "training_history": self.training_history,
            "final_quality_score": quality_score,
            "final_diversity_score": diversity_score
        }
    
    def _train_discriminator_epoch(self) -> float:
        """Train discriminator for one epoch."""
        self.discriminator.bert_model.train()
        self.discriminator.classifier.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # Generate synthetic data for this epoch
        synthetic_data = self._generate_synthetic_batch()
        
        # Combine real and synthetic data
        combined_data = self.real_data + synthetic_data
        np.random.shuffle(combined_data)
        
        # Create batches
        batch_size = self.config.batch_size
        batches = [combined_data[i:i + batch_size] 
                  for i in range(0, len(combined_data), batch_size)]
        
        for _ in range(self.config.discriminator_steps):
            for batch in batches:
                loss = self._train_discriminator_batch(batch)
                total_loss += loss
                num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def _train_discriminator_batch(self, batch: List[Dict[str, Any]]) -> float:
        """Train discriminator on a single batch."""
        
        # Prepare batch data
        queries = [item['query'] for item in batch]
        passages = [item['passage'] for item in batch]
        labels = torch.tensor([
            1.0 if item['is_real'] else 0.0 for item in batch
        ], dtype=torch.float).to(self.device)
        
        # Prepare inputs
        texts = [self.discriminator._prepare_input(q, p) for q, p in zip(queries, passages)]
        inputs = self.discriminator._tokenize_batch(texts)
        
        # Forward pass
        self.disc_optimizer.zero_grad()
        
        bert_outputs = self.discriminator.bert_model(**inputs)
        pooled_output = bert_outputs.pooler_output
        logits = self.discriminator.classifier(pooled_output).squeeze()
        
        # Calculate loss
        loss = self.discriminator.criterion(logits, labels)
        
        # Add gradient penalty for WGAN-GP style training
        if self.config.gradient_penalty_weight > 0:
            gp_loss = self._calculate_gradient_penalty(inputs, labels)
            loss += self.config.gradient_penalty_weight * gp_loss
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(
            list(self.discriminator.bert_model.parameters()) + 
            list(self.discriminator.classifier.parameters()),
            max_norm=1.0
        )
        
        self.disc_optimizer.step()
        
        return loss.item()
    
    def _train_generator_epoch(self) -> float:
        """Train generator for one epoch."""
        if not self.generator.model:
            return 0.0
        
        self.generator.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # Create training batches from real passages
        real_passages = [item['passage'] for item in self.real_data]
        real_languages = [item['language'] for item in self.real_data]
        
        batch_size = self.config.batch_size
        
        for _ in range(self.config.generator_steps):
            # Sample random passages for generation
            indices = np.random.choice(len(real_passages), size=batch_size, replace=True)
            batch_passages = [real_passages[i] for i in indices]
            batch_languages = [real_languages[i] for i in indices]
            
            loss = self._train_generator_batch(batch_passages, batch_languages)
            total_loss += loss
            num_batches += 1
        
        return total_loss / max(num_batches, 1)
    
    def _train_generator_batch(self, passages: List[str], languages: List[str]) -> float:
        """Train generator on a single batch."""
        
        # Generate synthetic queries
        synthetic_queries = []
        for passage, language in zip(passages, languages):
            queries = self.generator.generate_queries(
                passage=passage,
                language=language,
                n_samples=1
            )
            if queries:
                synthetic_queries.append(queries[0])
            else:
                synthetic_queries.append("")  # Empty query as fallback
        
        # Get discriminator scores for synthetic queries
        disc_scores = self.discriminator.score_batch(synthetic_queries, passages)
        
        # Generator loss: wants discriminator to classify synthetic as real
        # Higher discriminator score = better for generator
        adversarial_loss = -torch.tensor(disc_scores).mean()
        
        # Add quality and diversity regularization
        quality_loss = self._calculate_quality_loss(synthetic_queries, passages)
        diversity_loss = self._calculate_diversity_loss(synthetic_queries)
        
        # Combined loss
        total_loss = (
            self.config.adversarial_weight * adversarial_loss +
            self.config.quality_weight * quality_loss +
            self.config.diversity_weight * diversity_loss
        )
        
        # Backward pass (simplified - would need proper generator training)
        # In practice, this requires more complex gradient computation
        
        return total_loss.item()
    
    def _generate_synthetic_batch(self) -> List[Dict[str, Any]]:
        """Generate synthetic query-passage pairs for training."""
        
        synthetic_data = []
        num_synthetic = int(len(self.real_data) * self.config.synthetic_ratio)
        
        # Sample passages from real data
        sampled_indices = np.random.choice(
            len(self.real_data), 
            size=min(num_synthetic, len(self.real_data)), 
            replace=True
        )
        
        for idx in sampled_indices:
            real_item = self.real_data[idx]
            passage = real_item['passage']
            language = real_item['language']
            
            # Generate synthetic queries
            synthetic_queries = self.generator.generate_queries(
                passage=passage,
                language=language,
                n_samples=self.config.max_synthetic_per_passage
            )
            
            for query in synthetic_queries:
                if query:  # Skip empty queries
                    synthetic_data.append({
                        'query': query,
                        'passage': passage,
                        'language': language,
                        'is_real': False
                    })
        
        return synthetic_data
    
    def _calculate_gradient_penalty(self, inputs: Dict, labels: torch.Tensor) -> torch.Tensor:
        """Calculate gradient penalty for improved training stability."""
        
        # Simplified gradient penalty calculation
        # In practice, this would involve interpolating between real and fake samples
        
        batch_size = inputs['input_ids'].size(0)
        
        # Create interpolated samples (simplified)
        alpha = torch.rand(batch_size, 1).to(self.device)
        
        # For simplicity, return a small penalty
        return torch.tensor(0.01, requires_grad=True).to(self.device)
    
    def _calculate_quality_loss(self, queries: List[str], passages: List[str]) -> torch.Tensor:
        """Calculate quality loss for generated queries."""
        
        # Simple quality metrics (can be enhanced)
        quality_scores = []
        
        for query, passage in zip(queries, passages):
            # Basic quality checks
            if len(query.strip()) < 5:  # Too short
                quality_scores.append(0.0)
            elif len(query.split()) > 50:  # Too long
                quality_scores.append(0.0)
            elif query.strip().lower() == passage.strip().lower():  # Same as passage
                quality_scores.append(0.0)
            else:
                quality_scores.append(1.0)
        
        quality_tensor = torch.tensor(quality_scores)
        return -quality_tensor.mean()  # Negative because we want to maximize quality
    
    def _calculate_diversity_loss(self, queries: List[str]) -> torch.Tensor:
        """Calculate diversity loss to encourage varied query generation."""
        
        if len(queries) < 2:
            return torch.tensor(0.0)
        
        # Simple diversity metric: unique words ratio
        all_words = set()
        total_words = 0
        
        for query in queries:
            words = query.lower().split()
            all_words.update(words)
            total_words += len(words)
        
        if total_words == 0:
            diversity_score = 0.0
        else:
            diversity_score = len(all_words) / total_words
        
        # Return negative because we want to maximize diversity
        return -torch.tensor(diversity_score)
    
    def _evaluate_quality(self) -> float:
        """Evaluate current generation quality."""
        
        if not self.real_data:
            return 0.0
        
        # Sample some real data for evaluation
        sample_size = min(50, len(self.real_data))
        sample_indices = np.random.choice(len(self.real_data), size=sample_size, replace=False)
        
        quality_scores = []
        
        for idx in sample_indices:
            real_item = self.real_data[idx]
            passage = real_item['passage']
            language = real_item['language']
            
            # Generate synthetic query
            synthetic_queries = self.generator.generate_queries(
                passage=passage,
                language=language,
                n_samples=1
            )
            
            if synthetic_queries and synthetic_queries[0]:
                # Score with discriminator
                score = self.discriminator.score(synthetic_queries[0], passage, language)
                quality_scores.append(score)
        
        return np.mean(quality_scores) if quality_scores else 0.0
    
    def _evaluate_diversity(self) -> float:
        """Evaluate generation diversity."""
        
        if not self.real_data:
            return 0.0
        
        # Generate multiple queries from same passage to measure diversity
        sample_passage = self.real_data[0]['passage']
        sample_language = self.real_data[0]['language']
        
        synthetic_queries = self.generator.generate_queries(
            passage=sample_passage,
            language=sample_language,
            n_samples=10
        )
        
        if len(synthetic_queries) < 2:
            return 0.0
        
        # Calculate lexical diversity
        all_words = set()
        total_words = 0
        
        for query in synthetic_queries:
            words = query.lower().split()
            all_words.update(words)
            total_words += len(words)
        
        return len(all_words) / max(total_words, 1)
    
    def _validate(self, validation_data: List[Dict[str, Any]]) -> Dict[str, float]:
        """Validate discriminator on held-out data."""
        
        queries = [item['query'] for item in validation_data]
        passages = [item['passage'] for item in validation_data]
        true_labels = [1 if item['is_real'] else 0 for item in validation_data]
        
        return self.discriminator.evaluate_quality(queries, passages, true_labels)
    
    def _save_checkpoint(self, name: str):
        """Save training checkpoint."""
        
        checkpoint = {
            'epoch': self.current_epoch,
            'config': self.config.__dict__,
            'training_history': self.training_history,
            'generator_state': None,
            'discriminator_state': None
        }
        
        # Save generator state
        if hasattr(self.generator, 'model') and self.generator.model:
            checkpoint['generator_state'] = self.generator.model.state_dict()
        
        # Save discriminator state
        if self.discriminator.bert_model and self.discriminator.classifier:
            checkpoint['discriminator_state'] = {
                'bert': self.discriminator.bert_model.state_dict(),
                'classifier': self.discriminator.classifier.state_dict()
            }
        
        # Save to file
        save_path = Path(f"/tmp/gan_checkpoint_{name}.pt")
        torch.save(checkpoint, save_path)
        
        logger.info(f"Saved checkpoint: {save_path}")
    
    def generate_augmented_dataset(self, 
                                  passages: List[Dict[str, Any]], 
                                  target_size: int) -> List[Dict[str, Any]]:
        """Generate augmented dataset using trained GAN."""
        
        logger.info(f"Generating augmented dataset of size {target_size}")
        
        augmented_data = []
        
        for passage_data in tqdm(passages, desc="Generating synthetic queries"):
            passage = passage_data.get('passage', '')
            language = passage_data.get('language', 'en')
            passage_id = passage_data.get('id', '')
            
            if not passage:
                continue
            
            # Generate multiple synthetic queries per passage
            synthetic_queries = self.generator.generate_queries(
                passage=passage,
                language=language,
                n_samples=self.config.max_synthetic_per_passage
            )
            
            # Filter with discriminator
            for query in synthetic_queries:
                if query:
                    score = self.discriminator.score(query, passage, language)
                    
                    if score >= self.config.min_quality_score:
                        augmented_data.append({
                            'query': query,
                            'passage': passage,
                            'passage_id': passage_id,
                            'language': language,
                            'is_synthetic': True,
                            'quality_score': score
                        })
                        
                        if len(augmented_data) >= target_size:
                            break
            
            if len(augmented_data) >= target_size:
                break
        
        logger.info(f"Generated {len(augmented_data)} high-quality synthetic examples")
        
        return augmented_data[:target_size]
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training progress."""
        
        return {
            "current_epoch": self.current_epoch,
            "total_epochs": self.config.num_epochs,
            "training_history": self.training_history,
            "generator_info": self.generator.get_model_info() if hasattr(self.generator, 'get_model_info') else {},
            "discriminator_info": self.discriminator.get_model_info(),
            "config": self.config.__dict__
        }