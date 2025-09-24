"""
BERT-based discriminator for real vs synthetic query-passage classification.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Any, Tuple, Optional
import logging
from pathlib import Path
import json
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm

from .discriminator_base import DiscriminatorInterface, DiscriminatorConfig
from ..tokenizers.tokenizer_factory import tokenizer_factory


logger = logging.getLogger(__name__)


class BERTDiscriminator(DiscriminatorInterface):
    """BERT-based discriminator for query-passage authenticity classification."""
    
    def __init__(self, config: DiscriminatorConfig):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Model components
        self.bert_model = None
        self.classifier = None
        self.tokenizer = None
        
        # Training components
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Metrics tracking
        self.training_history = []
        
        self._initialize_model()
        
        logger.info(f"Initialized BERT discriminator with model: {config.model_name}")
    
    def _initialize_model(self):
        """Initialize BERT model and classification head."""
        try:
            from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            
            # Load BERT model
            self.bert_model = AutoModel.from_pretrained(
                self.config.model_name,
                output_hidden_states=False,
                output_attentions=False
            ).to(self.device)
            
            # Classification head
            hidden_size = self.bert_model.config.hidden_size
            self.classifier = nn.Sequential(
                nn.Dropout(self.config.dropout),
                nn.Linear(hidden_size, hidden_size // 2),
                nn.ReLU(),
                nn.Dropout(self.config.dropout),
                nn.Linear(hidden_size // 2, 1)  # Binary classification
            ).to(self.device)
            
            # Initialize optimizer
            self.optimizer = torch.optim.AdamW(
                list(self.bert_model.parameters()) + list(self.classifier.parameters()),
                lr=self.config.learning_rate,
                weight_decay=0.01
            )
            
            logger.info(f"Loaded BERT model: {self.config.model_name}")
            
        except ImportError:
            raise ImportError("transformers library is required for BERT discriminator")
        except Exception as e:
            logger.error(f"Error initializing BERT discriminator: {e}")
            raise
    
    def _prepare_input(self, query: str, passage: str) -> str:
        """Prepare query-passage input for BERT."""
        # Format: [CLS] query [SEP] passage [SEP]
        return f"{query} [SEP] {passage}"
    
    def _tokenize_batch(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Tokenize batch of query-passage pairs."""
        inputs = self.tokenizer(
            texts,
            max_length=self.config.max_seq_length,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )
        
        return {k: v.to(self.device) for k, v in inputs.items()}
    
    def score(self, query: str, passage: str, language: str = None) -> float:
        """Score query-passage pair for authenticity."""
        self.bert_model.eval()
        self.classifier.eval()
        
        with torch.no_grad():
            # Prepare input
            text = self._prepare_input(query, passage)
            inputs = self._tokenize_batch([text])
            
            # Forward pass
            bert_outputs = self.bert_model(**inputs)
            pooled_output = bert_outputs.pooler_output
            
            # Classification
            logits = self.classifier(pooled_output)
            score = torch.sigmoid(logits).item()
            
            return score
    
    def score_batch(self, 
                   queries: List[str], 
                   passages: List[str], 
                   languages: List[str] = None) -> List[float]:
        """Score multiple query-passage pairs."""
        self.bert_model.eval()
        self.classifier.eval()
        
        # Prepare inputs
        texts = [self._prepare_input(q, p) for q, p in zip(queries, passages)]
        
        scores = []
        batch_size = self.config.batch_size
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                inputs = self._tokenize_batch(batch_texts)
                
                # Forward pass
                bert_outputs = self.bert_model(**inputs)
                pooled_output = bert_outputs.pooler_output
                
                # Classification
                logits = self.classifier(pooled_output)
                batch_scores = torch.sigmoid(logits).squeeze().tolist()
                
                # Handle single item case
                if isinstance(batch_scores, float):
                    batch_scores = [batch_scores]
                
                scores.extend(batch_scores)
        
        return scores
    
    def train(self, 
             real_pairs: List[Tuple[str, str]], 
             fake_pairs: List[Tuple[str, str]],
             languages: List[str] = None,
             validation_split: float = 0.1,
             **kwargs) -> Dict[str, Any]:
        """Train discriminator on real vs synthetic pairs."""
        
        logger.info(f"Training discriminator on {len(real_pairs)} real and {len(fake_pairs)} fake pairs")
        
        # Prepare training data
        train_data, val_data = self._prepare_training_data(
            real_pairs, fake_pairs, languages, validation_split
        )
        
        # Training loop
        train_metrics = self._train_epochs(train_data, val_data)
        
        logger.info("Training completed")
        return train_metrics
    
    def _prepare_training_data(self, 
                              real_pairs: List[Tuple[str, str]], 
                              fake_pairs: List[Tuple[str, str]],
                              languages: List[str] = None,
                              validation_split: float = 0.1) -> Tuple[List, List]:
        """Prepare and split training data."""
        
        # Combine data with labels
        all_data = []
        
        # Real pairs (label = 1)
        for query, passage in real_pairs:
            text = self._prepare_input(query, passage)
            all_data.append((text, 1.0))
        
        # Fake pairs (label = 0)
        for query, passage in fake_pairs:
            text = self._prepare_input(query, passage)
            all_data.append((text, 0.0))
        
        # Shuffle data
        np.random.shuffle(all_data)
        
        # Split train/validation
        val_size = int(len(all_data) * validation_split)
        train_data = all_data[val_size:]
        val_data = all_data[:val_size]
        
        logger.info(f"Training data: {len(train_data)}, Validation data: {len(val_data)}")
        
        return train_data, val_data
    
    def _train_epochs(self, train_data: List, val_data: List) -> Dict[str, Any]:
        """Execute training epochs."""
        
        train_metrics = {
            "train_losses": [],
            "val_losses": [],
            "val_accuracies": [],
            "val_f1_scores": []
        }
        
        best_val_f1 = 0.0
        
        for epoch in range(self.config.epochs):
            logger.info(f"Epoch {epoch + 1}/{self.config.epochs}")
            
            # Training phase
            train_loss = self._train_epoch(train_data)
            
            # Validation phase
            val_loss, val_acc, val_f1 = self._validate_epoch(val_data)
            
            # Record metrics
            train_metrics["train_losses"].append(train_loss)
            train_metrics["val_losses"].append(val_loss)
            train_metrics["val_accuracies"].append(val_acc)
            train_metrics["val_f1_scores"].append(val_f1)
            
            logger.info(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                       f"Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
            
            # Save best model
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
                self._save_checkpoint("best_model")
        
        # Store training history
        self.training_history.append(train_metrics)
        
        return train_metrics
    
    def _train_epoch(self, train_data: List) -> float:
        """Train for one epoch."""
        self.bert_model.train()
        self.classifier.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # Create batches
        batch_size = self.config.batch_size
        batches = [train_data[i:i + batch_size] for i in range(0, len(train_data), batch_size)]
        
        for batch in tqdm(batches, desc="Training"):
            # Prepare batch
            texts = [item[0] for item in batch]
            labels = torch.tensor([item[1] for item in batch], dtype=torch.float).to(self.device)
            
            # Tokenize
            inputs = self._tokenize_batch(texts)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            bert_outputs = self.bert_model(**inputs)
            pooled_output = bert_outputs.pooler_output
            
            logits = self.classifier(pooled_output).squeeze()
            
            # Calculate loss
            loss = self.criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                list(self.bert_model.parameters()) + list(self.classifier.parameters()), 
                max_norm=1.0
            )
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def _validate_epoch(self, val_data: List) -> Tuple[float, float, float]:
        """Validate for one epoch."""
        self.bert_model.eval()
        self.classifier.eval()
        
        total_loss = 0.0
        all_predictions = []
        all_labels = []
        
        batch_size = self.config.batch_size
        batches = [val_data[i:i + batch_size] for i in range(0, len(val_data), batch_size)]
        
        with torch.no_grad():
            for batch in batches:
                # Prepare batch
                texts = [item[0] for item in batch]
                labels = torch.tensor([item[1] for item in batch], dtype=torch.float).to(self.device)
                
                # Tokenize
                inputs = self._tokenize_batch(texts)
                
                # Forward pass
                bert_outputs = self.bert_model(**inputs)
                pooled_output = bert_outputs.pooler_output
                
                logits = self.classifier(pooled_output).squeeze()
                
                # Calculate loss
                loss = self.criterion(logits, labels)
                total_loss += loss.item()
                
                # Predictions
                predictions = (torch.sigmoid(logits) > self.config.threshold).float()
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(batches)
        accuracy = accuracy_score(all_labels, all_predictions)
        _, _, f1, _ = precision_recall_fscore_support(all_labels, all_predictions, average='binary')
        
        return avg_loss, accuracy, f1
    
    def _save_checkpoint(self, name: str):
        """Save model checkpoint."""
        checkpoint = {
            'bert_state_dict': self.bert_model.state_dict(),
            'classifier_state_dict': self.classifier.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config.__dict__
        }
        
        # Save to temporary location (would be proper path in production)
        torch.save(checkpoint, f"/tmp/{name}_discriminator.pt")
    
    def evaluate_quality(self, 
                        queries: List[str], 
                        passages: List[str],
                        true_labels: List[int]) -> Dict[str, float]:
        """Evaluate discriminator quality on labeled data."""
        
        # Get predictions
        scores = self.score_batch(queries, passages)
        predictions = [1 if score > self.config.threshold else 0 for score in scores]
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='binary'
        )
        
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "threshold": self.config.threshold
        }
    
    def filter_synthetic_data(self, 
                             synthetic_pairs: List[Tuple[str, str]], 
                             min_score: float = None) -> List[Tuple[str, str]]:
        """Filter synthetic data based on quality scores."""
        
        if min_score is None:
            min_score = self.config.threshold
        
        # Score all pairs
        queries = [pair[0] for pair in synthetic_pairs]
        passages = [pair[1] for pair in synthetic_pairs]
        scores = self.score_batch(queries, passages)
        
        # Filter based on score
        filtered_pairs = []
        for pair, score in zip(synthetic_pairs, scores):
            if score >= min_score:
                filtered_pairs.append(pair)
        
        logger.info(f"Filtered {len(filtered_pairs)}/{len(synthetic_pairs)} synthetic pairs "
                   f"(min_score={min_score:.3f})")
        
        return filtered_pairs
    
    def save(self, path: str) -> None:
        """Save discriminator model to disk."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save model weights
        if self.bert_model and self.classifier:
            torch.save({
                'bert_state_dict': self.bert_model.state_dict(),
                'classifier_state_dict': self.classifier.state_dict(),
                'config': self.config.__dict__,
                'training_history': self.training_history
            }, save_path / "discriminator_model.pt")
        
        # Save config
        with open(save_path / "discriminator_config.json", 'w') as f:
            json.dump(self.config.__dict__, f, indent=2)
        
        logger.info(f"Saved discriminator to {path}")
    
    def load(self, path: str) -> None:
        """Load discriminator model from disk."""
        load_path = Path(path)
        
        try:
            # Load config
            with open(load_path / "discriminator_config.json", 'r') as f:
                config_dict = json.load(f)
                self.config = DiscriminatorConfig(**config_dict)
            
            # Initialize model with loaded config
            self._initialize_model()
            
            # Load weights
            checkpoint = torch.load(
                load_path / "discriminator_model.pt", 
                map_location=self.device
            )
            
            self.bert_model.load_state_dict(checkpoint['bert_state_dict'])
            self.classifier.load_state_dict(checkpoint['classifier_state_dict'])
            
            if 'training_history' in checkpoint:
                self.training_history = checkpoint['training_history']
            
            logger.info(f"Loaded discriminator from {path}")
            
        except Exception as e:
            logger.error(f"Error loading discriminator: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = {
            "model_name": self.config.model_name,
            "device": str(self.device),
            "config": self.config.__dict__,
            "threshold": self.config.threshold
        }
        
        if self.bert_model and self.classifier:
            bert_params = sum(p.numel() for p in self.bert_model.parameters())
            classifier_params = sum(p.numel() for p in self.classifier.parameters())
            
            info.update({
                "bert_parameters": bert_params,
                "classifier_parameters": classifier_params,
                "total_parameters": bert_params + classifier_params,
                "trainable_parameters": sum(
                    p.numel() for p in list(self.bert_model.parameters()) + list(self.classifier.parameters())
                    if p.requires_grad
                )
            })
        
        return info