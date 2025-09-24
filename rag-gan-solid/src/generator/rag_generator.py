"""
RAG Generator implementation for multilingual answer generation.
"""
import torch
from typing import List, Dict, Any, Optional
import logging
from pathlib import Path

from ..generator.generator_base import GeneratorInterface, GeneratorConfig


logger = logging.getLogger(__name__)


class RAGGenerator(GeneratorInterface):
    """RAG Generator using multilingual language models."""
    
    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._initialize_model()
        
        logger.info(f"Initialized RAG generator with model: {config.model_name}")
    
    def _initialize_model(self):
        """Initialize the language model and tokenizer."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            
            # Load model
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32
            ).to(self.device)
            
            logger.info(f"Loaded model {self.config.model_name}")
            
        except ImportError:
            raise ImportError("transformers library is required")
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def generate(self, 
                query: str, 
                passages: List[Dict[str, Any]], 
                language: str, 
                **kwargs) -> str:
        """Generate answer from query and retrieved passages."""
        
        # Prepare context from passages
        context = self._prepare_context(passages, query, language)
        
        # Generate answer
        answer = self._generate_text(context, **kwargs)
        
        return answer
    
    def _prepare_context(self, 
                        passages: List[Dict[str, Any]], 
                        query: str, 
                        language: str) -> str:
        """Prepare context string from query and passages."""
        
        # Add language tag
        context_parts = [f"[LANG={language}]"]
        
        # Add query
        context_parts.append(f"Question: {query}")
        
        # Add passages with ranking info
        context_parts.append("Context:")
        for i, passage in enumerate(passages[:5]):  # Limit to top 5
            score = passage.get('retrieval_score', 0.0)
            text = passage.get('passage', passage.get('text', ''))
            context_parts.append(f"[{i+1}] (Score: {score:.3f}) {text}")
        
        context_parts.append("Answer:")
        
        return " ".join(context_parts)
    
    def _generate_text(self, context: str, **kwargs) -> str:
        """Generate text using the language model."""
        try:
            # Tokenize input
            inputs = self.tokenizer(
                context,
                max_length=self.config.max_context_tokens,
                padding=True,
                truncation=True,
                return_tensors="pt"
            ).to(self.device)
            
            # Generation parameters
            gen_kwargs = {
                "max_length": self.config.max_generation_length,
                "temperature": self.config.temperature,
                "top_p": self.config.top_p,
                "top_k": self.config.top_k,
                "num_beams": self.config.num_beams,
                "do_sample": self.config.do_sample,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "no_repeat_ngram_size": 3,
                "early_stopping": True
            }
            
            # Override with provided kwargs
            gen_kwargs.update(kwargs)
            
            # Generate
            self.model.eval()
            with torch.no_grad():
                outputs = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    **gen_kwargs
                )
            
            # Decode output
            generated_text = self.tokenizer.decode(
                outputs[0], 
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            # Clean up output (remove input context if present)
            if "Answer:" in generated_text:
                answer = generated_text.split("Answer:")[-1].strip()
            else:
                answer = generated_text.strip()
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating text: {e}")
            return "I apologize, but I couldn't generate an answer due to an error."
    
    def save(self, path: str) -> None:
        """Save generator model to disk."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.model and self.tokenizer:
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            
            # Save config
            import json
            with open(save_path / "generator_config.json", 'w') as f:
                json.dump(self.config.__dict__, f, indent=2)
        
        logger.info(f"Saved generator to {path}")
    
    def load(self, path: str) -> None:
        """Load generator model from disk."""
        load_path = Path(path)
        
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            
            # Load config
            import json
            with open(load_path / "generator_config.json", 'r') as f:
                config_dict = json.load(f)
                self.config = GeneratorConfig(**config_dict)
            
            # Load model and tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(load_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(load_path).to(self.device)
            
            logger.info(f"Loaded generator from {path}")
            
        except Exception as e:
            logger.error(f"Error loading generator: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        info = {
            "model_name": self.config.model_name,
            "device": str(self.device),
            "config": self.config.__dict__
        }
        
        if self.model:
            info["num_parameters"] = sum(p.numel() for p in self.model.parameters())
            info["trainable_parameters"] = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return info
    
    def batch_generate(self, 
                      queries: List[str],
                      passage_lists: List[List[Dict[str, Any]]],
                      languages: List[str],
                      **kwargs) -> List[str]:
        """Generate answers for multiple queries in batch."""
        
        # Prepare contexts
        contexts = []
        for query, passages, lang in zip(queries, passage_lists, languages):
            context = self._prepare_context(passages, query, lang)
            contexts.append(context)
        
        # Tokenize batch
        inputs = self.tokenizer(
            contexts,
            max_length=self.config.max_context_tokens,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generation parameters
        gen_kwargs = {
            "max_length": self.config.max_generation_length,
            "temperature": self.config.temperature,
            "num_beams": self.config.num_beams,
            "do_sample": self.config.do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "no_repeat_ngram_size": 3,
            "early_stopping": True
        }
        gen_kwargs.update(kwargs)
        
        # Generate
        self.model.eval()
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                **gen_kwargs
            )
        
        # Decode outputs
        answers = []
        for output in outputs:
            generated_text = self.tokenizer.decode(
                output, 
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            # Clean up
            if "Answer:" in generated_text:
                answer = generated_text.split("Answer:")[-1].strip()
            else:
                answer = generated_text.strip()
            
            answers.append(answer)
        
        return answers


class SyntheticQueryGenerator(GeneratorInterface):
    """Generator for creating synthetic queries from passages."""
    
    def __init__(self, config: GeneratorConfig):
        self.config = config
        self.model = None
        self.tokenizer = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self._initialize_model()
        
        logger.info(f"Initialized synthetic query generator")
    
    def _initialize_model(self):
        """Initialize the seq2seq model for query generation."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.model_name
            ).to(self.device)
            
        except Exception as e:
            logger.error(f"Error initializing synthetic generator: {e}")
            raise
    
    def generate_queries(self, 
                        passage: str, 
                        language: str, 
                        n_samples: int = 3,
                        **kwargs) -> List[str]:
        """Generate synthetic queries for a passage."""
        
        # Prepare input prompt
        prompt = f"[LANG={language}] Generate question for: {passage}"
        
        # Tokenize
        inputs = self.tokenizer(
            prompt,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Generation parameters for diversity
        gen_kwargs = {
            "max_length": 64,
            "num_return_sequences": n_samples,
            "temperature": 0.8,
            "top_p": 0.9,
            "do_sample": True,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "no_repeat_ngram_size": 2
        }
        gen_kwargs.update(kwargs)
        
        # Generate
        self.model.eval()
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                **gen_kwargs
            )
        
        # Decode queries
        queries = []
        for output in outputs:
            query = self.tokenizer.decode(
                output, 
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )
            
            # Clean up query
            if "Generate question for:" in query:
                query = query.split("Generate question for:")[-1].strip()
            
            if query and len(query) > 5:  # Basic quality filter
                queries.append(query)
        
        return queries[:n_samples]
    
    def generate(self, query: str, passages: List[Dict[str, Any]], language: str, **kwargs) -> str:
        """Interface compliance - not used for synthetic generation."""
        return ""
    
    def save(self, path: str) -> None:
        """Save synthetic generator."""
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        if self.model and self.tokenizer:
            self.model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
    
    def load(self, path: str) -> None:
        """Load synthetic generator."""
        load_path = Path(path)
        
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
            
            self.tokenizer = AutoTokenizer.from_pretrained(load_path)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(load_path).to(self.device)
            
        except Exception as e:
            logger.error(f"Error loading synthetic generator: {e}")
            raise
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_name": self.config.model_name,
            "device": str(self.device),
            "type": "synthetic_query_generator"
        }