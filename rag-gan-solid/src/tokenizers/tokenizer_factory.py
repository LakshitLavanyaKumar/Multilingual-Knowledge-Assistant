"""
Multilingual tokenizer factory with support for IndicBERT, mBERT, and language-specific models.
"""
from typing import Dict, Any, Optional
import logging


logger = logging.getLogger(__name__)


class TokenizerFactory:
    """Factory class for creating language-appropriate tokenizers."""
    
    # Mapping of language codes to preferred tokenizer models
    TOKENIZER_MAP = {
        # Indic languages - prefer IndicBERT
        "hi": "ai4bharat/indic-bert",  # Hindi
        "bn": "ai4bharat/indic-bert",  # Bengali
        "te": "ai4bharat/indic-bert",  # Telugu
        "ta": "ai4bharat/indic-bert",  # Tamil
        "mr": "ai4bharat/indic-bert",  # Marathi
        "gu": "ai4bharat/indic-bert",  # Gujarati
        "kn": "ai4bharat/indic-bert",  # Kannada
        "ml": "ai4bharat/indic-bert",  # Malayalam
        "pa": "ai4bharat/indic-bert",  # Punjabi
        "as": "ai4bharat/indic-bert",  # Assamese
        "or": "ai4bharat/indic-bert",  # Odia
        "ur": "ai4bharat/indic-bert",  # Urdu
        
        # Default multilingual
        "en": "bert-base-multilingual-cased",
        "default": "bert-base-multilingual-cased",
        
        # Alternative models
        "mbert": "bert-base-multilingual-cased",
        "indicbert": "ai4bharat/indic-bert",
        "xlm-roberta": "xlm-roberta-base",
        "mt5": "google/mt5-small"
    }
    
    def __init__(self):
        self._tokenizer_cache = {}
    
    def get_tokenizer(self, 
                     language_code: str = "default", 
                     model_name: Optional[str] = None,
                     **kwargs):
        """Get tokenizer for specified language or model.
        
        Args:
            language_code: ISO language code (e.g., 'hi', 'bn', 'en')
            model_name: Specific model name (overrides language mapping)
            **kwargs: Additional tokenizer arguments
            
        Returns:
            HuggingFace tokenizer instance
        """
        # Determine model name
        if model_name:
            target_model = model_name
        else:
            target_model = self.TOKENIZER_MAP.get(language_code, self.TOKENIZER_MAP["default"])
        
        # Check cache first
        cache_key = f"{target_model}_{str(sorted(kwargs.items()))}"
        if cache_key in self._tokenizer_cache:
            return self._tokenizer_cache[cache_key]
        
        try:
            from transformers import AutoTokenizer
            
            # Default tokenizer arguments
            tokenizer_kwargs = {
                "use_fast": True,
                "add_prefix_space": False,
                **kwargs
            }
            
            tokenizer = AutoTokenizer.from_pretrained(target_model, **tokenizer_kwargs)
            
            # Cache the tokenizer
            self._tokenizer_cache[cache_key] = tokenizer
            
            logger.info(f"Loaded tokenizer {target_model} for language {language_code}")
            return tokenizer
            
        except Exception as e:
            logger.error(f"Error loading tokenizer {target_model}: {e}")
            # Fallback to basic multilingual
            if target_model != self.TOKENIZER_MAP["default"]:
                logger.info("Falling back to default multilingual tokenizer")
                return self.get_tokenizer("default", **kwargs)
            else:
                raise RuntimeError(f"Failed to load any tokenizer: {e}")
    
    def get_model_for_language(self, language_code: str) -> str:
        """Get the preferred model name for a language."""
        return self.TOKENIZER_MAP.get(language_code, self.TOKENIZER_MAP["default"])
    
    def tokenize_batch(self, 
                      texts: list, 
                      language_code: str = "default",
                      max_length: int = 512,
                      padding: bool = True,
                      truncation: bool = True,
                      return_tensors: str = "pt",
                      **kwargs):
        """Tokenize a batch of texts.
        
        Args:
            texts: List of text strings
            language_code: Language code for tokenizer selection
            max_length: Maximum sequence length
            padding: Whether to pad sequences
            truncation: Whether to truncate long sequences
            return_tensors: Format for returned tensors
            
        Returns:
            Tokenized batch with input_ids, attention_mask, etc.
        """
        tokenizer = self.get_tokenizer(language_code)
        
        return tokenizer(
            texts,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
            **kwargs
        )
    
    def add_special_tokens(self, 
                          tokenizer, 
                          special_tokens: Dict[str, str]) -> int:
        """Add special tokens to tokenizer and return number added.
        
        Args:
            tokenizer: Tokenizer instance
            special_tokens: Dictionary of special tokens to add
            
        Returns:
            Number of new tokens added
        """
        try:
            num_added = tokenizer.add_special_tokens(special_tokens)
            logger.info(f"Added {num_added} special tokens: {special_tokens}")
            return num_added
        except Exception as e:
            logger.error(f"Error adding special tokens: {e}")
            return 0
    
    def add_language_tokens(self, tokenizer, languages: list) -> int:
        """Add language-specific tokens to tokenizer.
        
        Args:
            tokenizer: Tokenizer instance
            languages: List of language codes
            
        Returns:
            Number of tokens added
        """
        lang_tokens = {
            "additional_special_tokens": [f"[LANG={lang}]" for lang in languages]
        }
        return self.add_special_tokens(tokenizer, lang_tokens)
    
    def clear_cache(self):
        """Clear tokenizer cache."""
        self._tokenizer_cache.clear()
        logger.info("Cleared tokenizer cache")
    
    def get_vocab_size(self, language_code: str = "default") -> int:
        """Get vocabulary size for a language's tokenizer."""
        tokenizer = self.get_tokenizer(language_code)
        return len(tokenizer)
    
    def encode_with_language_tag(self, 
                                text: str, 
                                language_code: str,
                                add_language_tag: bool = True,
                                **kwargs):
        """Encode text with optional language tag prefix.
        
        Args:
            text: Input text
            language_code: Language code
            add_language_tag: Whether to prepend language tag
            **kwargs: Additional encoding arguments
            
        Returns:
            Encoded text with optional language tag
        """
        if add_language_tag:
            tagged_text = f"[LANG={language_code}] {text}"
        else:
            tagged_text = text
        
        tokenizer = self.get_tokenizer(language_code)
        return tokenizer.encode(tagged_text, **kwargs)


class MultilingualTokenizer:
    """Wrapper class for handling multiple tokenizers simultaneously."""
    
    def __init__(self, languages: list):
        self.factory = TokenizerFactory()
        self.languages = languages
        self.tokenizers = {}
        
        # Pre-load tokenizers for all languages
        for lang in languages:
            self.tokenizers[lang] = self.factory.get_tokenizer(lang)
    
    def tokenize_multilingual_batch(self, 
                                   texts: list, 
                                   languages: list,
                                   **kwargs):
        """Tokenize texts using language-specific tokenizers.
        
        Args:
            texts: List of text strings
            languages: List of language codes (same length as texts)
            **kwargs: Tokenization arguments
            
        Returns:
            Dictionary with language-grouped tokenized results
        """
        from collections import defaultdict
        
        # Group texts by language
        lang_groups = defaultdict(list)
        lang_indices = defaultdict(list)
        
        for i, (text, lang) in enumerate(zip(texts, languages)):
            lang_groups[lang].append(text)
            lang_indices[lang].append(i)
        
        # Tokenize each language group
        results = {}
        for lang, lang_texts in lang_groups.items():
            tokenizer = self.tokenizers.get(lang, self.factory.get_tokenizer("default"))
            tokenized = tokenizer(lang_texts, **kwargs)
            results[lang] = {
                "tokenized": tokenized,
                "indices": lang_indices[lang]
            }
        
        return results


# Global factory instance
tokenizer_factory = TokenizerFactory()