"""
Comprehensive evaluation framework for RAG-GAN system.
"""
import torch
from typing import List, Dict, Any, Optional, Tuple
import logging
import numpy as np
from pathlib import Path
import json
from collections import defaultdict
import time
from dataclasses import dataclass
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from ..retriever.retriever_base import RetrieverInterface
from ..generator.generator_base import GeneratorInterface
from ..discriminator.discriminator_base import DiscriminatorInterface
from ..serve.orchestrator import RAGOrchestrator


logger = logging.getLogger(__name__)


@dataclass
class EvaluationConfig:
    """Configuration for evaluation framework."""
    
    # Retrieval evaluation
    retrieval_metrics: List[str] = None
    retrieval_k_values: List[int] = None
    
    # Generation evaluation
    generation_metrics: List[str] = None
    reference_based: bool = True
    
    # GAN evaluation
    gan_metrics: List[str] = None
    synthetic_evaluation: bool = True
    
    # Cross-lingual evaluation
    cross_lingual: bool = True
    target_languages: List[str] = None
    
    # Performance evaluation
    measure_latency: bool = True
    measure_throughput: bool = True
    
    # Output settings
    save_detailed_results: bool = True
    save_predictions: bool = False
    output_format: str = "json"
    
    def __post_init__(self):
        if self.retrieval_metrics is None:
            self.retrieval_metrics = ["mrr", "ndcg", "recall", "precision"]
        
        if self.retrieval_k_values is None:
            self.retrieval_k_values = [1, 5, 10, 20, 100]
        
        if self.generation_metrics is None:
            self.generation_metrics = ["bleu", "rouge", "bertscore", "semantic_similarity"]
        
        if self.gan_metrics is None:
            self.gan_metrics = ["discriminator_accuracy", "generation_quality", "diversity"]
        
        if self.target_languages is None:
            self.target_languages = ["hi", "bn", "ta", "te", "mr", "gu", "kn", "ml", "pa", "or", "as", "ur", "ne"]


class RetrievalEvaluator:
    """Evaluator for retrieval performance."""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
    
    def evaluate(self, 
                retriever: RetrieverInterface,
                queries: List[Dict[str, Any]],
                ground_truth: Dict[str, List[str]]) -> Dict[str, Any]:
        """
        Evaluate retrieval performance.
        
        Args:
            retriever: Retriever to evaluate
            queries: List of query dictionaries
            ground_truth: Query ID to relevant passage IDs mapping
            
        Returns:
            Retrieval evaluation metrics
        """
        logger.info(f"Evaluating retrieval on {len(queries)} queries")
        
        results = defaultdict(list)
        detailed_results = []
        
        start_time = time.time()
        
        for query_data in queries:
            query_id = query_data.get('query_id', '')
            query_text = query_data.get('query', '')
            language = query_data.get('language', 'en')
            
            if not query_text or query_id not in ground_truth:
                continue
            
            # Get relevant passage IDs
            relevant_ids = set(ground_truth[query_id])
            
            if not relevant_ids:
                continue
            
            # Retrieve passages
            max_k = max(self.config.retrieval_k_values)
            retrieved_passages = retriever.retrieve(query_text, max_k, language)
            retrieved_ids = [p.get('id', '') for p in retrieved_passages]
            
            # Calculate metrics for different k values
            query_results = {"query_id": query_id, "language": language}
            
            for k in self.config.retrieval_k_values:
                top_k_ids = retrieved_ids[:k]
                
                # Calculate metrics
                metrics = self._calculate_retrieval_metrics(
                    retrieved_ids=top_k_ids,
                    relevant_ids=relevant_ids,
                    k=k
                )
                
                for metric_name, value in metrics.items():
                    results[f"{metric_name}@{k}"].append(value)
                    query_results[f"{metric_name}@{k}"] = value
            
            detailed_results.append(query_results)
        
        evaluation_time = time.time() - start_time
        
        # Aggregate results
        aggregated_results = {}
        for metric_key, values in results.items():
            aggregated_results[metric_key] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "median": np.median(values),
                "min": np.min(values),
                "max": np.max(values)
            }
        
        return {
            "aggregated_metrics": aggregated_results,
            "detailed_results": detailed_results if self.config.save_detailed_results else [],
            "evaluation_time": evaluation_time,
            "num_queries": len(queries)
        }
    
    def _calculate_retrieval_metrics(self, 
                                   retrieved_ids: List[str],
                                   relevant_ids: set,
                                   k: int) -> Dict[str, float]:
        """Calculate retrieval metrics for top-k results."""
        
        metrics = {}
        
        # Precision@k
        if retrieved_ids:
            relevant_retrieved = [pid for pid in retrieved_ids if pid in relevant_ids]
            metrics["precision"] = len(relevant_retrieved) / len(retrieved_ids)
        else:
            metrics["precision"] = 0.0
        
        # Recall@k
        if relevant_ids:
            relevant_retrieved = [pid for pid in retrieved_ids if pid in relevant_ids]
            metrics["recall"] = len(relevant_retrieved) / len(relevant_ids)
        else:
            metrics["recall"] = 0.0
        
        # F1@k
        p, r = metrics["precision"], metrics["recall"]
        metrics["f1"] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        
        # MRR (Mean Reciprocal Rank)
        mrr = 0.0
        for i, pid in enumerate(retrieved_ids):
            if pid in relevant_ids:
                mrr = 1.0 / (i + 1)
                break
        metrics["mrr"] = mrr
        
        # NDCG@k (simplified)
        dcg = 0.0
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_ids), k)))
        
        for i, pid in enumerate(retrieved_ids):
            if pid in relevant_ids:
                dcg += 1.0 / np.log2(i + 2)
        
        metrics["ndcg"] = dcg / idcg if idcg > 0 else 0.0
        
        return metrics


class GenerationEvaluator:
    """Evaluator for generation quality."""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self._initialize_metrics()
    
    def _initialize_metrics(self):
        """Initialize generation metrics."""
        try:
            # Initialize BLEU
            if "bleu" in self.config.generation_metrics:
                from nltk.translate.bleu_score import corpus_bleu
                self.bleu_scorer = corpus_bleu
            
            # Initialize ROUGE
            if "rouge" in self.config.generation_metrics:
                try:
                    from rouge_score import rouge_scorer
                    self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
                except ImportError:
                    logger.warning("rouge_score not available")
                    self.rouge_scorer = None
            
            # Initialize BERTScore
            if "bertscore" in self.config.generation_metrics:
                try:
                    from bert_score import score
                    self.bertscore_fn = score
                except ImportError:
                    logger.warning("bert_score not available")
                    self.bertscore_fn = None
                    
        except ImportError as e:
            logger.warning(f"Some evaluation metrics not available: {e}")
    
    def evaluate(self,
                generator: GeneratorInterface,
                test_data: List[Dict[str, Any]],
                references: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Evaluate generation quality.
        
        Args:
            generator: Generator to evaluate
            test_data: Test query-passage pairs
            references: Reference answers (if available)
            
        Returns:
            Generation evaluation metrics
        """
        logger.info(f"Evaluating generation on {len(test_data)} samples")
        
        predictions = []
        ground_truth = []
        detailed_results = []
        
        start_time = time.time()
        
        for i, item in enumerate(test_data):
            query = item.get('query', '')
            passages = item.get('passages', [])
            language = item.get('language', 'en')
            reference = item.get('answer', '') if references is None else (references[i] if i < len(references) else '')
            
            if not query or not passages:
                continue
            
            # Generate answer
            try:
                prediction = generator.generate(
                    query=query,
                    passages=passages,
                    language=language
                )
                
                predictions.append(prediction)
                ground_truth.append(reference)
                
                if self.config.save_detailed_results:
                    detailed_results.append({
                        "query": query,
                        "language": language,
                        "prediction": prediction,
                        "reference": reference
                    })
                    
            except Exception as e:
                logger.warning(f"Error generating answer for query {i}: {e}")
                continue
        
        evaluation_time = time.time() - start_time
        
        # Calculate metrics
        metrics = {}
        
        if predictions and ground_truth:
            if "bleu" in self.config.generation_metrics:
                metrics["bleu"] = self._calculate_bleu(predictions, ground_truth)
            
            if "rouge" in self.config.generation_metrics:
                metrics["rouge"] = self._calculate_rouge(predictions, ground_truth)
            
            if "bertscore" in self.config.generation_metrics:
                metrics["bertscore"] = self._calculate_bertscore(predictions, ground_truth)
            
            if "semantic_similarity" in self.config.generation_metrics:
                metrics["semantic_similarity"] = self._calculate_semantic_similarity(predictions, ground_truth)
        
        return {
            "metrics": metrics,
            "detailed_results": detailed_results if self.config.save_detailed_results else [],
            "evaluation_time": evaluation_time,
            "num_samples": len(predictions)
        }
    
    def _calculate_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BLEU scores."""
        try:
            # Tokenize
            pred_tokens = [pred.split() for pred in predictions]
            ref_tokens = [[ref.split()] for ref in references]
            
            # Calculate BLEU-1 to BLEU-4
            bleu_scores = {}
            for n in range(1, 5):
                weights = [1.0/n] * n + [0.0] * (4-n)
                bleu_scores[f"bleu_{n}"] = self.bleu_scorer(ref_tokens, pred_tokens, weights=weights)
            
            return bleu_scores
            
        except Exception as e:
            logger.warning(f"Error calculating BLEU: {e}")
            return {"bleu_1": 0.0, "bleu_2": 0.0, "bleu_3": 0.0, "bleu_4": 0.0}
    
    def _calculate_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate ROUGE scores."""
        if not self.rouge_scorer:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        
        try:
            rouge_scores = defaultdict(list)
            
            for pred, ref in zip(predictions, references):
                scores = self.rouge_scorer.score(ref, pred)
                for metric in ['rouge1', 'rouge2', 'rougeL']:
                    rouge_scores[metric].append(scores[metric].fmeasure)
            
            return {metric: np.mean(scores) for metric, scores in rouge_scores.items()}
            
        except Exception as e:
            logger.warning(f"Error calculating ROUGE: {e}")
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    
    def _calculate_bertscore(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BERTScore."""
        if not self.bertscore_fn:
            return {"bertscore_precision": 0.0, "bertscore_recall": 0.0, "bertscore_f1": 0.0}
        
        try:
            P, R, F1 = self.bertscore_fn(predictions, references, lang="en", verbose=False)
            
            return {
                "bertscore_precision": P.mean().item(),
                "bertscore_recall": R.mean().item(),
                "bertscore_f1": F1.mean().item()
            }
            
        except Exception as e:
            logger.warning(f"Error calculating BERTScore: {e}")
            return {"bertscore_precision": 0.0, "bertscore_recall": 0.0, "bertscore_f1": 0.0}
    
    def _calculate_semantic_similarity(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate semantic similarity using embeddings."""
        try:
            from sentence_transformers import SentenceTransformer
            
            # Load model
            model = SentenceTransformer('all-MiniLM-L6-v2')
            
            # Encode
            pred_embeddings = model.encode(predictions)
            ref_embeddings = model.encode(references)
            
            # Calculate cosine similarity
            similarities = []
            for pred_emb, ref_emb in zip(pred_embeddings, ref_embeddings):
                similarity = np.dot(pred_emb, ref_emb) / (np.linalg.norm(pred_emb) * np.linalg.norm(ref_emb))
                similarities.append(similarity)
            
            return {
                "semantic_similarity_mean": np.mean(similarities),
                "semantic_similarity_std": np.std(similarities)
            }
            
        except Exception as e:
            logger.warning(f"Error calculating semantic similarity: {e}")
            return {"semantic_similarity_mean": 0.0, "semantic_similarity_std": 0.0}


class GANEvaluator:
    """Evaluator for GAN components."""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
    
    def evaluate_discriminator(self,
                              discriminator: DiscriminatorInterface,
                              test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate discriminator performance."""
        
        logger.info(f"Evaluating discriminator on {len(test_data)} samples")
        
        queries = [item['query'] for item in test_data]
        passages = [item['passage'] for item in test_data]
        true_labels = [1 if item.get('is_real', True) else 0 for item in test_data]
        
        # Get predictions
        start_time = time.time()
        scores = discriminator.score_batch(queries, passages)
        evaluation_time = time.time() - start_time
        
        # Convert scores to binary predictions
        threshold = getattr(discriminator.config, 'threshold', 0.5)
        predictions = [1 if score > threshold else 0 for score in scores]
        
        # Calculate metrics
        accuracy = accuracy_score(true_labels, predictions)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predictions, average='binary'
        )
        
        return {
            "discriminator_accuracy": accuracy,
            "discriminator_precision": precision,
            "discriminator_recall": recall,
            "discriminator_f1": f1,
            "evaluation_time": evaluation_time,
            "threshold": threshold,
            "mean_score": np.mean(scores),
            "std_score": np.std(scores)
        }
    
    def evaluate_generation_quality(self,
                                   synthetic_data: List[Dict[str, Any]],
                                   discriminator: DiscriminatorInterface) -> Dict[str, Any]:
        """Evaluate quality of synthetic generation."""
        
        logger.info(f"Evaluating generation quality on {len(synthetic_data)} synthetic samples")
        
        queries = [item['query'] for item in synthetic_data]
        passages = [item['passage'] for item in synthetic_data]
        
        # Get quality scores
        quality_scores = discriminator.score_batch(queries, passages)
        
        # Calculate metrics
        high_quality_threshold = 0.7
        medium_quality_threshold = 0.5
        
        high_quality_count = sum(1 for score in quality_scores if score >= high_quality_threshold)
        medium_quality_count = sum(1 for score in quality_scores if score >= medium_quality_threshold)
        
        return {
            "mean_quality_score": np.mean(quality_scores),
            "std_quality_score": np.std(quality_scores),
            "min_quality_score": np.min(quality_scores),
            "max_quality_score": np.max(quality_scores),
            "high_quality_ratio": high_quality_count / len(quality_scores),
            "medium_quality_ratio": medium_quality_count / len(quality_scores),
            "quality_distribution": {
                "q25": np.percentile(quality_scores, 25),
                "q50": np.percentile(quality_scores, 50),
                "q75": np.percentile(quality_scores, 75)
            }
        }
    
    def evaluate_diversity(self, synthetic_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate diversity of synthetic generation."""
        
        queries = [item['query'] for item in synthetic_data]
        
        # Lexical diversity
        all_words = set()
        total_words = 0
        
        for query in queries:
            words = query.lower().split()
            all_words.update(words)
            total_words += len(words)
        
        lexical_diversity = len(all_words) / max(total_words, 1)
        
        # Query length diversity
        query_lengths = [len(query.split()) for query in queries]
        length_diversity = {
            "mean_length": np.mean(query_lengths),
            "std_length": np.std(query_lengths),
            "length_range": np.max(query_lengths) - np.min(query_lengths)
        }
        
        # Language diversity
        languages = [item.get('language', 'unknown') for item in synthetic_data]
        language_counts = defaultdict(int)
        for lang in languages:
            language_counts[lang] += 1
        
        language_diversity = {
            "num_languages": len(language_counts),
            "language_distribution": dict(language_counts)
        }
        
        return {
            "lexical_diversity": lexical_diversity,
            "length_diversity": length_diversity,
            "language_diversity": language_diversity
        }


class ComprehensiveEvaluator:
    """Main evaluation coordinator."""
    
    def __init__(self, config: EvaluationConfig):
        self.config = config
        self.retrieval_evaluator = RetrievalEvaluator(config)
        self.generation_evaluator = GenerationEvaluator(config)
        self.gan_evaluator = GANEvaluator(config)
    
    def evaluate_rag_system(self,
                           rag_orchestrator: RAGOrchestrator,
                           test_data: List[Dict[str, Any]],
                           ground_truth: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
        """Comprehensive evaluation of RAG system."""
        
        logger.info("Starting comprehensive RAG system evaluation")
        
        results = {
            "evaluation_config": self.config.__dict__,
            "timestamp": time.time(),
            "system_info": rag_orchestrator.get_system_info()
        }
        
        # Retrieval evaluation
        if ground_truth and "retrieval" in self.config.retrieval_metrics:
            logger.info("Evaluating retrieval performance")
            retrieval_results = self.retrieval_evaluator.evaluate(
                retriever=rag_orchestrator.retriever,
                queries=test_data,
                ground_truth=ground_truth
            )
            results["retrieval_evaluation"] = retrieval_results
        
        # Generation evaluation
        logger.info("Evaluating generation performance")
        generation_results = self.generation_evaluator.evaluate(
            generator=rag_orchestrator.generator,
            test_data=test_data
        )
        results["generation_evaluation"] = generation_results
        
        # End-to-end evaluation
        logger.info("Evaluating end-to-end RAG performance")
        e2e_results = self._evaluate_end_to_end(rag_orchestrator, test_data)
        results["end_to_end_evaluation"] = e2e_results
        
        # Cross-lingual evaluation
        if self.config.cross_lingual:
            logger.info("Evaluating cross-lingual performance")
            cross_lingual_results = self._evaluate_cross_lingual(rag_orchestrator, test_data)
            results["cross_lingual_evaluation"] = cross_lingual_results
        
        return results
    
    def _evaluate_end_to_end(self,
                            rag_orchestrator: RAGOrchestrator,
                            test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate end-to-end RAG performance."""
        
        results = []
        latencies = []
        
        for item in test_data:
            query = item.get('query', '')
            language = item.get('language', 'en')
            reference = item.get('answer', '')
            
            if not query:
                continue
            
            # Measure latency
            start_time = time.time()
            
            try:
                result = rag_orchestrator.answer_query(
                    query=query,
                    language=language,
                    top_k=5
                )
                
                latency = time.time() - start_time
                latencies.append(latency)
                
                results.append({
                    "query": query,
                    "language": language,
                    "answer": result.get("answer", ""),
                    "reference": reference,
                    "latency": latency,
                    "num_passages": len(result.get("passages", [])),
                    "retrieval_time": result.get("metadata", {}).get("retrieval_time", 0),
                    "generation_time": result.get("metadata", {}).get("generation_time", 0)
                })
                
            except Exception as e:
                logger.warning(f"Error in end-to-end evaluation: {e}")
                continue
        
        # Performance metrics
        performance_metrics = {
            "mean_latency": np.mean(latencies) if latencies else 0,
            "median_latency": np.median(latencies) if latencies else 0,
            "p95_latency": np.percentile(latencies, 95) if latencies else 0,
            "throughput": len(latencies) / sum(latencies) if latencies else 0,
            "success_rate": len(results) / len(test_data)
        }
        
        return {
            "performance_metrics": performance_metrics,
            "detailed_results": results if self.config.save_detailed_results else [],
            "num_samples": len(results)
        }
    
    def _evaluate_cross_lingual(self,
                               rag_orchestrator: RAGOrchestrator,
                               test_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Evaluate cross-lingual capabilities."""
        
        # Group by language
        language_groups = defaultdict(list)
        for item in test_data:
            language = item.get('language', 'unknown')
            language_groups[language].append(item)
        
        cross_lingual_results = {}
        
        for language, language_data in language_groups.items():
            if language not in self.config.target_languages:
                continue
            
            logger.info(f"Evaluating {language} language performance")
            
            # Evaluate on this language
            lang_results = []
            for item in language_data[:20]:  # Limit for efficiency
                query = item.get('query', '')
                
                if not query:
                    continue
                
                try:
                    result = rag_orchestrator.answer_query(
                        query=query,
                        language=language,
                        top_k=5
                    )
                    
                    lang_results.append({
                        "query": query,
                        "answer": result.get("answer", ""),
                        "passages_found": len(result.get("passages", [])),
                        "answer_length": len(result.get("answer", "").split())
                    })
                    
                except Exception as e:
                    logger.warning(f"Error evaluating {language}: {e}")
                    continue
            
            # Calculate language-specific metrics
            if lang_results:
                cross_lingual_results[language] = {
                    "num_samples": len(lang_results),
                    "avg_passages_found": np.mean([r["passages_found"] for r in lang_results]),
                    "avg_answer_length": np.mean([r["answer_length"] for r in lang_results]),
                    "success_rate": len([r for r in lang_results if r["answer"]]) / len(lang_results)
                }
        
        return cross_lingual_results
    
    def save_evaluation_results(self, results: Dict[str, Any], output_path: str) -> None:
        """Save evaluation results to file."""
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if self.config.output_format == "json":
            with open(output_path.with_suffix('.json'), 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2, default=str)
        
        logger.info(f"Saved evaluation results to {output_path}")
    
    def generate_evaluation_report(self, results: Dict[str, Any]) -> str:
        """Generate human-readable evaluation report."""
        
        report = []
        report.append("# RAG-GAN System Evaluation Report")
        report.append(f"Evaluation conducted at: {time.ctime(results.get('timestamp', time.time()))}")
        report.append("")
        
        # System info
        system_info = results.get('system_info', {})
        report.append("## System Information")
        report.append(f"- Retriever: {system_info.get('retriever', {}).get('type', 'Unknown')}")
        report.append(f"- Generator: {system_info.get('generator', {}).get('type', 'Unknown')}")
        report.append("")
        
        # Retrieval results
        if 'retrieval_evaluation' in results:
            report.append("## Retrieval Performance")
            retrieval_metrics = results['retrieval_evaluation'].get('aggregated_metrics', {})
            
            for metric, values in retrieval_metrics.items():
                report.append(f"- {metric}: {values.get('mean', 0):.4f} ± {values.get('std', 0):.4f}")
            report.append("")
        
        # Generation results
        if 'generation_evaluation' in results:
            report.append("## Generation Performance")
            gen_metrics = results['generation_evaluation'].get('metrics', {})
            
            for metric, value in gen_metrics.items():
                if isinstance(value, dict):
                    for sub_metric, sub_value in value.items():
                        report.append(f"- {metric}_{sub_metric}: {sub_value:.4f}")
                else:
                    report.append(f"- {metric}: {value:.4f}")
            report.append("")
        
        # Performance metrics
        if 'end_to_end_evaluation' in results:
            report.append("## Performance Metrics")
            perf_metrics = results['end_to_end_evaluation'].get('performance_metrics', {})
            
            report.append(f"- Mean Latency: {perf_metrics.get('mean_latency', 0):.3f}s")
            report.append(f"- P95 Latency: {perf_metrics.get('p95_latency', 0):.3f}s")
            report.append(f"- Throughput: {perf_metrics.get('throughput', 0):.2f} queries/sec")
            report.append(f"- Success Rate: {perf_metrics.get('success_rate', 0):.2%}")
            report.append("")
        
        # Cross-lingual results
        if 'cross_lingual_evaluation' in results:
            report.append("## Cross-lingual Performance")
            cross_lingual = results['cross_lingual_evaluation']
            
            for language, metrics in cross_lingual.items():
                report.append(f"### {language}")
                report.append(f"- Samples: {metrics.get('num_samples', 0)}")
                report.append(f"- Avg Passages: {metrics.get('avg_passages_found', 0):.1f}")
                report.append(f"- Success Rate: {metrics.get('success_rate', 0):.2%}")
                report.append("")
        
        return "\n".join(report)