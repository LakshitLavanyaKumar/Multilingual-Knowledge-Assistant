"""
Complete GAN-enhanced RAG system demonstration script.
This script shows how all the components work together.
"""
import sys
import os
from pathlib import Path
import logging
import json
from typing import Dict, List, Any

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

# Import all components
from src.ingest.dataset_loader import DatasetLoader, create_sample_data
from src.tokenizers.tokenizer_factory import TokenizerFactory
from src.retriever.dpr_retriever import DPRRetriever
from src.retriever.retriever_base import RetrieverConfig
from src.generator.rag_generator import RAGGenerator, SyntheticQueryGenerator
from src.generator.generator_base import GeneratorConfig
from src.discriminator.bert_discriminator import BERTDiscriminator
from src.discriminator.discriminator_base import DiscriminatorConfig
from src.gan.gan_trainer import GANTrainer, GANConfig
from src.augmentation.augmentation_manager import AugmentationManager, AugmentationConfig
from src.evaluation.evaluation_framework import ComprehensiveEvaluator, EvaluationConfig
from src.serve.orchestrator import RAGOrchestrator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGGANDemo:
    """Complete demonstration of RAG-GAN system."""
    
    def __init__(self, config_path: str = None):
        """Initialize demo with configuration."""
        self.config = self._load_config(config_path)
        self.components = {}
        self.datasets = {}
        
        logger.info("Initialized RAG-GAN Demo")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration or use defaults."""
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                return json.load(f)
        
        # Default configuration
        return {
            "data": {
                "languages": ["hi", "bn", "ta"],
                "max_samples_per_language": 1000,
                "train_split": 0.8
            },
            "retriever": {
                "model_name": "ai4bharat/indic-bert",
                "embedding_dim": 768,
                "max_seq_len_query": 128,
                "max_seq_len_passage": 512,
                "batch_size": 16
            },
            "generator": {
                "model_name": "google/mt5-small",
                "max_context_tokens": 512,
                "max_generation_length": 128,
                "temperature": 0.7,
                "top_p": 0.9
            },
            "discriminator": {
                "model_name": "ai4bharat/indic-bert",
                "max_seq_length": 512,
                "learning_rate": 2e-5,
                "batch_size": 16,
                "epochs": 3,
                "threshold": 0.8
            },
            "gan": {
                "num_epochs": 10,  # Reduced for demo
                "batch_size": 8,
                "synthetic_ratio": 0.3,
                "min_quality_score": 0.7
            },
            "augmentation": {
                "target_augmentation_ratio": 0.5,
                "min_quality_score": 0.7,
                "max_synthetic_per_passage": 2
            },
            "evaluation": {
                "retrieval_k_values": [1, 5, 10],
                "cross_lingual": True,
                "measure_latency": True
            }
        }
    
    def run_complete_demo(self):
        """Run the complete RAG-GAN demonstration."""
        
        logger.info("🚀 Starting Complete RAG-GAN System Demo")
        
        try:
            # Step 1: Load and prepare data
            logger.info("📊 Step 1: Loading multilingual datasets")
            self._load_datasets()
            
            # Step 2: Initialize core RAG components
            logger.info("🔧 Step 2: Initializing RAG components")
            self._initialize_rag_components()
            
            # Step 3: Train basic RAG system
            logger.info("🏋️ Step 3: Training basic RAG system")
            self._train_basic_rag()
            
            # Step 4: Initialize GAN components
            logger.info("🎭 Step 4: Initializing GAN components")
            self._initialize_gan_components()
            
            # Step 5: Train GAN system
            logger.info("⚡ Step 5: Training GAN system")
            self._train_gan_system()
            
            # Step 6: Generate augmented dataset
            logger.info("📈 Step 6: Generating augmented dataset")
            self._generate_augmented_data()
            
            # Step 7: Evaluate complete system
            logger.info("📊 Step 7: Evaluating complete system")
            self._evaluate_system()
            
            # Step 8: Demonstrate live inference
            logger.info("🎯 Step 8: Live inference demonstration")
            self._demonstrate_inference()
            
            logger.info("✅ Demo completed successfully!")
            
        except Exception as e:
            logger.error(f"❌ Demo failed: {e}")
            raise
    
    def _load_datasets(self):
        """Load and prepare multilingual datasets."""
        
        # For demo purposes, use sample data. In production, load real datasets:
        # loader = DatasetLoader()
        # real_data = loader.load_and_normalize("indic_ms_marco", "hi")
        
        logger.info("Loading sample data for demonstration...")
        
        # Create sample data for demonstration
        self.datasets = {
            "passages": [
                {
                    "id": "pass_1",
                    "passage": "भारत की राजधानी नई दिल्ली है। यह देश के उत्तरी भाग में स्थित है।",
                    "language": "hi",
                    "title": "भारत की राजधानी"
                },
                {
                    "id": "pass_2", 
                    "passage": "বাংলাদেশের রাজধানী ঢাকা। এটি দেশের কেন্দ্রীয় অংশে অবস্থিত।",
                    "language": "bn",
                    "title": "বাংলাদেশের রাজধানী"
                },
                {
                    "id": "pass_3",
                    "passage": "தமிழ்நாட்டின் தலைநகரம் சென்னை. இது தமிழ்நாட்டின் கிழக்கு கடற்கரையில் அமைந்துள்ளது.",
                    "language": "ta", 
                    "title": "தமிழ்நாட்டின் தலைநகரம்"
                },
                {
                    "id": "pass_4",
                    "passage": "Python is a high-level programming language used for web development, data science, and automation.",
                    "language": "en",
                    "title": "Python Programming"
                },
                {
                    "id": "pass_5",
                    "passage": "తెలుగు భాష దక్షిణ భారతదేశంలో మాట్లాడే ప్రధాన భాష. ఇది ఆంధ్రప్రదేశ్ మరియు తెలంగాణ రాష్ట్రాలలో అధికారిక భాష.",
                    "language": "te",
                    "title": "తెలుగు భాష"
                }
            ],
            "queries": [
                {
                    "query_id": "q_1",
                    "query": "भारत की राजधानी क्या है?",
                    "passage_id": "pass_1",
                    "language": "hi",
                    "answer": "नई दिल्ली"
                },
                {
                    "query_id": "q_2",
                    "query": "বাংলাদেশের রাজধানী কী?", 
                    "passage_id": "pass_2",
                    "language": "bn",
                    "answer": "ঢাকা"
                },
                {
                    "query_id": "q_3",
                    "query": "தமிழ்நாட்டின் தலைநகரம் எது?",
                    "passage_id": "pass_3", 
                    "language": "ta",
                    "answer": "சென்னை"
                },
                {
                    "query_id": "q_4",
                    "query": "What is Python used for?",
                    "passage_id": "pass_4",
                    "language": "en", 
                    "answer": "Web development, data science, and automation"
                },
                {
                    "query_id": "q_5",
                    "query": "తెలుగు భాష ఎక్కడ మాట్లాడతారు?",
                    "passage_id": "pass_5",
                    "language": "te",
                    "answer": "ఆంధ్రప్రదేశ్ మరియు తెలంగాణ"
                }
            ]
        }
        
        logger.info(f"Loaded {len(self.datasets['passages'])} passages and {len(self.datasets['queries'])} queries")
        
        # Optionally load real data (commented out for demo)
        # To use real IndicMSMARCO data, uncomment and install datasets:
        # try:
        #     loader = DatasetLoader()
        #     real_hindi_data = loader.load_and_normalize("indic_ms_marco", "hi")
        #     logger.info(f"Loaded {len(real_hindi_data)} real Hindi samples")
        #     # Merge with sample data if needed
        # except Exception as e:
        #     logger.warning(f"Could not load real data: {e}")
        #     logger.info("Continuing with sample data...")
    
    def _initialize_rag_components(self):
        """Initialize core RAG components."""
        
        # Initialize tokenizer factory
        self.components['tokenizer_factory'] = TokenizerFactory()
        
        # Initialize retriever
        retriever_config = RetrieverConfig(**self.config['retriever'])
        self.components['retriever'] = DPRRetriever(retriever_config)
        
        # Initialize generator
        generator_config = GeneratorConfig(**self.config['generator'])
        self.components['rag_generator'] = RAGGenerator(generator_config)
        self.components['synthetic_generator'] = SyntheticQueryGenerator(generator_config)
        
        logger.info("Initialized RAG components")
    
    def _train_basic_rag(self):
        """Train basic RAG system."""
        
        # Fit retriever on passages
        passages = self.datasets['passages']
        self.components['retriever'].fit(passages)
        
        # Create RAG orchestrator
        self.components['rag_orchestrator'] = RAGOrchestrator(
            retriever=self.components['retriever'],
            generator=self.components['rag_generator']
        )
        
        logger.info("Trained basic RAG system")
    
    def _initialize_gan_components(self):
        """Initialize GAN components."""
        
        # Initialize discriminator
        discriminator_config = DiscriminatorConfig(**self.config['discriminator'])
        self.components['discriminator'] = BERTDiscriminator(discriminator_config)
        
        # Initialize GAN trainer
        gan_config = GANConfig(
            generator_config=GeneratorConfig(**self.config['generator']),
            discriminator_config=discriminator_config,
            **self.config['gan']
        )
        
        self.components['gan_trainer'] = GANTrainer(
            config=gan_config,
            generator=self.components['synthetic_generator'],
            discriminator=self.components['discriminator']
        )
        
        logger.info("Initialized GAN components")
    
    def _train_gan_system(self):
        """Train GAN system."""
        
        # Prepare training data
        passages = self.datasets['passages']
        queries = self.datasets['queries']
        
        # Train GAN (simplified for demo)
        logger.info("Training GAN system (simplified demo)...")
        
        # In practice, this would run the full adversarial training
        gan_results = self.components['gan_trainer'].train(
            passages=passages,
            real_queries=queries
        )
        
        logger.info(f"GAN training completed with final quality score: {gan_results.get('final_quality_score', 0):.3f}")
    
    def _generate_augmented_data(self):
        """Generate augmented dataset using trained GAN."""
        
        # Initialize augmentation manager
        aug_config = AugmentationConfig(**self.config['augmentation'])
        
        self.components['augmentation_manager'] = AugmentationManager(
            config=aug_config,
            generator=self.components['synthetic_generator'],
            discriminator=self.components['discriminator'],
            gan_trainer=self.components['gan_trainer']
        )
        
        # Generate augmented dataset
        original_queries = self.datasets['queries']
        passages = self.datasets['passages']
        
        augmented_dataset, aug_report = self.components['augmentation_manager'].augment_dataset(
            original_dataset=original_queries,
            passages=passages,
            target_size=len(original_queries) * 2  # Double the dataset size
        )
        
        self.datasets['augmented_queries'] = augmented_dataset
        
        logger.info(f"Generated augmented dataset: {aug_report['augmentation_summary']}")
    
    def _evaluate_system(self):
        """Evaluate the complete system."""
        
        # Initialize evaluator
        eval_config = EvaluationConfig(**self.config['evaluation'])
        evaluator = ComprehensiveEvaluator(eval_config)
        
        # Evaluate RAG system
        test_data = self.datasets['queries']
        
        # Mock ground truth for retrieval evaluation
        ground_truth = {
            query['query_id']: [query['passage_id']] 
            for query in test_data
        }
        
        evaluation_results = evaluator.evaluate_rag_system(
            rag_orchestrator=self.components['rag_orchestrator'],
            test_data=test_data,
            ground_truth=ground_truth
        )
        
        # Generate and save report
        report = evaluator.generate_evaluation_report(evaluation_results)
        
        # Save results
        with open("evaluation_report.md", "w", encoding='utf-8') as f:
            f.write(report)
        
        evaluator.save_evaluation_results(evaluation_results, "evaluation_results")
        
        logger.info("System evaluation completed")
        
        # Print summary
        self._print_evaluation_summary(evaluation_results)
    
    def _print_evaluation_summary(self, results: Dict[str, Any]):
        """Print evaluation summary."""
        
        print("\n" + "="*60)
        print("📊 EVALUATION SUMMARY")
        print("="*60)
        
        # Performance metrics
        if 'end_to_end_evaluation' in results:
            perf = results['end_to_end_evaluation'].get('performance_metrics', {})
            print(f"⚡ Performance:")
            print(f"   Mean Latency: {perf.get('mean_latency', 0):.3f}s")
            print(f"   Throughput: {perf.get('throughput', 0):.2f} queries/sec")
            print(f"   Success Rate: {perf.get('success_rate', 0):.2%}")
        
        # Retrieval metrics
        if 'retrieval_evaluation' in results:
            retrieval = results['retrieval_evaluation'].get('aggregated_metrics', {})
            print(f"\n🔍 Retrieval:")
            for metric, values in list(retrieval.items())[:3]:  # Show top 3
                print(f"   {metric}: {values.get('mean', 0):.4f}")
        
        # Generation metrics
        if 'generation_evaluation' in results:
            generation = results['generation_evaluation'].get('metrics', {})
            print(f"\n🤖 Generation:")
            for metric, value in list(generation.items())[:3]:  # Show top 3
                if isinstance(value, dict):
                    print(f"   {metric}: {list(value.values())[0]:.4f}")
                else:
                    print(f"   {metric}: {value:.4f}")
        
        print("="*60)
    
    def _demonstrate_inference(self):
        """Demonstrate live inference with the trained system."""
        
        print("\n" + "="*60) 
        print("🎯 LIVE INFERENCE DEMONSTRATION")
        print("="*60)
        
        # Test queries in different languages
        test_queries = [
            {"query": "भारत की राजधानी क्या है?", "language": "hi"},
            {"query": "বাংলাদেশের রাজধানী কী?", "language": "bn"},
            {"query": "தமிழ்நாட்டின் தலைநகரம் எது?", "language": "ta"},
            {"query": "What is Python used for?", "language": "en"},
            {"query": "తెలుగు భాష ఎక్కడ మాట్లాడతారు?", "language": "te"}
        ]
        
        for i, test_query in enumerate(test_queries, 1):
            query = test_query['query']
            language = test_query['language']
            
            print(f"\n📝 Test Query {i} ({language}):")
            print(f"   Query: {query}")
            
            try:
                # Get answer from RAG system
                result = self.components['rag_orchestrator'].answer_query(
                    query=query,
                    language=language,
                    top_k=3
                )
                
                print(f"   Answer: {result['answer']}")
                print(f"   Passages Found: {len(result['passages'])}")
                print(f"   Response Time: {result['metadata']['total_time']:.3f}s")
                
                # Show top retrieved passage
                if result['passages']:
                    top_passage = result['passages'][0]
                    print(f"   Top Passage: {top_passage['passage'][:100]}...")
                    print(f"   Retrieval Score: {top_passage.get('retrieval_score', 0):.3f}")
                
            except Exception as e:
                print(f"   ❌ Error: {e}")
        
        print("\n" + "="*60)
        print("✅ Live inference demonstration completed!")
        print("="*60)
    
    def save_demo_artifacts(self, output_dir: str = "demo_output"):
        """Save demo artifacts."""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save datasets
        with open(output_path / "datasets.json", "w", encoding='utf-8') as f:
            json.dump(self.datasets, f, ensure_ascii=False, indent=2)
        
        # Save configuration
        with open(output_path / "config.json", "w", encoding='utf-8') as f:
            json.dump(self.config, f, indent=2)
        
        # Save component information
        component_info = {}
        for name, component in self.components.items():
            if hasattr(component, 'get_model_info'):
                component_info[name] = component.get_model_info()
            else:
                component_info[name] = {"type": type(component).__name__}
        
        with open(output_path / "components.json", "w", encoding='utf-8') as f:
            json.dump(component_info, f, indent=2, default=str)
        
        logger.info(f"Demo artifacts saved to {output_dir}")


def main():
    """Main demo execution."""
    
    print("🚀 RAG-GAN Multilingual System Demo")
    print("===================================")
    
    try:
        # Initialize and run demo
        demo = RAGGANDemo()
        demo.run_complete_demo()
        
        # Save artifacts
        demo.save_demo_artifacts()
        
        print("\n🎉 Demo completed successfully!")
        print("Check the following files for detailed results:")
        print("  - evaluation_report.md (Human-readable report)")
        print("  - evaluation_results.json (Detailed metrics)")
        print("  - demo_output/ (All demo artifacts)")
        
    except Exception as e:
        print(f"❌ Demo failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())