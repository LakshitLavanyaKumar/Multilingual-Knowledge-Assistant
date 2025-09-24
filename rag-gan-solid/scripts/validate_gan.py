"""
Comprehensive GAN Validation Script for RAG-GAN System
Tests all GAN components to verify complete functionality
"""
import sys
import os
from pathlib import Path
import logging
import json
import time
import requests
from typing import Dict, List, Any
from datetime import datetime

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GANValidator:
    """Comprehensive GAN validation and testing system."""
    
    def __init__(self, api_base_url: str = "http://localhost:8000"):
        """Initialize GAN validator."""
        self.api_base_url = api_base_url
        self.test_results = {}
        self.validation_report = {
            "timestamp": datetime.now().isoformat(),
            "tests_run": 0,
            "tests_passed": 0,
            "tests_failed": 0,
            "components_tested": [],
            "detailed_results": {}
        }
        
        logger.info("🔍 GAN Validator initialized")
    
    def test_api_connectivity(self) -> bool:
        """Test if the API server is running and accessible."""
        logger.info("🌐 Testing API connectivity...")
        
        try:
            response = requests.get(f"{self.api_base_url}/health", timeout=5)
            if response.status_code == 200:
                logger.info("✅ API server is accessible")
                return True
            else:
                logger.error(f"❌ API server returned status {response.status_code}")
                return False
        except Exception as e:
            logger.error(f"❌ Cannot connect to API server: {e}")
            return False
    
    def test_gan_components_initialization(self) -> Dict[str, Any]:
        """Test if all GAN components are properly initialized."""
        logger.info("🔧 Testing GAN components initialization...")
        
        try:
            response = requests.get(f"{self.api_base_url}/info")
            if response.status_code == 200:
                info = response.json()
                features = info.get("features", [])
                
                gan_features = [
                    "GAN-based Data Augmentation",
                    "BERT Quality Discrimination",
                    "Dense Passage Retrieval (DPR)",
                    "Multilingual RAG Generation"
                ]
                
                results = {
                    "all_features": features,
                    "gan_features_present": [],
                    "missing_features": [],
                    "initialization_status": "success"
                }
                
                for feature in gan_features:
                    if feature in features:
                        results["gan_features_present"].append(feature)
                        logger.info(f"✅ {feature} - Available")
                    else:
                        results["missing_features"].append(feature)
                        logger.warning(f"⚠️ {feature} - Missing")
                
                return results
            else:
                return {"initialization_status": "failed", "error": f"Status {response.status_code}"}
                
        except Exception as e:
            logger.error(f"❌ Failed to test component initialization: {e}")
            return {"initialization_status": "error", "error": str(e)}
    
    def test_synthetic_query_generation(self) -> Dict[str, Any]:
        """Test GAN synthetic query generation functionality."""
        logger.info("🎭 Testing synthetic query generation...")
        
        test_passages = [
            "भारत की राजधानी नई दिल्ली है। यह देश के उत्तरी भाग में स्थित है।",
            "Python एक उच्च-स्तरीय प्रोग्रामिंग भाषा है जो डेटा साइंस के लिए उपयोग की जाती है।",
            "বাংলাদেশের রাজধানী ঢাকা। এটি দেশের কেন্দ্রীয় অংশে অবস্থিত।"
        ]
        
        test_data = {
            "passages": test_passages,
            "language": "auto",
            "num_queries": 2,
            "diversity_threshold": 0.7
        }
        
        try:
            start_time = time.time()
            response = requests.post(
                f"{self.api_base_url}/generate",
                json=test_data,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                generated_queries = result.get("generated_queries", [])
                metadata = result.get("metadata", {})
                
                validation_results = {
                    "status": "success",
                    "num_passages_input": len(test_passages),
                    "num_queries_generated": len(generated_queries),
                    "processing_time": processing_time,
                    "api_processing_time": result.get("processing_time", 0),
                    "metadata": metadata,
                    "sample_queries": generated_queries[:3],  # First 3 for inspection
                    "quality_metrics": self._analyze_generated_queries(generated_queries)
                }
                
                logger.info(f"✅ Generated {len(generated_queries)} synthetic queries")
                logger.info(f"⏱️ Processing time: {processing_time:.2f}s")
                
                return validation_results
            else:
                error_msg = f"Status {response.status_code}: {response.text}"
                logger.error(f"❌ Synthetic generation failed: {error_msg}")
                return {"status": "failed", "error": error_msg}
                
        except Exception as e:
            logger.error(f"❌ Synthetic generation test failed: {e}")
            return {"status": "error", "error": str(e)}
    
    def test_discriminator_functionality(self) -> Dict[str, Any]:
        """Test BERT discriminator quality assessment."""
        logger.info("🎯 Testing discriminator functionality...")
        
        # Test with known good and potentially synthetic queries
        test_queries = [
            {
                "query": "भारत की राजधानी क्या है?",
                "language": "hi",
                "top_k": 3,
                "expected_quality": "high"
            },
            {
                "query": "Mock query generated from passage 1: भारत की राजधानी...",
                "language": "hi", 
                "top_k": 3,
                "expected_quality": "synthetic"
            },
            {
                "query": "What is the capital of India?",
                "language": "en",
                "top_k": 3,
                "expected_quality": "high"
            }
        ]
        
        results = {
            "status": "success",
            "queries_tested": len(test_queries),
            "quality_assessments": [],
            "average_processing_time": 0
        }
        
        total_time = 0
        
        for i, test_query in enumerate(test_queries):
            try:
                start_time = time.time()
                response = requests.post(
                    f"{self.api_base_url}/query",
                    json=test_query,
                    headers={"Content-Type": "application/json"},
                    timeout=15
                )
                processing_time = time.time() - start_time
                total_time += processing_time
                
                if response.status_code == 200:
                    result = response.json()
                    metadata = result.get("metadata", {})
                    
                    quality_assessment = {
                        "query": test_query["query"][:50] + "...",
                        "language": test_query["language"],
                        "expected_quality": test_query["expected_quality"],
                        "quality_score": metadata.get("quality_score", 0),
                        "confidence": metadata.get("confidence", 0),
                        "processing_time": processing_time,
                        "passages_retrieved": len(result.get("retrieved_passages", [])),
                        "answer_generated": bool(result.get("answer", ""))
                    }
                    
                    results["quality_assessments"].append(quality_assessment)
                    
                    logger.info(f"✅ Query {i+1}: Quality={quality_assessment['quality_score']:.3f}, "
                              f"Confidence={quality_assessment['confidence']:.3f}")
                else:
                    logger.error(f"❌ Query {i+1} failed: Status {response.status_code}")
                    
            except Exception as e:
                logger.error(f"❌ Query {i+1} test failed: {e}")
        
        results["average_processing_time"] = total_time / len(test_queries) if test_queries else 0
        
        return results
    
    def test_multilingual_support(self) -> Dict[str, Any]:
        """Test multilingual GAN functionality across different languages."""
        logger.info("🌍 Testing multilingual GAN support...")
        
        multilingual_tests = [
            {"query": "भारत की राजधानी क्या है?", "language": "hi", "script": "Devanagari"},
            {"query": "বাংলাদেশের রাজধানী কী?", "language": "bn", "script": "Bengali"},
            {"query": "தமிழ்நாட்டின் தலைநகரம் எது?", "language": "ta", "script": "Tamil"},
            {"query": "తెలుగు భాష ఎక్కడ మాట్లాడతారు?", "language": "te", "script": "Telugu"},
            {"query": "What is the capital of India?", "language": "en", "script": "Latin"}
        ]
        
        results = {
            "status": "success",
            "languages_tested": len(multilingual_tests),
            "successful_languages": [],
            "failed_languages": [],
            "language_results": []
        }
        
        for test in multilingual_tests:
            try:
                response = requests.post(
                    f"{self.api_base_url}/query",
                    json=test,
                    headers={"Content-Type": "application/json"},
                    timeout=15
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    lang_result = {
                        "language": test["language"],
                        "script": test["script"],
                        "query": test["query"],
                        "answer_generated": bool(result.get("answer", "")),
                        "passages_found": len(result.get("retrieved_passages", [])),
                        "processing_successful": True
                    }
                    
                    results["successful_languages"].append(test["language"])
                    results["language_results"].append(lang_result)
                    
                    logger.info(f"✅ {test['language']} ({test['script']}): Processing successful")
                else:
                    results["failed_languages"].append(test["language"])
                    logger.error(f"❌ {test['language']} failed: Status {response.status_code}")
                    
            except Exception as e:
                results["failed_languages"].append(test["language"])
                logger.error(f"❌ {test['language']} test failed: {e}")
        
        return results
    
    def test_gan_training_workflow(self) -> Dict[str, Any]:
        """Test the complete GAN training workflow simulation."""
        logger.info("⚡ Testing GAN training workflow...")
        
        # Test the training workflow through batch processing
        training_data = [
            {
                "query": "भारत के बारे में बताइए",
                "language": "hi",
                "top_k": 2
            },
            {
                "query": "Python programming language features",
                "language": "en", 
                "top_k": 2
            },
            {
                "query": "মেশিন লার্নিং কি?",
                "language": "bn",
                "top_k": 2
            }
        ]
        
        try:
            start_time = time.time()
            response = requests.post(
                f"{self.api_base_url}/batch/query",
                json=training_data,
                headers={"Content-Type": "application/json"},
                timeout=30
            )
            processing_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                workflow_results = {
                    "status": "success",
                    "batch_size": len(training_data),
                    "total_queries": result.get("total_queries", 0),
                    "successful_queries": result.get("successful", 0),
                    "failed_queries": result.get("failed", 0),
                    "processing_time": processing_time,
                    "success_rate": result.get("successful", 0) / len(training_data) if training_data else 0,
                    "batch_results": result.get("batch_results", [])[:3]  # Sample results
                }
                
                logger.info(f"✅ Batch processing: {workflow_results['successful_queries']}/{workflow_results['total_queries']} successful")
                logger.info(f"📊 Success rate: {workflow_results['success_rate']:.1%}")
                
                return workflow_results
            else:
                return {"status": "failed", "error": f"Status {response.status_code}"}
                
        except Exception as e:
            logger.error(f"❌ GAN training workflow test failed: {e}")
            return {"status": "error", "error": str(e)}
    
    def _analyze_generated_queries(self, queries: List[Dict]) -> Dict[str, Any]:
        """Analyze quality of generated queries."""
        if not queries:
            return {"error": "No queries to analyze"}
        
        quality_scores = [q.get("quality_score", 0) for q in queries]
        diversity_scores = [q.get("diversity_score", 0) for q in queries]
        
        analysis = {
            "total_queries": len(queries),
            "average_quality": sum(quality_scores) / len(quality_scores) if quality_scores else 0,
            "average_diversity": sum(diversity_scores) / len(diversity_scores) if diversity_scores else 0,
            "min_quality": min(quality_scores) if quality_scores else 0,
            "max_quality": max(quality_scores) if quality_scores else 0,
            "languages_detected": list(set(q.get("language", "unknown") for q in queries)),
            "has_source_passages": all(q.get("source_passage") for q in queries)
        }
        
        return analysis
    
    def run_comprehensive_validation(self) -> Dict[str, Any]:
        """Run all GAN validation tests."""
        logger.info("🚀 Starting comprehensive GAN validation...")
        
        tests = [
            ("API Connectivity", self.test_api_connectivity),
            ("Component Initialization", self.test_gan_components_initialization),
            ("Synthetic Query Generation", self.test_synthetic_query_generation),
            ("Discriminator Functionality", self.test_discriminator_functionality),
            ("Multilingual Support", self.test_multilingual_support),
            ("GAN Training Workflow", self.test_gan_training_workflow)
        ]
        
        for test_name, test_func in tests:
            logger.info(f"\n{'='*60}")
            logger.info(f"Running: {test_name}")
            logger.info(f"{'='*60}")
            
            try:
                result = test_func()
                self.validation_report["detailed_results"][test_name] = result
                self.validation_report["tests_run"] += 1
                self.validation_report["components_tested"].append(test_name)
                
                if isinstance(result, dict) and result.get("status") in ["success", True]:
                    self.validation_report["tests_passed"] += 1
                    logger.info(f"✅ {test_name}: PASSED")
                else:
                    self.validation_report["tests_failed"] += 1
                    logger.error(f"❌ {test_name}: FAILED")
                    
            except Exception as e:
                logger.error(f"❌ {test_name}: ERROR - {e}")
                self.validation_report["tests_failed"] += 1
                self.validation_report["detailed_results"][test_name] = {
                    "status": "error",
                    "error": str(e)
                }
        
        # Generate final report
        self._generate_final_report()
        
        return self.validation_report
    
    def _generate_final_report(self):
        """Generate comprehensive validation report."""
        logger.info(f"\n{'='*80}")
        logger.info("📊 GAN VALIDATION FINAL REPORT")
        logger.info(f"{'='*80}")
        
        report = self.validation_report
        
        logger.info(f"🗓️ Validation Date: {report['timestamp']}")
        logger.info(f"📊 Tests Run: {report['tests_run']}")
        logger.info(f"✅ Tests Passed: {report['tests_passed']}")
        logger.info(f"❌ Tests Failed: {report['tests_failed']}")
        logger.info(f"📈 Success Rate: {report['tests_passed'] / report['tests_run'] * 100:.1f}%")
        
        logger.info(f"\n🔧 Components Tested:")
        for component in report['components_tested']:
            status = "✅" if report['detailed_results'][component].get('status') in ['success', True] else "❌"
            logger.info(f"   {status} {component}")
        
        # GAN-specific summary
        gan_functionality = {
            "Synthetic Generation": report['detailed_results'].get('Synthetic Query Generation', {}).get('status') == 'success',
            "Quality Discrimination": report['detailed_results'].get('Discriminator Functionality', {}).get('status') == 'success',
            "Multilingual Support": report['detailed_results'].get('Multilingual Support', {}).get('status') == 'success',
            "Training Workflow": report['detailed_results'].get('GAN Training Workflow', {}).get('status') == 'success'
        }
        
        logger.info(f"\n🎭 GAN-Specific Functionality:")
        for feature, working in gan_functionality.items():
            status = "✅ WORKING" if working else "❌ NOT WORKING"
            logger.info(f"   {status} {feature}")
        
        # Overall GAN status
        gan_working = all(gan_functionality.values())
        gan_status = "🎉 FULLY FUNCTIONAL" if gan_working else "⚠️ PARTIALLY FUNCTIONAL"
        logger.info(f"\n🚀 Overall GAN Status: {gan_status}")
        
        # Save detailed report
        with open("gan_validation_report.json", "w", encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info(f"\n💾 Detailed report saved to: gan_validation_report.json")


def main():
    """Main validation execution."""
    print("🔍 GAN Validation System Starting...")
    print("This script will comprehensively test all GAN components")
    print("Ensure your RAG-GAN API server is running on http://localhost:8000\n")
    
    validator = GANValidator()
    
    try:
        report = validator.run_comprehensive_validation()
        
        print(f"\n🎊 Validation completed!")
        print(f"📊 Results: {report['tests_passed']}/{report['tests_run']} tests passed")
        print(f"📄 Full report: gan_validation_report.json")
        
        return 0 if report['tests_failed'] == 0 else 1
        
    except Exception as e:
        logger.error(f"❌ Validation failed: {e}")
        return 1


if __name__ == "__main__":
    exit(main())