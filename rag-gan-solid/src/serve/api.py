"""
FastAPI server for RAG-GAN multilingual system.
Provides REST API endpoints for retrieval, generation, and system management.
"""
import sys
import os
from pathlib import Path
import logging
import asyncio
from typing import Dict, List, Any, Optional
from datetime import datetime
import traceback

# Add src to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="RAG-GAN Multilingual System API",
    description="REST API for multilingual retrieval-augmented generation with GAN enhancement",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global system state
system_state = {
    "initialized": False,
    "components": {},
    "last_updated": None,
    "version": "1.0.0",
    "supported_languages": [
        "hi", "bn", "ta", "te", "ml", "kn", "gu", "mr", 
        "pa", "ur", "as", "or", "ne", "en"
    ]
}

# Request/Response Models
class HealthResponse(BaseModel):
    status: str
    timestamp: str
    uptime: str
    version: str
    components: Dict[str, str]

class QueryRequest(BaseModel):
    query: str = Field(..., description="The question or query to process")
    language: str = Field("auto", description="Language code (auto-detect if not specified)")
    top_k: int = Field(5, description="Number of passages to retrieve", ge=1, le=20)
    include_scores: bool = Field(True, description="Include retrieval and generation scores")

class QueryResponse(BaseModel):
    query: str
    language: str
    answer: str
    retrieved_passages: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    processing_time: float

class GenerateRequest(BaseModel):
    passages: List[str] = Field(..., description="List of passages to generate queries from")
    language: str = Field("auto", description="Target language for generation")
    num_queries: int = Field(3, description="Number of queries to generate per passage", ge=1, le=10)
    diversity_threshold: float = Field(0.7, description="Minimum diversity score", ge=0.0, le=1.0)

class GenerateResponse(BaseModel):
    generated_queries: List[Dict[str, Any]]
    metadata: Dict[str, Any]
    processing_time: float

class SystemInfo(BaseModel):
    name: str
    version: str
    description: str
    supported_languages: List[str]
    features: List[str]
    endpoints: List[str]

# Mock components for demonstration
class MockRAGSystem:
    """Mock RAG system for demonstration when libraries aren't available."""
    
    def __init__(self):
        self.name = "Mock RAG-GAN System"
        logger.info("🔧 Initialized Mock RAG System")
    
    async def query(self, query: str, language: str, top_k: int) -> Dict[str, Any]:
        """Process a query and return response."""
        await asyncio.sleep(0.1)  # Simulate processing time
        
        # Generate mock passages based on query
        passages = []
        for i in range(min(top_k, 3)):
            passages.append({
                "id": f"passage_{i+1}",
                "content": f"Mock passage {i+1} relevant to: {query[:50]}...",
                "title": f"Mock Document {i+1}",
                "score": 0.9 - (i * 0.1),
                "language": language,
                "source": "mock_database"
            })
        
        # Generate mock answer
        if "राजधानी" in query or "capital" in query.lower():
            answer = "New Delhi is the capital of India."
        elif "python" in query.lower():
            answer = "Python is a high-level programming language used for web development, data science, and automation."
        else:
            answer = f"This is a mock answer for the query: {query}"
        
        return {
            "query": query,
            "language": language,
            "answer": answer,
            "retrieved_passages": passages,
            "metadata": {
                "model_used": "mock_model",
                "retrieval_method": "mock_dpr",
                "generation_method": "mock_generator",
                "quality_score": 0.85,
                "confidence": 0.78
            }
        }
    
    async def generate_synthetic(self, passages: List[str], language: str, num_queries: int) -> Dict[str, Any]:
        """Generate synthetic queries from passages."""
        await asyncio.sleep(0.2)  # Simulate processing time
        
        generated_queries = []
        for i, passage in enumerate(passages):
            for j in range(num_queries):
                generated_queries.append({
                    "query": f"Mock query {j+1} generated from passage {i+1}: {passage[:30]}...",
                    "source_passage": passage,
                    "language": language,
                    "quality_score": 0.8 + (j * 0.05),
                    "diversity_score": 0.7 + (i * 0.1),
                    "generated_by": "mock_gan_generator"
                })
        
        return {
            "generated_queries": generated_queries,
            "metadata": {
                "total_generated": len(generated_queries),
                "average_quality": 0.82,
                "average_diversity": 0.75,
                "language": language,
                "generation_method": "mock_gan"
            }
        }

# Initialize mock system
rag_system = MockRAGSystem()

# API Endpoints
@app.get("/", response_model=Dict[str, str])
async def root():
    """Root endpoint with basic information."""
    return {
        "message": "RAG-GAN Multilingual System API",
        "version": system_state["version"],
        "status": "running",
        "docs": "/docs",
        "health": "/health"
    }

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    uptime = "running"
    
    components_status = {}
    for name, component in system_state["components"].items():
        components_status[name] = "healthy" if component else "unavailable"
    
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        uptime=uptime,
        version=system_state["version"],
        components=components_status
    )

@app.get("/info", response_model=SystemInfo)
async def system_info():
    """Get detailed system information."""
    return SystemInfo(
        name="RAG-GAN Multilingual System",
        version=system_state["version"],
        description="Multilingual retrieval-augmented generation with GAN enhancement for 13+ Indian languages",
        supported_languages=system_state["supported_languages"],
        features=[
            "Dense Passage Retrieval (DPR)",
            "Multilingual RAG Generation", 
            "GAN-based Data Augmentation",
            "BERT Quality Discrimination",
            "Cross-lingual Evaluation",
            "Real-time Inference",
            "Batch Processing",
            "RESTful API"
        ],
        endpoints=["/", "/health", "/info", "/query", "/generate", "/languages", "/docs"]
    )

@app.get("/languages")
async def supported_languages():
    """Get list of supported languages."""
    language_map = {
        "hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu",
        "ml": "Malayalam", "kn": "Kannada", "gu": "Gujarati", "mr": "Marathi",
        "pa": "Punjabi", "ur": "Urdu", "as": "Assamese", "or": "Odia", 
        "ne": "Nepali", "en": "English"
    }
    
    return {
        "supported_languages": system_state["supported_languages"],
        "language_names": language_map,
        "total_languages": len(system_state["supported_languages"])
    }

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process a query using the RAG system."""
    start_time = datetime.now()
    
    try:
        # Validate language
        if request.language != "auto" and request.language not in system_state["supported_languages"]:
            raise HTTPException(
                status_code=400, 
                detail=f"Language '{request.language}' not supported. Use one of: {system_state['supported_languages']}"
            )
        
        # Process query
        result = await rag_system.query(
            query=request.query,
            language=request.language if request.language != "auto" else "en",
            top_k=request.top_k
        )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return QueryResponse(
            query=result["query"],
            language=result["language"],
            answer=result["answer"],
            retrieved_passages=result["retrieved_passages"],
            metadata=result["metadata"],
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/generate", response_model=GenerateResponse)
async def generate_synthetic_queries(request: GenerateRequest):
    """Generate synthetic queries from passages using GAN."""
    start_time = datetime.now()
    
    try:
        # Validate language
        if request.language != "auto" and request.language not in system_state["supported_languages"]:
            raise HTTPException(
                status_code=400,
                detail=f"Language '{request.language}' not supported. Use one of: {system_state['supported_languages']}"
            )
        
        # Generate synthetic queries
        result = await rag_system.generate_synthetic(
            passages=request.passages,
            language=request.language if request.language != "auto" else "en",
            num_queries=request.num_queries
        )
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return GenerateResponse(
            generated_queries=result["generated_queries"],
            metadata=result["metadata"],
            processing_time=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error generating synthetic queries: {e}")
        logger.error(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/batch/query")
async def batch_query(queries: List[QueryRequest]):
    """Process multiple queries in batch."""
    if len(queries) > 50:  # Limit batch size
        raise HTTPException(status_code=400, detail="Batch size too large. Maximum 50 queries.")
    
    results = []
    for query_request in queries:
        try:
            result = await process_query(query_request)
            results.append({"status": "success", "result": result})
        except Exception as e:
            results.append({"status": "error", "error": str(e), "query": query_request.query})
    
    return {
        "batch_results": results,
        "total_queries": len(queries),
        "successful": len([r for r in results if r["status"] == "success"]),
        "failed": len([r for r in results if r["status"] == "error"])
    }

@app.on_event("startup")
async def startup_event():
    """Initialize the system on startup."""
    logger.info("🚀 Starting RAG-GAN Multilingual System API")
    
    # Initialize components (mock for now)
    system_state["components"] = {
        "retriever": rag_system,
        "generator": rag_system,
        "discriminator": rag_system,
        "orchestrator": rag_system
    }
    
    system_state["initialized"] = True
    system_state["last_updated"] = datetime.now().isoformat()
    
    logger.info("✅ System initialized successfully")
    logger.info(f"📊 Supported languages: {len(system_state['supported_languages'])}")
    logger.info("🌐 API documentation available at /docs")

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    logger.info("🛑 Shutting down RAG-GAN System API")

# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.detail, "status_code": exc.status_code}
    )

@app.exception_handler(Exception)
async def general_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}")
    logger.error(traceback.format_exc())
    return JSONResponse(
        status_code=500,
        content={"error": "Internal server error", "status_code": 500}
    )

if __name__ == "__main__":
    # Run with uvicorn
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        log_level="info",
        reload=True  # Set to False in production
    )