# Use Python 3.11 base image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better Docker layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p logs data/cache models experiments

# Set environment variables
ENV PYTHONPATH="/app/src:$PYTHONPATH"
ENV TOKENIZERS_PARALLELISM=false

# Expose ports for FastAPI and Streamlit
EXPOSE 8000 8501

# Create startup script
RUN echo '#!/bin/bash\n\
echo "Starting RAG-GAN System..."\n\
echo "Available services:"\n\
echo "  - FastAPI: http://localhost:8000"\n\
echo "  - Streamlit: http://localhost:8501"\n\
echo "  - Health check: http://localhost:8000/health"\n\
echo ""\n\
if [ "$1" = "api" ]; then\n\
    echo "Starting FastAPI server..."\n\
    uvicorn src.serve.api:app --host 0.0.0.0 --port 8000\n\
elif [ "$1" = "streamlit" ]; then\n\
    echo "Starting Streamlit app..."\n\
    streamlit run src/serve/streamlit_app.py --server.address 0.0.0.0 --server.port 8501\n\
elif [ "$1" = "both" ]; then\n\
    echo "Starting both services..."\n\
    uvicorn src.serve.api:app --host 0.0.0.0 --port 8000 &\n\
    streamlit run src/serve/streamlit_app.py --server.address 0.0.0.0 --server.port 8501\n\
else\n\
    echo "Usage: docker run rag-gan-solid [api|streamlit|both]"\n\
    echo "Default: Starting Streamlit..."\n\
    streamlit run src/serve/streamlit_app.py --server.address 0.0.0.0 --server.port 8501\n\
fi' > /app/start.sh && chmod +x /app/start.sh

# Default command
CMD ["/app/start.sh", "streamlit"]