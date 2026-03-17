# Deployment Guide

## Advanced Techniques for False News Identification

This guide covers deployment options for the fake news detection system.

---

## Table of Contents

1. [Local Development](#local-development)
2. [Docker Deployment](#docker-deployment)
3. [Cloud Deployment](#cloud-deployment)
4. [Production Configuration](#production-configuration)
5. [Monitoring & Logging](#monitoring--logging)

---

## Local Development

### Prerequisites

- Python 3.9+
- pip or conda
- Git

### Setup Steps

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd P6
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   
   # Download NLTK data
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
   
   # Download spaCy model
   python -m spacy download en_core_web_sm
   ```

4. **Train models (optional):**
   ```bash
   python src/training/train_all_models.py
   ```

5. **Start the backend:**
   ```bash
   uvicorn src.backend.main:app --reload --host 0.0.0.0 --port 8000
   ```

6. **Open frontend:**
   Open `src/frontend/index.html` in a browser, or serve it:
   ```bash
   python -m http.server 3000 --directory src/frontend
   ```

---

## Docker Deployment

### Dockerfile

```dockerfile
# Dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download NLTK data
RUN python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"

# Download spaCy model
RUN python -m spacy download en_core_web_sm

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p data/models data/database

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Start server
CMD ["uvicorn", "src.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Docker Compose

```yaml
# docker-compose.yml
version: '3.8'

services:
  backend:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./data:/app/data
      - model_cache:/app/models
    environment:
      - DATABASE_URL=sqlite:///./data/database/predictions.db
      - MODEL_PATH=/app/models
      - LOG_LEVEL=INFO
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/api/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  frontend:
    image: nginx:alpine
    ports:
      - "80:80"
    volumes:
      - ./src/frontend:/usr/share/nginx/html:ro
      - ./nginx.conf:/etc/nginx/nginx.conf:ro
    depends_on:
      - backend
    restart: unless-stopped

volumes:
  model_cache:
```

### Nginx Configuration

```nginx
# nginx.conf
events {
    worker_connections 1024;
}

http {
    include /etc/nginx/mime.types;
    default_type application/octet-stream;

    upstream backend {
        server backend:8000;
    }

    server {
        listen 80;
        server_name localhost;

        # Frontend
        location / {
            root /usr/share/nginx/html;
            index index.html;
            try_files $uri $uri/ /index.html;
        }

        # API proxy
        location /api {
            proxy_pass http://backend;
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection 'upgrade';
            proxy_set_header Host $host;
            proxy_set_header X-Real-IP $remote_addr;
            proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
            proxy_set_header X-Forwarded-Proto $scheme;
            proxy_cache_bypass $http_upgrade;
            proxy_read_timeout 300s;
        }
    }
}
```

### Build and Run

```bash
# Build and start
docker-compose up --build -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

## Cloud Deployment

### AWS (EC2 + Docker)

1. **Launch EC2 instance:**
   - AMI: Amazon Linux 2 or Ubuntu 22.04
   - Instance type: t3.medium (minimum for ML models)
   - Storage: 30GB+ SSD
   - Security group: Allow ports 22, 80, 443, 8000

2. **Install Docker:**
   ```bash
   # Amazon Linux 2
   sudo yum update -y
   sudo amazon-linux-extras install docker -y
   sudo service docker start
   sudo usermod -a -G docker ec2-user
   
   # Install Docker Compose
   sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
   sudo chmod +x /usr/local/bin/docker-compose
   ```

3. **Deploy:**
   ```bash
   git clone <repository-url>
   cd P6
   docker-compose up -d
   ```

### Google Cloud Run

```yaml
# cloudbuild.yaml
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-t', 'gcr.io/$PROJECT_ID/fake-news-detector', '.']
  
  - name: 'gcr.io/cloud-builders/docker'
    args: ['push', 'gcr.io/$PROJECT_ID/fake-news-detector']
  
  - name: 'gcr.io/google.com/cloudsdktool/cloud-sdk'
    entrypoint: gcloud
    args:
      - 'run'
      - 'deploy'
      - 'fake-news-detector'
      - '--image=gcr.io/$PROJECT_ID/fake-news-detector'
      - '--region=us-central1'
      - '--platform=managed'
      - '--memory=2Gi'
      - '--cpu=2'
      - '--allow-unauthenticated'
```

### Azure Container Apps

```bash
# Login to Azure
az login

# Create resource group
az group create --name fake-news-rg --location eastus

# Create container registry
az acr create --resource-group fake-news-rg --name fakenewsacr --sku Basic

# Build and push image
az acr build --registry fakenewsacr --image fake-news-detector:latest .

# Create container app
az containerapp create \
    --name fake-news-detector \
    --resource-group fake-news-rg \
    --image fakenewsacr.azurecr.io/fake-news-detector:latest \
    --target-port 8000 \
    --ingress external \
    --cpu 2 \
    --memory 4Gi
```

---

## Production Configuration

### Environment Variables

```bash
# .env.production
# Database
DATABASE_URL=sqlite:///./data/database/predictions.db

# Model Configuration
MODEL_PATH=./models
DEFAULT_MODEL=ensemble
ENABLE_BERT=true
BERT_MODEL_NAME=bert-base-uncased

# API Configuration
API_HOST=0.0.0.0
API_PORT=8000
API_WORKERS=4
CORS_ORIGINS=["https://yourdomain.com"]

# Security
SECRET_KEY=your-secret-key-here
API_KEY_ENABLED=true
RATE_LIMIT_ENABLED=true
RATE_LIMIT_REQUESTS=100
RATE_LIMIT_WINDOW=60

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json
LOG_FILE=./logs/app.log

# Performance
BATCH_SIZE=32
MAX_TEXT_LENGTH=10000
CACHE_ENABLED=true
CACHE_TTL=3600
```

### Gunicorn Configuration

```python
# gunicorn.conf.py
import multiprocessing

# Server socket
bind = "0.0.0.0:8000"
backlog = 2048

# Worker processes
workers = multiprocessing.cpu_count() * 2 + 1
worker_class = "uvicorn.workers.UvicornWorker"
worker_connections = 1000
timeout = 120
keepalive = 5

# Logging
accesslog = "-"
errorlog = "-"
loglevel = "info"
access_log_format = '%(h)s %(l)s %(u)s %(t)s "%(r)s" %(s)s %(b)s "%(f)s" "%(a)s" %(D)s'

# Process naming
proc_name = "fake-news-detector"

# Server mechanics
daemon = False
pidfile = None
umask = 0
user = None
group = None
tmp_upload_dir = None

# SSL (if not using reverse proxy)
# keyfile = "/path/to/key.pem"
# certfile = "/path/to/cert.pem"
```

### Start with Gunicorn

```bash
gunicorn src.backend.main:app -c gunicorn.conf.py
```

---

## Monitoring & Logging

### Prometheus Metrics

Add to your FastAPI app:

```python
from prometheus_client import Counter, Histogram, generate_latest
from fastapi import Response

# Metrics
PREDICTIONS_TOTAL = Counter(
    'predictions_total',
    'Total predictions made',
    ['model', 'result']
)

PREDICTION_LATENCY = Histogram(
    'prediction_latency_seconds',
    'Prediction latency',
    ['model']
)

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type="text/plain")
```

### Logging Configuration

```python
# src/utils/logging_config.py
import logging
import json
from datetime import datetime

class JSONFormatter(logging.Formatter):
    def format(self, record):
        log_record = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno
        }
        if record.exc_info:
            log_record["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record)

def setup_logging():
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
```

### Health Check Endpoint

```python
@app.get("/api/health")
async def health_check():
    checks = {
        "api": "healthy",
        "database": check_database(),
        "models": check_models(),
        "memory": get_memory_usage()
    }
    
    status = "healthy" if all(v == "healthy" or isinstance(v, (int, float)) for v in checks.values()) else "degraded"
    
    return {
        "status": status,
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "checks": checks
    }
```

---

## Troubleshooting

### Common Issues

1. **Out of Memory:**
   - Reduce batch size
   - Disable BERT model
   - Increase server memory

2. **Slow Predictions:**
   - Use ensemble model instead of BERT
   - Enable caching
   - Increase workers

3. **Model Loading Errors:**
   - Verify model files exist
   - Check file permissions
   - Re-train models

4. **Database Errors:**
   - Check database path exists
   - Verify write permissions
   - Check disk space

### Debug Mode

```bash
# Enable debug mode
export LOG_LEVEL=DEBUG
uvicorn src.backend.main:app --reload --log-level debug
```
