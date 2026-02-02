# Deployment Guide

This guide covers production deployment strategies for IndicSTT.

## Table of Contents

- [Deployment Options](#deployment-options)
- [Docker Deployment](#docker-deployment)
- [Kubernetes Deployment](#kubernetes-deployment)
- [Cloud Deployment](#cloud-deployment)
- [Performance Optimization](#performance-optimization)
- [Monitoring and Logging](#monitoring-and-logging)
- [Security](#security)
- [Scaling](#scaling)
- [Production Checklist](#production-checklist)

## Deployment Options

### 1. Docker (Recommended)
- **Best for:** Single server deployment, development, testing
- **Pros:** Easy setup, isolated environment, consistent across platforms
- **Cons:** Single point of failure without orchestration

### 2. Kubernetes
- **Best for:** Large-scale production, high availability
- **Pros:** Auto-scaling, load balancing, self-healing
- **Cons:** Complex setup, requires K8s knowledge

### 3. Cloud Services (AWS/GCP/Azure)
- **Best for:** Managed infrastructure, serverless options
- **Pros:** Managed services, easy scaling, global CDN
- **Cons:** Vendor lock-in, potentially higher costs

### 4. Bare Metal
- **Best for:** Maximum performance, full control
- **Pros:** Best performance, no virtualization overhead
- **Cons:** Manual management, harder to scale

## Docker Deployment

### CPU Deployment

#### Quick Start

```bash
# Build CPU image
docker build -f docker/Dockerfile.cpu -t indian-stt:cpu .

# Run container
docker run -d \
  --name indian-stt-api \
  -p 8000:8000 \
  -e INDIAN_STT_MODEL_NAME=ai4bharat/indicwav2vec \
  -e INDIAN_STT_API_HOST=0.0.0.0 \
  indian-stt:cpu
```

#### Production CPU Deployment

```bash
# Use docker-compose for production
docker-compose up -d

# Or with custom config
docker run -d \
  --name indian-stt-prod \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/configs:/app/configs \
  -v $(pwd)/logs:/app/logs \
  -e INDIAN_STT_MODEL_NAME=vasista22/whisper-hindi-large-v2 \
  -e INDIAN_STT_MODEL_CACHE_DIR=/app/models \
  -e INDIAN_STT_API_WORKERS=4 \
  -e INDIAN_STT_API_HOST=0.0.0.0 \
  -e INDIAN_STT_API_PORT=8000 \
  --restart unless-stopped \
  indian-stt:cpu
```

### GPU Deployment

#### Prerequisites

```bash
# Install NVIDIA Container Toolkit
# Ubuntu/Debian
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | \
  sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Verify GPU access
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

#### GPU Deployment

```bash
# Build GPU image
docker build -f docker/Dockerfile.gpu -t indian-stt:gpu .

# Run with GPU
docker run -d \
  --name indian-stt-gpu \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  -e INDIAN_STT_MODEL_NAME=openai/whisper-large-v3 \
  -e INDIAN_STT_DEVICE=cuda \
  -e INDIAN_STT_TORCH_DTYPE=float16 \
  --restart unless-stopped \
  indian-stt:gpu

# Run with specific GPU
docker run -d \
  --name indian-stt-gpu \
  --gpus '"device=0"' \
  -p 8000:8000 \
  indian-stt:gpu

# Run with multiple GPUs
docker run -d \
  --name indian-stt-gpu \
  --gpus '"device=0,1"' \
  -p 8000:8000 \
  indian-stt:gpu
```

### Docker Compose Production Setup

Create docker-compose.prod.yml:

```yaml
version: '3.8'

services:
  indian-stt-api:
    image: indian-stt:gpu
    container_name: indian-stt-prod
    restart: unless-stopped
    ports:
      - "8000:8000"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    volumes:
      - ./models:/app/models
      - ./configs:/app/configs
      - ./logs:/app/logs
    environment:
      - INDIAN_STT_MODEL_NAME=vasista22/whisper-hindi-large-v2
      - INDIAN_STT_MODEL_CACHE_DIR=/app/models
      - INDIAN_STT_DEVICE=cuda
      - INDIAN_STT_TORCH_DTYPE=float16
      - INDIAN_STT_API_HOST=0.0.0.0
      - INDIAN_STT_API_PORT=8000
      - INDIAN_STT_API_WORKERS=2
      - INDIAN_STT_LOGGING__LEVEL=INFO
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 40s

  nginx:
    image: nginx:alpine
    container_name: indian-stt-nginx
    restart: unless-stopped
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx/nginx.conf:/etc/nginx/nginx.conf:ro
      - ./nginx/ssl:/etc/nginx/ssl:ro
    depends_on:
      - indian-stt-api
```

Deploy:

```bash
docker-compose -f docker-compose.prod.yml up -d
```

## Kubernetes Deployment

### Basic Deployment

Create k8s/deployment.yaml:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: indian-stt
  labels:
    app: indian-stt
spec:
  replicas: 3
  selector:
    matchLabels:
      app: indian-stt
  template:
    metadata:
      labels:
        app: indian-stt
    spec:
      containers:
      - name: indian-stt
        image: indian-stt:gpu
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "4Gi"
            cpu: "2"
            nvidia.com/gpu: 1
          limits:
            memory: "8Gi"
            cpu: "4"
            nvidia.com/gpu: 1
        env:
        - name: INDIAN_STT_MODEL_NAME
          value: "vasista22/whisper-hindi-large-v2"
        - name: INDIAN_STT_DEVICE
          value: "cuda"
        - name: INDIAN_STT_API_HOST
          value: "0.0.0.0"
        volumeMounts:
        - name: models-cache
          mountPath: /app/models
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
      volumes:
      - name: models-cache
        persistentVolumeClaim:
          claimName: indian-stt-models-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: indian-stt-service
spec:
  selector:
    app: indian-stt
  ports:
  - protocol: TCP
    port: 80
    targetPort: 8000
  type: LoadBalancer
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: indian-stt-models-pvc
spec:
  accessModes:
    - ReadWriteMany
  resources:
    requests:
      storage: 50Gi
```

Deploy:

```bash
# Create namespace
kubectl create namespace indian-stt

# Deploy
kubectl apply -f k8s/deployment.yaml -n indian-stt

# Check status
kubectl get pods -n indian-stt
kubectl get services -n indian-stt
```

### Horizontal Pod Autoscaler

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: indian-stt-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: indian-stt
  minReplicas: 2
  maxReplicas: 10
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Resource
    resource:
      name: memory
      target:
        type: Utilization
        averageUtilization: 80
```

## Cloud Deployment

### AWS Deployment

#### Using ECS (Elastic Container Service)

```bash
# Build and push image
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

docker tag indian-stt:gpu <account-id>.dkr.ecr.us-east-1.amazonaws.com/indian-stt:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/indian-stt:latest

# Create task definition (task-definition.json)
# Deploy to ECS using AWS CLI or Console
```

#### Using EC2 with GPU

```bash
# Launch EC2 instance (e.g., g4dn.xlarge with GPU)
# SSH into instance
ssh -i your-key.pem ubuntu@ec2-instance

# Install Docker and NVIDIA drivers
sudo apt-get update
sudo apt-get install -y docker.io nvidia-docker2

# Pull and run container
docker pull your-registry/indian-stt:gpu
docker run -d --gpus all -p 80:8000 your-registry/indian-stt:gpu
```

### GCP Deployment

#### Using Google Kubernetes Engine (GKE)

```bash
# Create GKE cluster with GPU nodes
gcloud container clusters create indian-stt-cluster \
  --zone us-central1-a \
  --num-nodes 3 \
  --accelerator type=nvidia-tesla-t4,count=1 \
  --machine-type n1-standard-4

# Install GPU drivers
kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/container-engine-accelerators/master/nvidia-driver-installer/cos/daemonset-preloaded.yaml

# Deploy application
kubectl apply -f k8s/deployment.yaml
```

### Azure Deployment

#### Using Azure Kubernetes Service (AKS)

```bash
# Create AKS cluster with GPU
az aks create \
  --resource-group indian-stt-rg \
  --name indian-stt-cluster \
  --node-count 3 \
  --node-vm-size Standard_NC6 \
  --generate-ssh-keys

# Deploy
kubectl apply -f k8s/deployment.yaml
```

## Performance Optimization

### Model Optimization

#### 1. Model Quantization

```python
# Quantize model to INT8
from indian_stt.core.models import quantize_model

model = load_model("vasista22/whisper-hindi-large-v2")
quantized_model = quantize_model(model, dtype="int8")
quantized_model.save("models/whisper_hindi_int8.pt")
```

#### 2. ONNX Export

```bash
# Export to ONNX for faster inference
python -m indian_stt.training.export \
  --checkpoint models/hindi_model.pt \
  --output models/hindi_model.onnx \
  --format onnx \
  --optimize
```

#### 3. TensorRT Optimization (NVIDIA GPUs)

```python
import tensorrt as trt

# Convert ONNX to TensorRT
# Provides 2-5x speedup on NVIDIA GPUs
```

### API Optimization

#### 1. Batching Requests

```python
# Configure batching in settings
api:
  max_batch_size: 8
  batch_timeout_ms: 100
```

#### 2. Caching

```python
# Enable Redis caching
from indian_stt.serving.api import app
from indian_stt.utils.cache import RedisCache

cache = RedisCache(host="redis", port=6379)
app.state.cache = cache
```

#### 3. Load Balancing

```nginx
# nginx.conf
upstream indian_stt_backend {
    least_conn;
    server indian-stt-1:8000 weight=1;
    server indian-stt-2:8000 weight=1;
    server indian-stt-3:8000 weight=1;
}

server {
    listen 80;
    
    location / {
        proxy_pass http://indian_stt_backend;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_cache_bypass $http_upgrade;
        
        # Timeouts for long audio files
        proxy_connect_timeout 300s;
        proxy_send_timeout 300s;
        proxy_read_timeout 300s;
    }
}
```

### Hardware Optimization

```yaml
# GPU optimization
environment:
  CUDA_VISIBLE_DEVICES: "0"
  CUDA_LAUNCH_BLOCKING: "0"
  OMP_NUM_THREADS: "4"
  MKL_NUM_THREADS: "4"
```

## Monitoring and Logging

### Prometheus Metrics

```python
# API exposes /metrics endpoint
# Configure Prometheus
# prometheus.yml
scrape_configs:
  - job_name: 'indian-stt'
    static_configs:
      - targets: ['indian-stt-api:8000']
```

### Grafana Dashboard

```bash
# Import dashboard for monitoring
# - Request rate
# - Latency percentiles
# - Error rate
# - GPU utilization
# - Model inference time
```

### Logging Configuration

```yaml
# config/logging.yaml
logging:
  version: 1
  handlers:
    file:
      class: logging.handlers.RotatingFileHandler
      filename: logs/api.log
      maxBytes: 10485760  # 10MB
      backupCount: 5
    json:
      class: pythonjsonlogger.jsonlogger.JsonFormatter
  root:
    level: INFO
    handlers: [file, json]
```

### Log Aggregation

```bash
# Using ELK Stack
docker run -d \
  --name elasticsearch \
  -p 9200:9200 \
  elasticsearch:8.5.0

docker run -d \
  --name logstash \
  -p 5000:5000 \
  logstash:8.5.0

docker run -d \
  --name kibana \
  -p 5601:5601 \
  kibana:8.5.0
```

## Security

### API Authentication

```python
# Add API key authentication
from indian_stt.serving.api import app
from fastapi.security import APIKeyHeader

API_KEY = os.getenv("INDIAN_STT_API_KEY")
api_key_header = APIKeyHeader(name="X-API-Key")

@app.middleware("http")
async def verify_api_key(request, call_next):
    api_key = request.headers.get("X-API-Key")
    if api_key != API_KEY:
        return JSONResponse({"error": "Invalid API key"}, status_code=401)
    return await call_next(request)
```

### HTTPS/TLS

```bash
# Generate SSL certificate
certbot certonly --standalone -d your-domain.com

# Configure nginx with SSL
server {
    listen 443 ssl;
    ssl_certificate /etc/letsencrypt/live/your-domain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/your-domain.com/privkey.pem;
    
    location / {
        proxy_pass http://indian-stt-backend;
    }
}
```

### Rate Limiting

```python
from slowapi import Limiter
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter

@app.post("/transcribe")
@limiter.limit("10/minute")
async def transcribe(request: Request):
    # ...
```

## Scaling

### Vertical Scaling
- Increase CPU/RAM/GPU resources
- Best for: Single instance optimization

### Horizontal Scaling
- Add more replicas/instances
- Use load balancer
- Best for: High traffic

### Auto-scaling Configuration

```yaml
# Kubernetes HPA
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: indian-stt-hpa
spec:
  minReplicas: 2
  maxReplicas: 20
  metrics:
  - type: Pods
    pods:
      metric:
        name: requests_per_second
      target:
        type: AverageValue
        averageValue: "100"
```

## Production Checklist

### Pre-deployment

- [ ] Model tested and validated
- [ ] API endpoints tested
- [ ] Load testing completed
- [ ] Security review done
- [ ] Monitoring configured
- [ ] Logging configured
- [ ] Backup strategy defined
- [ ] Rollback plan prepared

### Infrastructure

- [ ] SSL/TLS certificates configured
- [ ] DNS configured
- [ ] Load balancer configured
- [ ] Auto-scaling enabled
- [ ] Health checks configured
- [ ] Resource limits set
- [ ] Persistent storage configured

### Security

- [ ] API authentication enabled
- [ ] Rate limiting configured
- [ ] CORS configured properly
- [ ] Secrets management setup
- [ ] Network policies defined
- [ ] Regular security updates scheduled

### Monitoring

- [ ] Metrics collection enabled
- [ ] Alerting configured
- [ ] Log aggregation setup
- [ ] Dashboard created
- [ ] On-call rotation defined

### Documentation

- [ ] API documentation updated
- [ ] Deployment runbook created
- [ ] Incident response plan documented
- [ ] Architecture diagrams updated

## Troubleshooting

### Common Issues

#### High Latency

```bash
# Check GPU utilization
nvidia-smi

# Check API logs
docker logs indian-stt-api

# Enable profiling
INDIAN_STT_PROFILING=true
```

#### Out of Memory

```yaml
# Reduce batch size
api:
  max_batch_size: 4
  
# Use smaller model
model:
  name: "openai/whisper-small"
```

#### Container Crashes

```bash
# Check logs
docker logs indian-stt-api --tail 100

# Check resource usage
docker stats indian-stt-api

# Increase memory limit
docker run -m 8g indian-stt:gpu
```

## Next Steps

- Review [Training Guide](training.md) for custom models
- Check [API Reference](api_usage.md) for API details
- See [Architecture Documentation](ARCHITECTURE.md) for system design
- Join [Community Discussions](https://github.com/ramakrishnamamidi/IndicSTT/discussions)

---

**Production Support:** For production deployment assistance, file an issue or contact the maintainers.
