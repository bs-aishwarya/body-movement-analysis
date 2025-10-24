# Dance Movement Analysis Server

This project provides a FastAPI-based service that processes short-form dance videos, detects the performer’s pose using MediaPipe, and outputs an annotated video with an overlay skeleton. The repository includes automated tests, a Docker image definition, and deployment guidance for AWS/GCP or any VPS.

## Features

- Python pose detection pipeline with MediaPipe and OpenCV.
- FastAPI server with upload and download endpoints.
- Pytest unit tests that validate pipeline behaviour via dependency stubs.
- Dockerfile for reproducible builds with FFmpeg and GPU-free CPU runtime.
- Deployment walkthrough for AWS EC2 and GCP Compute Engine.

## Local Development

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### API Usage Example

```bash
curl -X POST "http://localhost:8000/analyze" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@sample_dance.mp4" | jq

curl -O "http://localhost:8000/analysis/<analysis_id>"
```

### Running Tests

```bash
pytest
```

## Docker Workflow

```bash
docker build -t dance-analysis:latest .
docker run --rm -p 8000:8000 -v $(pwd)/outputs:/app/outputs dance-analysis:latest
```

## Cloud Deployment (Example: AWS EC2)

1. Provision an EC2 instance (t3.large recommended) with Ubuntu 22.04.
2. Install Docker and Git on the instance.
3. Clone this repository and build/pull the Docker image.
4. Run the container with a persistent `outputs/` volume and open port `8000` in the security group.
5. Optionally configure a reverse proxy (e.g., Nginx) with HTTPS and domain routing.

### GCP Compute Engine

1. Create an e2-standard-4 VM with Container-Optimized OS or Ubuntu.
2. Allow TCP/8000 through the firewall.
3. Deploy the same Docker container via `gcloud compute ssh` + `docker run` or using Cloud Run for a fully managed option (requires storing videos in Cloud Storage and using signed URLs).

## Production Considerations

- Store upload artifacts in object storage (S3/GCS) instead of local disk.
- Move analysis jobs to background workers and queue systems for scalability.
- Apply authentication/authorization and per-request validation.
- Monitor performance; consider GPU-enabled runtimes for higher throughput.
- Scale horizontally with container orchestrators (ECS, EKS, GKE, or Kubernetes).

## Endpoint URL

A live URL is not provided because deployment cannot be executed from this environment. Follow the deployment steps above, then surface your own endpoint (e.g., `https://your-domain/analyze`).
