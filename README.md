# Self-Updating SMS Spam Detection (Cloud-Native MLOps)

An SMS spam classifier taken through the full MLOps cycle: experiment tracking, API serving, containers, CI/CD, Kubernetes, monitoring, drift detection and retraining.

## Tech stack

| Area | Tool |
|---|---|
| Experiment tracking | MLflow |
| API | FastAPI |
| Testing | pytest |
| Containers | Docker |
| CI/CD | GitHub Actions, GitHub Container Registry |
| Orchestration | Kubernetes (Docker Desktop) |
| Monitoring | Prometheus, Grafana |
| Drift detection | Evidently |

## How it works

1. `train.py` trains the model and logs runs to MLflow.
2. `app.py` serves predictions through FastAPI and exposes `/metrics`.
3. On every push, GitHub Actions runs the tests, builds the Docker image and pushes it to GHCR.
4. Kubernetes runs 2 replicas of the API.
5. Prometheus and Grafana track request rate, response time and errors.
6. `drift_check.py` compares incoming messages with the training data. The Retrain workflow retrains the model when drift is found.

## Results

In a test with **simulated drift**, Evidently flagged 4 of 4 text features (length, word count, digit count, special character count).

| Model | Accuracy | Spam F1 |
|---|---|---|
| Before retraining | 94.2% | 0.79 |
| After retraining | 96.7% | 0.89 |

## Run it

Clone and install:

```bash
git clone https://github.com/varshaa2638/cloud-native-mlops-spam-detection.git
cd cloud-native-mlops-spam-detection
python -m venv venv
venv\Scripts\activate        # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Run the tests and the API:

```bash
pytest
uvicorn src.app:app --reload
```

Open http://localhost:8000/docs to try a prediction.

Deploy on Kubernetes:

```bash
kubectl apply -f k8s/
```

The API is then at http://localhost:30080/docs.

Start monitoring (with the Kubernetes deployment running):

```bash
docker compose -f monitoring/docker-compose.yml up -d
```

Prometheus is at http://localhost:9090 and Grafana at http://localhost:3000.

## Screenshots

### CI/CD pipeline
![GitHub Actions runs](img/github-actions.png)

### MLflow retraining run
![MLflow retrain run](img/mlflow-retrain.png)

### Drift report
![Evidently drift report](img/drift-report.png)

### Kubernetes rolling update
![Kubernetes rolling update](img/k8s-rolling-update.png)

### Monitoring

![Prometheus target](img/prometheus-target.png)
![Grafana dashboard](img/grafana-dashboard.png)

## Dataset

[UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

