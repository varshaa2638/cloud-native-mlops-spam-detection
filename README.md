# Self-Updating SMS Spam Detection (Cloud-Native MLOps)

An SMS spam classifier taken through the full MLOps cycle: experiment tracking, API serving, containers, CI/CD, Kubernetes, monitoring, drift detection and retraining.

## Problem

Spam messages keep changing their wording ("You won a prize" becomes "Claim your reward now"), so a model trained once slowly gets worse, and nobody notices until users complain. This project builds the system around the model: it serves it, tests and ships every change automatically, monitors it, detects when incoming messages stop looking like the training data, and retrains the model without manual work.

The model itself is deliberately simple (TF-IDF + Naive Bayes), because the focus is the pipeline around it. Everything runs on a PC and GitHub using free tools.

## Tech stack

| Area | Tool |
|---|---|
| Language / model | Python 3.10, scikit-learn (TF-IDF + Multinomial Naive Bayes) |
| Experiment tracking | MLflow |
| API | FastAPI |
| Testing | pytest |
| Containers | Docker |
| CI/CD | GitHub Actions, GitHub Container Registry (ghcr.io) |
| Orchestration | Kubernetes (Docker Desktop) |
| Monitoring | Prometheus, Grafana |
| Drift detection | Evidently |

## How it works

1. `train.py` trains the model and logs runs to MLflow.
2. `app.py` serves predictions through FastAPI, exposes `/health` and `/metrics`, and saves every received message to `data/incoming.csv`.
3. On every push, GitHub Actions runs the tests, builds the Docker image and pushes it to GHCR. A failing test stops the build.
4. Kubernetes runs 2 replicas of the API and supports rollback.
5. Prometheus and Grafana track request rate, response time and errors.
6. `drift_check.py` compares incoming messages with the training data. The Retrain workflow retrains the model when drift is found, keeps the new model only if it is not worse, and rebuilds the image.

## Results

In a test with **simulated drift**, Evidently flagged 4 of 4 text features (length, word count, digit count, special character count).

| Model | Accuracy | Spam F1 |
|---|---|---|
| Before retraining | 94.2% | 0.79 |
| After retraining | 96.7% | 0.89 |

Both models were scored on the same test set, which includes the simulated new-style messages. The original model scores about 97% on the original SMS data.

## Project structure

```
.
├── data/                 # spam.csv (training data), incoming.csv (messages seen by the API)
├── src/
│   ├── train.py          # train the model, log runs to MLflow
│   ├── app.py            # FastAPI service
│   ├── drift_check.py    # Evidently drift report, exit code 10 = drift
│   ├── simulate_drift.py # adds fake new-style spam for the demo
│   └── retrain.py        # retrain, compare, keep the better model
├── tests/test_api.py     # pytest tests for the API
├── k8s/                  # Kubernetes deployment and service
├── monitoring/           # Prometheus config and Docker Compose
├── .github/workflows/    # ci.yml (test, build, push) and retrain.yml
├── Dockerfile
└── requirements.txt
```

## Requirements

- Python 3.10
- Git
- Docker Desktop with Kubernetes enabled (for the Kubernetes and monitoring steps)

## Run it

Clone and install:

```bash
git clone https://github.com/varshaa2638/cloud-native-mlops-spam-detection.git
cd cloud-native-mlops-spam-detection
python -m venv venv
venv\Scripts\activate        
pip install -r requirements.txt
```

Run the tests and the API:

```bash
pytest
uvicorn src.app:app --reload
```

Open http://localhost:8000/docs to try a prediction.

Quick try without installing Python (needs Docker only):

```bash
docker run -p 8000:8000 ghcr.io/varshaa2638/spam-api:latest
```

Train and compare experiments:

```bash
python src/train.py 0.5
mlflow ui                    # http://127.0.0.1:5000
```

Deploy on Kubernetes:

```bash
kubectl apply -f k8s/
```

The API is then at http://localhost:30080/docs.

Start monitoring (with the Kubernetes deployment running):

```bash
docker compose -f monitoring/docker-compose.yml up -d
```

Prometheus is at http://localhost:9090 and Grafana at http://localhost:3000 (login `admin` / `admin`, add Prometheus as a data source with URL `http://prometheus:9090`).

Check for drift locally:

```bash
python src/simulate_drift.py     # adds 200 fake new-style spam messages
python src/drift_check.py        # writes reports/drift_report.html
python src/retrain.py            # retrains and keeps the model only if it is not worse
```

Trigger retraining in GitHub: **Actions** tab, **Retrain**, **Run workflow**.

Update the cluster after a new image is pushed, and roll back a bad release:

```bash
kubectl rollout restart deployment/spam-api
kubectl rollout undo deployment/spam-api
```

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
