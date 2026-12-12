import os
import csv
from datetime import datetime

import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from prometheus_fastapi_instrumentator import Instrumentator

app = FastAPI(title="Spam Detection API")
Instrumentator().instrument(app).expose(app)

# load the trained model once, when the app starts
model = joblib.load("model.joblib")


class Message(BaseModel):
    message: str


def save_message(text: str, label: str):
    # path can be changed with an environment variable (tests use this)
    path = os.getenv("INCOMING_PATH", "data/incoming.csv")
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["timestamp", "message", "label"])
        writer.writerow([datetime.now().isoformat(), text, label])


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: Message):
    pred = model.predict([item.message])[0]
    label = "spam" if pred == 1 else "ham"
    save_message(item.message, label)
    return {"label": label}